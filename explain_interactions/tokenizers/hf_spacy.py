from typing import List, Tuple, Union

# import torch
from transformers import AutoTokenizer,T5TokenizerFast,BartTokenizerFast
# from transformers import Qwen2Tokenizer  # Import the correct tokenizer if it's custom

import spacy
from tqdm import tqdm
from explain_interactions.datamodels import Instance, HFInstance, TokenMap, TokenWithIndex, TokenizedInstance,Instance_with_labels
from explain_interactions.tokenizers import Tokenizer
from explain_interactions.registry import register, TOKENIZER

ROBERTA_TOKENIZER = "RoBertaTokenizer"
BART_TOKENIZER = "BartTokenizer"
BERT_TOKENIZER = "BertTokenizer"
T5_TOKENIZER="T5Tokenizer"
PYTHIA_TOKENIZER="PythiaTokenizer"
QWEN_TOKENIZER="QWENTokenizer"

def spacy_hf_mapping(spacy_tokens, hf_offsets, hf_offsets_pointer) -> Tuple[int, TokenMap]:
    """
    Warning: don't use this, I haven't tested thoroughly.
    Find the mapping between spacy tokens and hf tokens.
    text: 'donald trump', spacy_tokens: ['donald', 'trump']. hf_tokens: ['don', '#ald', 'trump']. map = [[0, 1], 2]
    Use this method if the hf tokenization was done with is_split_into_words = True.
    Returns the map and the index to which the hf_offsets array has been scanned.
    :param spacy_tokens:
    :param hf_offsets:
    :param hf_offsets_pointer:
    :return:
    """
    spacy_hf_map = [[] for _ in range(len(spacy_tokens))]
    for hf_index in range(hf_offsets_pointer, len(hf_offsets)):
        hf_offset = hf_offsets[hf_index]
        last_hf_index = hf_index
        if hf_offset[0] == 0 and hf_offset[1] == 0:  # we have reached the SEP token
            return last_hf_index, spacy_hf_map
        for spacy_index, spt in enumerate(spacy_tokens):
            if hf_offset[0] >= spt.start and hf_offset[1] <= spt.end:
                spacy_hf_map[spacy_index].append(hf_index)


def spacy_hf_mapping_is_split_into_words(
    hf_offsets, hf_offsets_pointer, tokenizer_type, tokenizer_max_length=512
) -> Tuple[int, TokenMap]:
    """
    Find the mapping between spacy tokens and hf tokens.
    text: 'donald trump', spacy_tokens: ['donald', 'trump']. hf_tokens: ['don', '#ald', 'trump']. map = [[0, 1], 2]
    Use this method if the hf tokenization was done with is_split_into_words = True.
    Returns the map and the index to which the hf_offsets array has been scanned.
    :param hf_offsets:
    :param hf_offsets_pointer:
    :param tokenizer_max_length:
    :param tokenizer_type
    :return:
    """

    def has_hit_sep(_hf_offset, _next_hf_offset):
        if tokenizer_type == BERT_TOKENIZER or tokenizer_type == T5_TOKENIZER:
            return _hf_offset[0] + _hf_offset[1] == 0
        elif tokenizer_type == ROBERTA_TOKENIZER or tokenizer_type == BART_TOKENIZER:
            return _hf_offset[0] + _hf_offset[1] + _next_hf_offset[0] + _next_hf_offset[1] == 0

    spacy_hf_map = []
    current_token_map = []
    hf_index = hf_offsets_pointer


    while hf_index < len(hf_offsets) - 1:
        hf_offset = hf_offsets[hf_index]

        next_hf_offset = hf_offsets[hf_index + 1]
        if has_hit_sep(_hf_offset=hf_offset, _next_hf_offset=next_hf_offset):
            return hf_index, spacy_hf_map
        if next_hf_offset[0] == 0:  # the next offset is **not** the part of this token
            current_token_map.append(hf_index)
            spacy_hf_map.append(current_token_map)
            current_token_map = []
        else:
            current_token_map.append(hf_index)
        hf_index += 1

    hf_index = hf_index + 1 if hf_index < len(hf_offsets) - 1 else hf_index
    if hf_index > tokenizer_max_length:
        raise RuntimeError("the data should not have token lengths > model max length")
    elif hf_offsets[hf_index][0] != 0 or hf_offsets[hf_index][1] != 0:
        raise RuntimeError("reached the end of the seq w/o seeing the SEP token")
    elif current_token_map:  # add the last non-empty current token map to the spacy_hf_map
        spacy_hf_map.append(current_token_map)
    return hf_index, spacy_hf_map

def spacy_hf_mapping_is_split_into_words_gpt2_small(
    input_ids,hf_offsets, hf_offsets_pointer, tokenizer_type, tokenizer_max_length=512
) -> Tuple[int, TokenMap]:
    """
    Find the mapping between spacy tokens and hf tokens.
    text: 'donald trump', spacy_tokens: ['donald', 'trump']. hf_tokens: ['don', '#ald', 'trump']. map = [[0, 1], 2]
    Use this method if the hf tokenization was done with is_split_into_words = True.
    Returns the map and the index to which the hf_offsets array has been scanned.
    :param hf_offsets:
    :param hf_offsets_pointer:
    :param tokenizer_max_length:
    :param tokenizer_type
    :return:
    """

    def has_hit_sep(_hf_token_id):
        return _hf_token_id == 50256

    spacy_hf_map = []
    current_token_map = []
    hf_index = hf_offsets_pointer

    while hf_index < len(hf_offsets) - 1:
        hf_offset = hf_offsets[hf_index]
        hf_token_id = input_ids[hf_index]  # Extract token ID for current position (modify if needed)


        if has_hit_sep(hf_token_id):
            return hf_index, spacy_hf_map


        next_hf_offset = hf_offsets[hf_index + 1]

        if next_hf_offset[0] == 0:  # Next token starts a new word
            current_token_map.append(hf_index)
            spacy_hf_map.append(current_token_map)
            current_token_map = []
        else:  # Part of the same word
            current_token_map.append(hf_index)

        hf_index += 1

    if hf_index == len(hf_offsets) - 1:
        current_token_map.append(hf_index)


    # Ensure the last token is handled correctly
    if hf_index >= tokenizer_max_length:
        raise RuntimeError("Input exceeds model's maximum length.")

    if current_token_map:
        spacy_hf_map.append(current_token_map)



    return hf_index, spacy_hf_map

def spacy_hf_mapping_is_split_into_words_qwen(
    input_ids,hf_offsets, hf_offsets_pointer,special_id
) -> Tuple[int, TokenMap]:
    """
    Find the mapping between spacy tokens and hf tokens.
    text: 'donald trump', spacy_tokens: ['donald', 'trump']. hf_tokens: ['don', '#ald', 'trump']. map = [[0, 1], 2]
    Use this method if the hf tokenization was done with is_split_into_words = True.
    Returns the map and the index to which the hf_offsets array has been scanned.
    :param hf_offsets:
    :param hf_offsets_pointer:
    :param tokenizer_max_length:
    :param tokenizer_type
    :return:
    """

    # import pdb
    # pdb.set_trace()


    def has_hit_sep(_hf_token_id,special_id):
        # Check if current token is <|endoftext|> (ID = 50256)
        return _hf_token_id == special_id

    spacy_hf_map = []
    current_token_map = []
    hf_index = hf_offsets_pointer

    while hf_index < len(hf_offsets) - 1:
        hf_offset = hf_offsets[hf_index]
        hf_token_id = input_ids[hf_index]  # Extract token ID for current position (modify if needed)


        if has_hit_sep(hf_token_id,special_id):  # Check for GPT-2 separator
            # import pdb
            # pdb.set_trace()

            return hf_index, spacy_hf_map


        next_hf_offset = hf_offsets[hf_index + 1]

        if next_hf_offset[0] == 0:  # Next token starts a new word
            current_token_map.append(hf_index)
            spacy_hf_map.append(current_token_map)
            current_token_map = []
        else:  # Part of the same word
            current_token_map.append(hf_index)

        hf_index += 1

    if hf_index == len(hf_offsets) - 1:
        current_token_map.append(hf_index)

    if current_token_map:
        spacy_hf_map.append(current_token_map)




    return hf_index, spacy_hf_map
def spacy_hf_mapping_is_split_into_words_pythia(
    input_ids,hf_offsets, hf_offsets_pointer,special_token_id, tokenizer_type, tokenizer_max_length=512
) -> Tuple[int, TokenMap]:
    """
    Find the mapping between spacy tokens and hf tokens.
    text: 'donald trump', spacy_tokens: ['donald', 'trump']. hf_tokens: ['don', '#ald', 'trump']. map = [[0, 1], 2]
    Use this method if the hf tokenization was done with is_split_into_words = True.
    Returns the map and the index to which the hf_offsets array has been scanned.
    :param hf_offsets:
    :param hf_offsets_pointer:
    :param tokenizer_max_length:
    :param tokenizer_type
    :return:
    """

    def has_hit_sep(_hf_token_id,special_token_id):
        return _hf_token_id == special_token_id

    spacy_hf_map = []
    current_token_map = []
    hf_index = hf_offsets_pointer

    while hf_index < len(hf_offsets) - 1:
        hf_offset = hf_offsets[hf_index]
        hf_token_id = input_ids[hf_index]  # Extract token ID for current position (modify if needed)


        if has_hit_sep(hf_token_id,special_token_id):
            return hf_index, spacy_hf_map


        next_hf_offset = hf_offsets[hf_index + 1]

        if next_hf_offset[0] == 0:  # Next token starts a new word
            current_token_map.append(hf_index)
            spacy_hf_map.append(current_token_map)
            current_token_map = []
        else:  # Part of the same word
            current_token_map.append(hf_index)

        hf_index += 1

    if hf_index == len(hf_offsets) - 1:
        current_token_map.append(hf_index)


    # Ensure the last token is handled correctly
    if hf_index >= tokenizer_max_length:
        raise RuntimeError("Input exceeds model's maximum length.")

    if current_token_map:
        spacy_hf_map.append(current_token_map)


    return hf_index, spacy_hf_map


class ShortHFTokenizer(Tokenizer):
    """
    Handling long sequences by truncating part 2 (IOW, there's no stride).
    """

    @staticmethod
    def set_up_parser():
        _nlp = spacy.load("en_core_web_md")
        config = {"punct_chars": None}
        _nlp.add_pipe("sentencizer", config=config)
        return _nlp

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.nlp = self.set_up_parser()
        self.hf_tokenizer_type = kwargs.get("hf_tokenizer_type", BERT_TOKENIZER)
        self.call_params = {
            "truncation": "only_second",
            "return_offsets_mapping": True,
            "is_split_into_words": True,
        }

    def tokenize_str(self, _input: str) -> List[TokenWithIndex]:
        list=[]

        for idx, x in enumerate(self.nlp(_input)):
            list.append(TokenWithIndex(text=x.text, start_char_index=x.idx, start_token_index=idx))

        return list

    def tokenize(self, instances: List[Instance]) -> List[TokenizedInstance]:
        def _tokenize(_instance: Instance) -> TokenizedInstance:
            return TokenizedInstance(
                part1=_instance.part1,
                part2=_instance.part2,
                idx=_instance.idx,
                label_index=_instance.label_index,
                part1_tokens=self.tokenize_str(_instance.part1),
                part2_tokens=self.tokenize_str(_instance.part2),
            )

        return [_tokenize(_instance=instance) for instance in instances]

    def tokenize_tx(self, instances: Union[List[Instance], List[TokenizedInstance]]) -> List[HFInstance]:
        tokenized_instances: List[TokenizedInstance] = (
            instances if hasattr(instances[0], "part1_tokens") else self.tokenize(instances)
        )
        be = self.hf_tokenizer(
            [[token.text for token in tokenized_instance.part1_tokens] for tokenized_instance in tokenized_instances],
            [[token.text for token in tokenized_instance.part2_tokens] for tokenized_instance in tokenized_instances],
            **self.call_params
        )

        assert len(instances) == len(be.offset_mapping)


        hf_data = []
        if self.hf_tokenizer_type == ROBERTA_TOKENIZER:
            token_type_ids = []
            for input_ids in be.input_ids:
                token_type_ids.append([0] * len(input_ids))
        else:
            token_type_ids = be.token_type_ids


        for (tokenized_instance, hf_offsets, input_ids, token_type_ids, attention_mask,) in tqdm(
            zip(
                tokenized_instances,
                be.offset_mapping,
                be.input_ids,
                token_type_ids,
                be.attention_mask,
            ),
            desc="Converting dataset to HFInstances",
        ):
            if len(input_ids) > self.hf_tokenizer.model_max_length:
                print("can not use an input that is longer than model max length")
                continue

            last_hf_index, part1_map = spacy_hf_mapping_is_split_into_words(
               hf_offsets, hf_offsets_pointer=1, tokenizer_type=self.hf_tokenizer_type
            )

            # the first token is CLS
            if self.hf_tokenizer_type == ROBERTA_TOKENIZER:
                last_hf_index += 1  # roberta has an extra sep token
            _, part2_map = spacy_hf_mapping_is_split_into_words(
                hf_offsets, hf_offsets_pointer=last_hf_index + 1, tokenizer_type=self.hf_tokenizer_type
            )

            # We ended at a SEP token
            hf_data.append(
                HFInstance(
                    input_ids=input_ids,
                    token_type_ids=token_type_ids,
                    attention_mask=attention_mask,
                    part1_map=part1_map,
                    part2_map=part2_map,
                    **tokenized_instance.__dict__
                )
            )
        return hf_data

class BartHFTokenizer(Tokenizer):
    """
    Handling long sequences by truncating part 2 (IOW, there's no stride).
    """

    @staticmethod
    def set_up_parser():
        _nlp = spacy.load("en_core_web_md")
        config = {"punct_chars": None}
        _nlp.add_pipe("sentencizer", config=config)
        return _nlp

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.nlp = self.set_up_parser()
        self.hf_tokenizer_type = kwargs.get("hf_tokenizer_type", BART_TOKENIZER)
        self.call_params = {
            "truncation": "only_second",
            "return_offsets_mapping": True,
            "is_split_into_words": True,
        }

    def tokenize_str(self, _input: str) -> List[TokenWithIndex]:
        list=[]

        for idx, x in enumerate(self.nlp(_input)):
            list.append(TokenWithIndex(text=x.text, start_char_index=x.idx, start_token_index=idx))

        return list

    def tokenize(self, instances: List[Instance]) -> List[TokenizedInstance]:
        def _tokenize(_instance: Instance) -> TokenizedInstance:



            return TokenizedInstance(
                part1=_instance.part1,
                part2=_instance.part2,
                idx=_instance.idx,
                label_index=_instance.label_index,
                part1_tokens=self.tokenize_str(_instance.part1),
                part2_tokens=self.tokenize_str(_instance.part2),
            )

        return [_tokenize(_instance=instance) for instance in instances]

    def tokenize_tx(self, instances: Union[List[Instance], List[TokenizedInstance]]) -> List[HFInstance]:
        tokenized_instances: List[TokenizedInstance] = (
            instances if hasattr(instances[0], "part1_tokens") else self.tokenize(instances)
        )

        be = self.hf_tokenizer(
            [[token.text for token in tokenized_instance.part1_tokens] for tokenized_instance in tokenized_instances],  #todo 43
            [[token.text for token in tokenized_instance.part2_tokens] for tokenized_instance in tokenized_instances],  #todo 8
            **self.call_params
        )

        assert len(instances) == len(be.offset_mapping)


        hf_data = []
        if self.hf_tokenizer_type == ROBERTA_TOKENIZER or self.hf_tokenizer_type ==BART_TOKENIZER:
            token_type_ids = []
            for input_ids in be.input_ids:
                token_type_ids.append([0] * len(input_ids))
        else:
            token_type_ids = be.token_type_ids


        for (tokenized_instance, hf_offsets, input_ids, token_type_ids, attention_mask,) in tqdm(
            zip(
                tokenized_instances,
                be.offset_mapping,
                be.input_ids, # 56=44+8+4
                token_type_ids,
                be.attention_mask,
            ),
            desc="Converting dataset to HFInstances",
        ):
            if len(input_ids) > self.hf_tokenizer.model_max_length:
                print("can not use an input that is longer than model max length")
                continue

            last_hf_index, part1_map = spacy_hf_mapping_is_split_into_words(
                hf_offsets, hf_offsets_pointer=1, tokenizer_type=self.hf_tokenizer_type
            )

            # the first token is CLS
            if self.hf_tokenizer_type == ROBERTA_TOKENIZER or self.hf_tokenizer_type == BART_TOKENIZER:
                last_hf_index += 1  # roberta has an extra sep token
            _, part2_map = spacy_hf_mapping_is_split_into_words(
                hf_offsets, hf_offsets_pointer=last_hf_index + 1, tokenizer_type=self.hf_tokenizer_type
            )


            hf_data.append(
                HFInstance(
                    input_ids=input_ids,
                    token_type_ids=token_type_ids,
                    attention_mask=attention_mask,
                    part1_map=part1_map,
                    part2_map=part2_map,
                    **tokenized_instance.__dict__
                )
            )
        return hf_data



import spacy

class BartHFTokenizer_newformat(Tokenizer):
    """
    Handling long sequences by truncating part 2 (IOW, there's no stride).
    """

    @staticmethod
    def set_up_parser():
        _nlp = spacy.load("en_core_web_md")
        config = {"punct_chars": None}
        _nlp.add_pipe("sentencizer", config=config)
        return _nlp

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.nlp = self.set_up_parser()
        self.hf_tokenizer_type = kwargs.get("hf_tokenizer_type", T5_TOKENIZER)
        self.call_params = {
            "truncation": "only_second",
            "return_offsets_mapping": True,
            "is_split_into_words": False,
        }

    def tokenize_str(self, _input: str) -> List[TokenWithIndex]:
        list=[]

        for idx, x in enumerate(self.nlp(_input)):
            list.append(TokenWithIndex(text=x.text, start_char_index=x.idx, start_token_index=idx))

        return list

    def tokenize(self, instances: List[Instance]) -> List[TokenizedInstance]:
        def _tokenize(_instance: Instance) -> TokenizedInstance:


            # import pdb
            # pdb.set_trace()


            return TokenizedInstance(
                part1=_instance.part1,
                part2=_instance.part2,
                idx=_instance.idx,
                label_index=_instance.label_index,
                part1_tokens=self.tokenize_str(_instance.part1),
                part2_tokens=self.tokenize_str(_instance.part2),
            )

        return [_tokenize(_instance=instance) for instance in instances]

    def tokenize_tx(self, instances: Union[List[Instance], List[TokenizedInstance]]) -> List[HFInstance]:
        tokenized_instances: List[TokenizedInstance] = (
            instances if hasattr(instances[0], "part1_tokens") else self.tokenize(instances)
        )

        be = self.hf_tokenizer(
            [tokenized_instance.part1 for tokenized_instance in tokenized_instances],
            [tokenized_instance.part2 for tokenized_instance in tokenized_instances],
            **self.call_params
        )


        assert len(instances) == len(be.offset_mapping)

        hf_data = []
        if self.hf_tokenizer_type == ROBERTA_TOKENIZER or self.hf_tokenizer_type == BART_TOKENIZER:
            token_type_ids = []
            for input_ids in be.input_ids:
                token_type_ids.append([0] * len(input_ids))
        else:
            token_type_ids = be.token_type_ids


        for (tokenized_instance, hf_offsets, input_ids, attention_mask,) in tqdm(
                zip(
                    tokenized_instances,
                    be.offset_mapping,
                    be.input_ids,
                    be.attention_mask,
                ),
                desc="Converting dataset to HFInstances",
        ):
            if len(input_ids) > self.hf_tokenizer.model_max_length:
                print("can not use an input that is longer than model max length")
                continue


            last_hf_index, part1_map = spacy_hf_mapping_is_split_into_words( #TODO 这个是把word 和sub-word 联系起来
                hf_offsets, hf_offsets_pointer=1, tokenizer_type=self.hf_tokenizer_type
            )

            # the first token is CLS
            if self.hf_tokenizer_type == ROBERTA_TOKENIZER or self.hf_tokenizer_type == BART_TOKENIZER:
                last_hf_index += 1  # roberta has an extra sep token
            _, part2_map = spacy_hf_mapping_is_split_into_words(
                hf_offsets, hf_offsets_pointer=last_hf_index + 1, tokenizer_type=self.hf_tokenizer_type
            )


            if self.hf_tokenizer_type != BART_TOKENIZER:
                import pdb
                pdb.set_trace()  #
                print("?")

            # import pdb
            # pdb.set_trace()

            # We ended at a SEP token
            hf_data.append(
                HFInstance(
                    input_ids=input_ids,
                    token_type_ids=[],
                    attention_mask=attention_mask,
                    part1_map=part1_map,
                    part2_map=part2_map,
                    **tokenized_instance.__dict__
                )
            )
        return hf_data


@register(_type=TOKENIZER, _name="bert-base-uncased-snli")
class BertBaseUnCasedSNLI(ShortHFTokenizer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.name = "bert-base-uncased-snli"
        self.hf_tokenizer = AutoTokenizer.from_pretrained("boychaboy/SNLI_bert-base-uncased")
        self.vocab = self.hf_tokenizer.vocab

@register(_type=TOKENIZER, _name="bert-base-uncased")
class BertBaseUnCased(ShortHFTokenizer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.name = "bert-base-uncased"
        self.hf_tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
        self.vocab = self.hf_tokenizer.vocab
@register(_type=TOKENIZER, _name="bert-base-cased-snli")
class BertBaseCasedSNLI(ShortHFTokenizer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.name = "bert-base-cased-snli"
        self.hf_tokenizer = AutoTokenizer.from_pretrained("boychaboy/SNLI_bert-base-cased")
        self.vocab = self.hf_tokenizer.vocab





@register(_type=TOKENIZER, _name="bert-base-uncased-fever")
class BertBaseUnCasedFever(ShortHFTokenizer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.name = "bert-base-uncased-fever"
        self.hf_tokenizer = AutoTokenizer.from_pretrained("sagnikrayc/bert-base-uncased-fever")
        self.vocab = self.hf_tokenizer.vocab
        self.call_params.pop("truncation")


@register(_type=TOKENIZER, _name="bert-base-cased-fever")
class BertBaseCasedFever(ShortHFTokenizer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.name = "bert-base-cased-fever"
        self.hf_tokenizer = AutoTokenizer.from_pretrained("sagnikrayc/bert-base-cased-fever")
        self.vocab = self.hf_tokenizer.vocab
        self.call_params.pop("truncation")


@register(_type=TOKENIZER, _name="bert-large-uncased-fever")
class BertLargeUnCasedFever(BertBaseUnCasedFever):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.name = "bert-large-uncased-fever"
        self.hf_tokenizer = AutoTokenizer.from_pretrained("sagnikrayc/bert-large-uncased-fever")


@register(_type=TOKENIZER, _name="bert-large-cased-fever")
class BertLargeCasedFever(BertBaseCasedFever):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.name = "bert-large-cased-fever"
        self.hf_tokenizer = AutoTokenizer.from_pretrained("sagnikrayc/bert-large-cased-fever")


