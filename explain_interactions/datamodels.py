from dataclasses import dataclass
from typing import List, Optional, NewType,Dict,Union,Tuple
import torch

TokenMap = NewType("TokenMap", List[List[int]])

CharMap =  NewType ("CharMap", List[List[List[int]]])

@dataclass
class Token:
    text: str
    start_char_index: int

@dataclass
class Word:
    text: str
    start_word_index: int


@dataclass
class TokenWithIndex(Token):
    start_token_index: int  # position of this token in a sentence


@dataclass
class Phrase:
    text: str
    start_token_index: int
    end_token_index: int

@dataclass
class PhraseWithCharIndex:
    text: str
    start_token_index: int
    end_token_index: int
    start_char_index: int
    end_char_index: int


@dataclass
class Instance:
    part1: str
    part2: str
    idx: str
    label_index: int

from dataclasses import dataclass, field
@dataclass
class Instance_with_att_id:
    part1: str
    part2: str
    idx: str
    label_index: int
    context_answer: str
    memory_answer: str
    attention_id: Tuple[int, ...] = (1, 1)
    mechanistic_attention_score:float=0.0
    answer_generated:str=""



@dataclass
class Instance_with_labels:
    part1: str
    part2: str
    prompt: str
    idx: str
    predicted_answer:str
    priority_pseudo_label:str
    weighted_pseudo_label:str
    prob :List[float]


@dataclass
class InstanceWithExplanation:
    part1: str
    part2: str
    idx: str
    label_index: int
    explanation_1: str
    explanation_2: str
    explanation_3: str
@dataclass
class InstanceWithExplanation_and_inserted:
    part1: str
    part2: str
    idx: str
    label_index: int
    explanation_1: str
    explanation_2: str
    explanation_3: str
    inserted_word:str

@dataclass
class InstanceWithExplanation_format2:
    part1: str
    part2: str
    idx: str
    label: str
    explanation_1: str
    explanation_2: str
    explanation_3: str

@dataclass
class InstanceWithExplanation_format2_inserted:
    part1: str
    part2: str
    idx: str
    label: str
    explanation_1: str
    explanation_2: str
    explanation_3: str
    inserted_word:str

@dataclass
class InstanceWithPredlabel(Instance):
    pred_label_index: int
@dataclass
class InstanceWithInputID(Instance):
    final_input_id:List[int]
    final_input_seg:List[int]
    final_input_attention_mask:List[int]


@dataclass
class ThreeAnnotatorInstance:
    id: str
    gold_label: int

    sentence1: str
    sentence2: str

    puncted_list_for_sent1: List[str]
    most_voted_explanation_set_for_sent1: List[int]
    most_voted_explanation_sequence_for_sent1: List[int]

    puncted_list_for_sent2: List[str]
    most_voted_explanation_set_for_sent2: List[int]
    most_voted_explanation_sequence_for_sent2: List[int]

@dataclass
class ThreeAnnotatorInstanceWithNewid:
    oid: str
    id: str
    gold_label: int

    sentence1: str
    sentence2: str

    puncted_list_for_sent1: List[str]
    most_voted_explanation_set_for_sent1: List[int]
    most_voted_explanation_sequence_for_sent1: List[int]

    puncted_list_for_sent2: List[str]
    most_voted_explanation_set_for_sent2: List[int]
    most_voted_explanation_sequence_for_sent2: List[int]


@dataclass
class ThreeAnnotatorInstanceWithPredannotation:
    id: str
    gold_label: int

    sentence1: str
    sentence2: str

    input_puncted_word_type_list_for_sent1: List[Token]
    input_puncted_list_for_sent1: List[str]
    input_puncted_word_index_list_for_sent1: List[int]
    pred_explanation_sequence_for_sent1: List[float]

    input_puncted_word_type_list_for_sent2: List[Token]
    input_puncted_list_for_sent2: List[str]
    input_puncted_word_index_list_for_sent2: List[int]
    pred_explanation_sequence_for_sent2: List[float]

@dataclass
class InstanceWithOldLabel(Instance):
    o_idx: str

@dataclass
class Evaluation_metric:
    synonym_ish_pre_for_entailment: float
    antonym_pre_for_contradiction: float
    hypernym_one_direction_pre_for_contradiction:float


@dataclass
class Evaluation_multiple_metric:
    synonym_ish_pre_for_entailment: float
    dangler_pre_for_entailment: float
    stop_pre_for_entailment: float
    hyper_pre_for_entailment: float
    antonym_pre_for_entailment: float

    synonym_ish_pre_for_contradiction: float
    dangler_pre_for_contradiction: float
    stop_pre_for_contradiction: float
    hyper_pre_for_contradiction: float
    antonym_pre_for_contradiction: float

    synonym_ish_pre_for_neutral: float
    dangler_pre_for_neutral: float
    stop_pre_for_neutral: float
    hyper_pre_for_neutral: float
    antonym_pre_for_neutral: float

@dataclass
class WordWithCharIndex:
    text:str
    start_word_index:int
    end_word_index:int
    score:float
    mark:str


@dataclass
class AnnotatedPhrase:
    ano_phrase_id: str
    high_low_level: str


    phrase_labels: List[str]
    annotators: List[int]

    premise_text: str
    start_premise: int
    end_premise: int


    hypothesis_text:str
    start_hypothesis: int
    end_hypothesis: int


@dataclass
class InstanceWithAnnotatedRelation(InstanceWithOldLabel):
    relation: List[AnnotatedPhrase]




@dataclass
class TokenizedInstance(Instance):
    part1_tokens: List[Token]
    part2_tokens: List[Token]

class NewTokenizedInstance(Instance):
    part1_words: List[Word]
    part2_words: List[Word]

@dataclass
class TxTokenizedInstance(TokenizedInstance):
    part1_map: TokenMap
    part2_map: TokenMap

@dataclass
class HFInstance(TxTokenizedInstance):
    """
    Subclass of tokenized transformer instance for HF models.
    """

    input_ids: torch.Tensor
    token_type_ids: torch.Tensor
    # roberta doesn't have this, so we will pass in a dummy tensor of shape 1 x len(input_ids)
    attention_mask: torch.Tensor



@dataclass
class ExplanationBase:
    instance_idx: str
    score: float

@dataclass
class ExplanationHighligthToken:
    explanation_text:str
    highlight_index:int

@dataclass
class ExplanationPhraseWithCharIndex(ExplanationBase):
    part1: PhraseWithCharIndex  # phrase from the first part
    part2: PhraseWithCharIndex  # phrase from the second part
    level: str = "NA"  # when from annotation, we should know the level, i.e. whether it's upper/lower level (premise/pleaf)
    relation: str = "NA"  # when from annotation, the relation, i.e., antonym, synonym, hypernym-p-2-h etc.
    annotator: str = "NA"  # when from annotation, the annotator id


@dataclass
class ExplanationToken(ExplanationBase):
    part1: Token  # tokens from the first part
    part2: Token  # tokens from the second part
    level: str = "NA"  # when from annotation, we should know the level, i.e. whether it's upper/lower level (premise/pleaf)
    label: str = "NA"  # when from annotation, the label, i.e., antonym, synonym, hypernym-p-2-h etc.
    annotator: str = "NA"  # when from annotation, the annotator id

@dataclass
class ExplanationTokenWithDirection(ExplanationToken):
    direction: str="no-define"
    part1: Token  # tokens from the first part
    part2: Token  # tokens from the second part
    level: str = "NA"  # when from annotation, we should know the level, i.e. whether it's upper/lower level (premise/pleaf)
    label: str = "NA"  # when from annotation, the label, i.e., antonym, synonym, hypernym-p-2-h etc.
    annotator: str = "NA"  # when from annotation, the annotator id

@dataclass
class ExplanationPhrase(ExplanationBase):
    part1: Phrase  # phrase from the first part
    part2: Phrase  # phrase from the second part
    level: str = "NA"  # when from annotation, we should know the level, i.e. whether it's upper/lower level (premise/pleaf)
    relation: str = "NA"  # when from annotation, the relation, i.e., antonym, synonym, hypernym-p-2-h etc.
    annotator: str = "NA"  # when from annotation, the annotator id

@dataclass
class ExplanationPhraseWithCharIndex(ExplanationBase):
    part1: PhraseWithCharIndex  # phrase from the first part
    part2: PhraseWithCharIndex  # phrase from the second part

@dataclass
class ExplanationPhraseWithCharIndexForTokenpair_newformat:
    start_subtoken_pos_1: int
    end_subtoken_pos_1: int
    start_subtoken_pos_2: int
    end_subtoken_pos_2: int
    text_1 : str
    text_2 : str
    score : float
    pair_id: int

@dataclass
class ExplanationPhraseWithCharIndexForHighlight(ExplanationBase):
    sentence_mark: int
    phrase:PhraseWithCharIndex

@dataclass
class ExplanationPhraseWithCharIndexForHighlight_newformat:
    sub_token_pos: int
    text : str
    score : float
    sentence_mark : int

@dataclass
class ExplanationPhraseWithCharIndexandPairindex(ExplanationPhraseWithCharIndex):
    pair_index: int


@dataclass
class ExplanationPhraseWithCharIndexandPairindexForHighlight(ExplanationPhraseWithCharIndexForHighlight):
    pair_index: int
    pair_mark : str

@dataclass
class InstanceWithGeneratedRelation(InstanceWithOldLabel):
    part1_with_explanation: str
    part2_with_explanation: str
    generated_relation: List[ExplanationPhraseWithCharIndexandPairindex]

@dataclass
class InstanceWithGeneratedRelationAttidandScores(Instance):
    generated_relation: List[ExplanationPhraseWithCharIndexandPairindex]
    attention_id: Tuple[int, ...]
    mechanistic_attention_score: float
    context_answer:str
    memory_answer:str
    answer_generated:str=""

@dataclass
class InstanceWithGeneratedRelationandLabels(Instance):
    generated_relation: List[ExplanationPhraseWithCharIndexandPairindex]
    prompt: str
    predicted_answer:str
    priority_pseudo_label:str
    weighted_pseudo_label:str
    prob :List[float]

@dataclass
class InstanceWithGeneratedRelationForHighlight(InstanceWithOldLabel):
    part1_with_explanation: str
    part2_with_explanation: str
    generated_relation_for_sent1: List[ExplanationPhraseWithCharIndexandPairindexForHighlight]
    generated_relation_for_sent2: List[ExplanationPhraseWithCharIndexandPairindexForHighlight]


@dataclass
class InstanceWithGeneratedRelationAttidandScoresForHighlight(Instance):
    generated_relation_top10_from_two_part2:List[ExplanationPhraseWithCharIndexandPairindexForHighlight]
    generated_relation_top10_from_part1: List[ExplanationPhraseWithCharIndexandPairindexForHighlight]
    generated_relation_top10_from_part2: List[ExplanationPhraseWithCharIndexandPairindexForHighlight]
    attention_id: Tuple[int, ...]
    mechanistic_attention_score: float
    context_answer:str
    memory_answer:str
    answer_generated:str=""

@dataclass
class InstanceWithGeneratedRelationAttidandScoresForHighlightWithCityName(Instance):
    country_name:str
    city_name:str
    rank_list:List[float]
    targeted_expls_with_rank:List[ExplanationPhraseWithCharIndexandPairindexForHighlight]
    generated_relation_top10_from_two_part2:List[ExplanationPhraseWithCharIndexandPairindexForHighlight]
    generated_relation_top10_from_part1: List[ExplanationPhraseWithCharIndexandPairindexForHighlight]
    generated_relation_top10_from_part2: List[ExplanationPhraseWithCharIndexandPairindexForHighlight]
    attention_id: Tuple[int, ...]
    mechanistic_attention_score: float
    context_answer:str
    memory_answer:str
    answer_generated:str=""

@dataclass
class InstanceWithGeneratedRelationID(InstanceWithGeneratedRelation):
    part1_with_explanation_input: str
    part2_with_explanation_input: str
    final_input_id:List[int]
    final_input_seg:List[int]
    final_input_attention_mask:List[int]

@dataclass
class TxInstanceWithGeneratedRelation(InstanceWithGeneratedRelation):
    tk_part1_with_explanation: str
    tk_part2_with_explanation: str



@dataclass
class OverlappedPhrase:
    overlapped_word_numer: int
    overlapped_word_proportion_of_annoated_span: float
    overlapped_word_proportion_of_extracted_span: float
    overlap_average_proportion: float

    annotated_span_text: List[str]
    annotated_span_index: List[List[int]]

    overlapped_span_text:  List[str]

    model_generated_span_text: List[str]
    model_generated_span_index: List[List[int]]

    annotated_span_label: str

    annotated_person_number: int


@dataclass
class ExplanationPhraseWithCandidateRelation(ExplanationPhraseWithCharIndex):
    candidate_relation: List[OverlappedPhrase]
    most_possible_label:str


@dataclass
class ExplanationPhraseMayWithCandidateRelation:
    instance_idx: int
    gold_label: str
    pred_label: str
    instance_sent1: str
    instance_sent2 : str
    score: int
    phrase_part1: str
    phrase_part2: str
    most_possible_label: str
    candidate_relation: List[OverlappedPhrase]


@dataclass
class ExplanationPhraseMayWithCandidateRelationandMostAnnotators:
    instance_idx: int
    gold_label: str
    pred_label: str
    instance_sent1: str
    instance_sent2: str
    score: int
    phrase_part1: str
    phrase_part2: str
    most_possible_label_with_most_annotators : str
    voted_number: int
    candidate_labels: List[str]
    candidate_relation: List[OverlappedPhrase]


@dataclass
class ExplanationPhraseWithDirection(ExplanationPhrase):
    direction: str = "no-define"
    part1: Phrase  # phrase from the first part
    part2: Phrase  # phrase from the second part
    level: str = "NA"  # when from annotation, we should know the level, i.e. whether it's upper/lower level (premise/pleaf)
    relation: str = "NA"  # when from annotation, the relation, i.e., antonym, synonym, hypernym-p-2-h etc.
    annotator: str = "NA"  # when from annotation, the annotator id


@dataclass
class InstanceExplanation:
    """
    Holds all explanations for an instance, both token level and phrase level.
    """

    instance_idx: str
    expl_tokens: List[ExplanationToken]
    expl_phrases: List[ExplanationPhrase]

@dataclass
class InstanceExplanationWithCharIndex:
    """
    Holds all explanations for an instance, both token level and phrase level.
    """

    instance_idx: str
    expl_phrases: List[ExplanationPhraseWithCharIndex]

@dataclass
class InstanceExplanationWithCharIndexForHighlight:
    """
    Holds all explanations for an instance, both token level and phrase level.
    """

    instance_idx: str
    expl_phrases_for_sent1: List[ExplanationPhraseWithCharIndex]
    expl_phrases_for_sent2: List[ExplanationPhraseWithCharIndex]


@dataclass
class InstanceExplanationWithCharIndexForTokenpair_newformat:
    instance_idx : int
    label_index: int
    part1 :str
    part2 :str
    token_pairs : List[ExplanationPhraseWithCharIndexForTokenpair_newformat]
@dataclass
class InstanceExplanationWithCharIndexForTokenpair_newformat_count_time:
    instance_idx : int
    label_index: int
    part1 :str
    part2 :str
    token_pairs : List[ExplanationPhraseWithCharIndexForTokenpair_newformat]
    count_time:float
@dataclass
class InstanceExplanationWithCharIndexForHighlight_newformat:
    instance_idx : int
    label_index: int
    part1 :str
    part2 :str
    highlights_for_sent1 : List[ExplanationPhraseWithCharIndexForHighlight_newformat]
    highlights_for_sent2 : List[ExplanationPhraseWithCharIndexForHighlight_newformat]
    highlights_for_all_sentences : List[ExplanationPhraseWithCharIndexForHighlight_newformat]

@dataclass
class InstanceExplanationWithCharIndexForHighlight_newformat_count_time:
    instance_idx : int
    label_index: int
    part1 :str
    part2 :str
    highlights_for_sent1 : List[ExplanationPhraseWithCharIndexForHighlight_newformat]
    highlights_for_sent2 : List[ExplanationPhraseWithCharIndexForHighlight_newformat]
    highlights_for_all_sentences : List[ExplanationPhraseWithCharIndexForHighlight_newformat]
    count_time:float

@dataclass
class InstanceExplanationWithCharIndexForHighlight_newformat_withannotation:
    instance_idx : int
    label_index: int
    part1 :str
    part2 :str
    highlights_for_all_sentences : List[ExplanationPhraseWithCharIndexForHighlight_newformat]
    gold_explanation_1: str
    gold_explanation_2: str
    gold_explanation_3: str

@dataclass
class InstanceExplanationWithCharIndexForHighlight_newformat_withannotation_token_lenght_and_time:
    instance_idx : int
    label_index: int
    part1 :str
    part2 :str
    highlights_for_all_sentences : List[ExplanationPhraseWithCharIndexForHighlight_newformat]
    gold_explanation_1: str
    gold_explanation_2: str
    gold_explanation_3: str
    all_token_length:int
    count_time:float
@dataclass
class InstanceExplanationWithCharIndexForHighlight_newformat_withannotation_inserted_word:
    instance_idx : int
    label_index: int
    part1 :str
    part2 :str
    highlights_for_all_sentences : List[ExplanationPhraseWithCharIndexForHighlight_newformat]
    gold_explanation_1: str
    gold_explanation_2: str
    gold_explanation_3: str
    inserted_word: str

@dataclass
class InstanceExplanationWithCharIndexForTokenpair_newformat_withannotation:
    instance_idx : int
    label_index: int
    part1 :str
    part2 :str
    token_pair_explanations : List[ExplanationPhraseWithCharIndexForTokenpair_newformat]
    gold_explanation_1: str
    gold_explanation_2: str
    gold_explanation_3: str
@dataclass
class InstanceExplanationWithCharIndexForTokenpair_newformat_withannotation_count_time:
    instance_idx : int
    label_index: int
    part1 :str
    part2 :str
    token_pair_explanations : List[ExplanationPhraseWithCharIndexForTokenpair_newformat]
    gold_explanation_1: str
    gold_explanation_2: str
    gold_explanation_3: str
    count_time:float
    all_token_length:int


@dataclass
class InstanceExplanationWithCharIndexForTokenpair_newformat_withannotation_inserted_word:
    instance_idx : int
    label_index: int
    part1 :str
    part2 :str
    token_pair_explanations : List[ExplanationPhraseWithCharIndexForTokenpair_newformat]
    gold_explanation_1: str
    gold_explanation_2: str
    gold_explanation_3: str
    inserted_word: str

@dataclass
class InstanceExplanationWithCharIndexForHighlight_newformat_2_withannotation:
    instance_idx : int
    label: str
    part1 :str
    part2 :str
    highlights_for_all_sentences : List[ExplanationPhraseWithCharIndexForHighlight_newformat]
    gold_explanation_1: str
    gold_explanation_2: str
    gold_explanation_3: str

@dataclass
class InstanceExplanationWithCharIndexForHighlight_newformat_2_withannotation_inserted_word:
    instance_idx : int
    label: str
    part1 :str
    part2 :str
    highlights_for_all_sentences : List[ExplanationPhraseWithCharIndexForHighlight_newformat]
    gold_explanation_1: str
    gold_explanation_2: str
    gold_explanation_3: str
    inserted_word:str

@dataclass
class InstanceExplanationWithWordIndex:
    """
    Holds all explanations for an instance, both token level and phrase level.
    """
    instance_idx: str
    expl_phrases: List[WordWithCharIndex]


@dataclass
class InstanceExplanationWithCandidateRelation:
    """
    Holds all explanations for an instance, both token level and phrase level.
    """
    instance_idx: str
    label_index: int
    gold_label: str
    pred_label: str
    part1_text: str
    part2_text: str
    explanations_with_possible_relation_lable: List[ExplanationPhraseWithCandidateRelation]
    explanations_without_possible_relation_lable : List[ExplanationPhraseWithCharIndex]


@dataclass
class InstanceExplanationMayWithCandidateRelation:
    instance_idx: str
    label_index: int
    gold_label: str
    pred_label: str
    part1_text: str
    part2_text: str
    explanations_with_possible_relation_lable: List[ExplanationPhraseMayWithCandidateRelation]
    explanations_without_possible_relation_lable: List[ExplanationPhraseMayWithCandidateRelation]


@dataclass
class InstanceExplanationWithDirection(InstanceExplanation):
    """
    Holds all explanations for an instance, both token level and phrase level.
    """

    expl_tokens: List[ExplanationToken]
    expl_phrases: List[ExplanationPhraseWithDirection]



@dataclass
class InstanceTextExplanation:
    instance_idx: str
    label_index: int
    part1: str
    part2: str
    level: Dict[str,List[ExplanationPhrase]]
    #expl_phrases: List[ExplanationPhrase]

@dataclass
class InstanceTextExplanationForAverage:
    instance_idx: str
    label_index: int
    gold_label:str
    pred_label:str
    part1: str
    part2: str
    level: Dict[str,List[ExplanationPhrase]]

@dataclass
class InstanceTextExplanationForWrongTwoScore:
    instance_idx: str
    label_index: int
    gold_label:str
    pred_label:str
    part1: str
    part2: str
    level: Dict[str,List[ExplanationPhraseWithDirection]]

@dataclass
class InstanceTextExplanation:
    instance_idx: str
    label_index: int
    gold_label:str
    pred_label:str
    part1: str
    part2: str
    level: Dict[str,List[ExplanationPhrase]]

@dataclass
class ComparativeExplanation:
    """
    a dataclass to make the comparison evaluation easier. There is a base explanation: which is supposed to be something like
    explanations derived from manual annotations/ some algorithmic process and an alternate explanation: which is supposed to be
    something like explanations created randomly.
    """

    instance_idx: str
    base: InstanceExplanation
    alternate: InstanceExplanation



@dataclass
class InstanceOutput:
    """
    This is very similar to SequenceClassifierOutput from HF, except the batch axis is removed.
    """

    instance_idx: str
    pred_class_label: Optional[str]
    pred_class_index: int
    logits: torch.FloatTensor  # (num_classes, 1)
    probs: torch.FloatTensor
    hidden_states: Optional[List[torch.FloatTensor]]
    # List of torch.FloatTensor (one for the output of the embeddings + one for the output of each layer) of shape
    # (sequence_length, hidden_size). If there are 12 layers, the List contains 13 such tensors.
    att_weights: Optional[List[torch.FloatTensor]]
    # Tuple of torch.FloatTensor (one for each layer) of shape (num_heads, sequence_length,
    # sequence_length). If there are 12 layers, the List contains 12 such tensors.


@dataclass
class InstanceOutputLayerHead:
    """
    InstanceOutput for a specific layer and head: we will not output the hidden states, and we will output the attention
    weights for a specific layer and head.
    """

    instance_idx: str
    pred_class_label: Optional[str]
    pred_class_index: int
    logits: torch.FloatTensor  # (num_classes, 1)
    probs: torch.FloatTensor
    att_weights: torch.FloatTensor  # (sequence_length, sequence_length)
