from explain_interactions.datamodels import HFInstance
from explain_interactions.dataloaders import EIDataLoader
from transformers import (
    AutoTokenizer,
    PreTrainedTokenizer,
    PreTrainedTokenizerFast,
)
import torch
from torch.utils.data import DataLoader, SequentialSampler
from transformers.tokenization_utils_base import PaddingStrategy
from dataclasses import dataclass
from typing import Dict, List, Optional, Union
from explain_interactions.registry import register, DATA_LOADER


@dataclass
class DataCollatorWithPadding:
    """
    Data collator that will dynamically pad the inputs received.
    This is modified from transformers code. See the definitions there.
    """

    tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast]
    padding: Union[bool, str, PaddingStrategy] = True
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        batch = self.tokenizer.pad(
            [
                {"input_ids": x["input_ids"], "token_type_ids": x["token_type_ids"], "attention_mask": x["attention_mask"]}
                for x in features
            ],
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
            return_attention_mask=True,
        )
        first = features[0]
        for k, v in first.items():
            if k in ["input_ids", "attention_mask", "token_type_ids"]:
                continue
            elif isinstance(v, torch.Tensor):
                batch[k] = torch.stack([f[k] for f in features])
            elif not isinstance(v, str):
                batch[k] = torch.tensor([f[k] for f in features])
            else:
                batch[k] = [f[k] for f in features]
        return batch
from transformers import PreTrainedTokenizer
import torch
from typing import List, Dict, Union, Optional
from dataclasses import dataclass

@dataclass
class DataCollatorWithPaddingPythia:
    """
    Data collator that will dynamically pad the inputs received for Pythia.
    """

    tokenizer: Union[PreTrainedTokenizer]
    padding: Union[bool, str] = True
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # Ensure that pad_token is set correctly for Pythia
        if self.tokenizer.pad_token is None:
            # Assuming Pythia uses eos_token for padding if pad_token is not defined
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Pad the input features using the tokenizer
        batch = self.tokenizer.pad(
            [
                {"input_ids": x["input_ids"], "attention_mask": x["attention_mask"]}
                for x in features
            ],
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
            return_attention_mask=True,
        )

        first = features[0]
        for k, v in first.items():
            if k in ["input_ids", "attention_mask"]:
                continue  # Skip token-specific keys
            elif isinstance(v, torch.Tensor):
                batch[k] = torch.stack([f[k] for f in features])
            elif not isinstance(v, str):
                batch[k] = torch.tensor([f[k] for f in features])
            else:
                batch[k] = [f[k] for f in features]

        return batch



@dataclass
class DataCollatorWithPaddingGPT2:
    """
    Data collator that will dynamically pad the inputs received for GPT-2.
    This is modified from transformers code to work with GPT-2 which doesn't have a dedicated padding token.
    """

    tokenizer: Union[PreTrainedTokenizer]
    padding: Union[bool, str] = True
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # Ensure that pad_token is set to eos_token for GPT-2
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token  # Use eos_token for padding

        # Pad the input features
        batch = self.tokenizer.pad(
            [
                {"input_ids": x["input_ids"], "attention_mask": x["attention_mask"]}
                for x in features
            ],
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
            return_attention_mask=True,
        )

        first = features[0]
        for k, v in first.items():
            if k in ["input_ids", "attention_mask"]:
                continue  # Skip token-specific keys
            elif isinstance(v, torch.Tensor):
                batch[k] = torch.stack([f[k] for f in features])
            elif not isinstance(v, str):
                batch[k] = torch.tensor([f[k] for f in features])
            else:
                batch[k] = [f[k] for f in features]

        return batch




class HfEIDataLoader(EIDataLoader):
    def __init__(self, batchsz, **kwargs):
        super().__init__(batchsz, **kwargs)
        self.max_length = kwargs.get("max_length")
        self.sampler = SequentialSampler

    def __call__(self, instances: List[HFInstance], *args, **kwargs) -> DataLoader:
        data = [
            {
                "attention_mask": _instance.attention_mask,
                "input_ids": _instance.input_ids,
                "token_type_ids": _instance.token_type_ids,
                "idx": _instance.idx,
                "y": _instance.label_index,
                # ""
            }
            for _instance in instances
        ]
        return DataLoader(
            dataset=data,
            sampler=self.sampler(data),
            batch_size=self.batchsz,
            collate_fn=DataCollatorWithPadding(self.tokenizer, padding="longest", max_length=self.tokenizer.model_max_length),
        )

class HfEIDataLoaderGPT2(EIDataLoader):
    def __init__(self, batchsz, **kwargs):
        super().__init__(batchsz, **kwargs)
        self.max_length = kwargs.get("max_length")
        self.sampler = SequentialSampler

    def __call__(self, instances: List[HFInstance], *args, **kwargs) -> DataLoader:
        data = [
            {
                "attention_mask": _instance.attention_mask,
                "input_ids": _instance.input_ids,
                "token_type_ids": _instance.token_type_ids,
                "idx": _instance.idx,
                "y": _instance.label_index,
                # ""
            }
            for _instance in instances
        ]
        return DataLoader(
            dataset=data,
            sampler=self.sampler(data),
            batch_size=self.batchsz,
            collate_fn=DataCollatorWithPaddingGPT2(self.tokenizer, padding="longest", max_length=self.tokenizer.model_max_length),
        )
class HfEIDataLoaderPythia(EIDataLoader):
    def __init__(self, batchsz, **kwargs):
        super().__init__(batchsz, **kwargs)
        self.max_length = kwargs.get("max_length")
        self.sampler = SequentialSampler

    def __call__(self, instances: List[HFInstance], *args, **kwargs) -> DataLoader:
        """
        Convert instances to a format compatible with Pythia's tokenizer and model.
        """
        data = [
            {
                "attention_mask": _instance.attention_mask,
                "input_ids": _instance.input_ids,
                "idx": _instance.idx,
                "y": _instance.label_index,  # Target label
            }
            for _instance in instances
        ]
        return DataLoader(
            dataset=data,
            sampler=self.sampler(data),
            batch_size=self.batchsz,
            collate_fn=DataCollatorWithPaddingPythia(
                self.tokenizer, padding="longest", max_length=self.tokenizer.model_max_length
            ),
        )

from typing import List, Dict, Union, Optional
import torch
from torch.utils.data import DataLoader, SequentialSampler
from transformers import PreTrainedTokenizerBase
from dataclasses import dataclass
@dataclass
class DataCollatorWithPaddingQwen:
    """
    Data collator for Qwen-2.5-14B-Instruct with proper padding support.
    """

    tokenizer: PreTrainedTokenizerBase
    padding: Union[bool, str] = True
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # Ensure pad_token is set for Qwen
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token  # Set pad_token to eos_token if not already set

        # Dynamically pad the input features
        batch = self.tokenizer.pad(
            [
                {"input_ids": x["input_ids"], "attention_mask": x["attention_mask"]}
                for x in features
            ],
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
            return_attention_mask=True,
        )

        # Handle other keys in the features (e.g., idx, y)
        first = features[0]
        for k, v in first.items():
            if k in ["input_ids", "attention_mask"]:
                continue  # Skip token-specific keys
            elif isinstance(v, torch.Tensor):
                batch[k] = torch.stack([f[k] for f in features])
            elif not isinstance(v, str):
                batch[k] = torch.tensor([f[k] for f in features])
            else:
                batch[k] = [f[k] for f in features]

        return batch


class HfEIDataLoaderQwen(EIDataLoader):
    def __init__(self, batchsz, **kwargs):
        super().__init__(batchsz, **kwargs)
        self.max_length = kwargs.get("max_length")
        self.sampler = SequentialSampler

    def __call__(self, instances: List[HFInstance], *args, **kwargs) -> DataLoader:
        # Prepare data for the DataLoader
        data = [
            {
                "attention_mask": _instance.attention_mask,
                "input_ids": _instance.input_ids,
                "token_type_ids": _instance.token_type_ids,  # Keep token_type_ids in case Qwen uses it
                "idx": _instance.idx,
                "y": _instance.label_index,
            }
            for _instance in instances
        ]
        return DataLoader(
            dataset=data,
            sampler=self.sampler(data),
            batch_size=self.batchsz,
            collate_fn=DataCollatorWithPaddingQwen(
                tokenizer=self.tokenizer,
                padding="longest",
                max_length=self.tokenizer.model_max_length,
            ),
        )


@register(_name="bert-small-snli", _type=DATA_LOADER)
class PrajjwalBertSmall(HfEIDataLoader):
    def __init__(self, batchsz, **kwargs):
        super().__init__(batchsz, **kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained("prajjwal1/bert-small")
@register(_name="bert-base-cased-fever", _type=DATA_LOADER)
class BertBaseCasedFever(HfEIDataLoader):
    def __init__(self, batchsz, **kwargs):
        super().__init__(batchsz, **kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained("sagnikrayc/bert-base-cased-fever")



@register(_name="bert-base-cased-snli", _type=DATA_LOADER)
class BertBaseCasedSNLI(HfEIDataLoader):
    def __init__(self, batchsz, **kwargs):
        super().__init__(batchsz, **kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained("boychaboy/SNLI_bert-base-cased")

@register(_name="bert-base-uncased-snli", _type=DATA_LOADER)
class BertBaseUnCasedSNLI(HfEIDataLoader):
    def __init__(self, batchsz, **kwargs):
        super().__init__(batchsz, **kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained("boychaboy/SNLI_bert-base-uncased")

@register(_name="bert-base-uncased", _type=DATA_LOADER)
class BertBaseUnCased(HfEIDataLoader):
    def __init__(self, batchsz, **kwargs):
        super().__init__(batchsz, **kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")



@register(_name="bart-base", _type=DATA_LOADER)
class BartBaseSNLI(HfEIDataLoader):
    def __init__(self, batchsz, **kwargs):
        super().__init__(batchsz, **kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained("facebook/bart-base")



@register(_name="bert-base-uncased-fever", _type=DATA_LOADER)
class BertBaseUnCasedFever(HfEIDataLoader):
    def __init__(self, batchsz, **kwargs):
        super().__init__(batchsz, **kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained("sagnikrayc/bert-base-uncased-fever")


