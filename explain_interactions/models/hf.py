from transformers import AutoModelForSequenceClassification,BartForSequenceClassification,T5ForConditionalGeneration,BartForConditionalGeneration,GPT2LMHeadModel,GPTNeoXForCausalLM,AutoModelForCausalLM
from explain_interactions.models import get_device
from explain_interactions.registry import register, MODEL
from explain_interactions.utils import conv_path
from explain_interactions.models.models_for_basemodel_with_inputid import Basemodel_with_inputid
from explain_interactions.models.train_config import get_config
import torch
import os

@register(_type=MODEL, _name="bert-base-uncased-snli")
class BertBaseUnCasedSNLI:
    @classmethod
    def load(cls, **kwargs):
        return AutoModelForSequenceClassification.from_pretrained("boychaboy/SNLI_bert-base-uncased", **kwargs).to(get_device())

@register(_type=MODEL, _name="bert-base-uncased")
class BertBaseUnCased:
    @classmethod
    def load(cls, **kwargs):
        return AutoModelForSequenceClassification.from_pretrained("google-bert/bert-base-uncased", **kwargs).to(get_device())


@register(_type=MODEL, _name="bert-base-cased-snli")
class BertBaseCasedSNLI:
    @classmethod
    def load(cls, **kwargs):
        return AutoModelForSequenceClassification.from_pretrained("<trained model path>", **kwargs).to(get_device())


@register(_type=MODEL, _name="bert-large-uncased-snli")
class BertLargeUnCasedSNLI:
    @classmethod
    def load(cls, **kwargs):
        return AutoModelForSequenceClassification.from_pretrained("boychaboy/SNLI_bert-large-uncased", **kwargs).to(
            get_device()
        )


@register(_type=MODEL, _name="bert-large-cased-snli")
class BertLargeCasedSNLI:
    @classmethod
    def load(cls, **kwargs):
        return AutoModelForSequenceClassification.from_pretrained("boychaboy/SNLI_bert-large-cased", **kwargs).to(get_device())


@register(_type=MODEL, _name="bert-base-uncased-fever")
class BertBaseUnCasedFever:
    @classmethod
    def load(cls, **kwargs):
        return AutoModelForSequenceClassification.from_pretrained("sagnikrayc/bert-base-uncased-fever", **kwargs).to(
            get_device()
        )


@register(_type=MODEL, _name="bert-base-cased-fever")
class BertBaseCasedFever:
    @classmethod
    def load(cls, **kwargs):
        return AutoModelForSequenceClassification.from_pretrained("sagnikrayc/bert-base-cased-fever", **kwargs).to(get_device())


@register(_type=MODEL, _name="bert-large-uncased-fever")
class BertLargeUnCasedFever:
    @classmethod
    def load(cls, **kwargs):
        return AutoModelForSequenceClassification.from_pretrained("sagnikrayc/bert-large-uncased-fever", **kwargs).to(
            get_device()
        )




@register(_type=MODEL, _name="bart-base-snli")
class BartBaseSNLI:
    @classmethod
    def load(cls, **kwargs):
        return BartForSequenceClassification.from_pretrained("<trained model path>", **kwargs).to(get_device())



@register(_type=MODEL, _name="bart-base-fever")
class BartBaseFEVER:
    @classmethod
    def load(cls, **kwargs):
        return BartForSequenceClassification.from_pretrained("<trained model path>", **kwargs).to(get_device())


