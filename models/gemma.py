from core.registry import MODELS, register
from models.base import ModelAdapter


class Gemma(ModelAdapter):
    default_model_id = "google/gemma-4-12b-it"
    attn_prefer = "sdpa"


register(MODELS, "gemma4_12b")(
    lambda **kw: Gemma(kw.pop("model_id", "google/gemma-4-12b-it"), **kw))
