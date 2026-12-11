import re

from core.registry import MODELS, register
from models.base import ModelAdapter

_DEFAULT_SYSTEM = re.compile(r"\[SYSTEM_PROMPT\].*?\[/SYSTEM_PROMPT\]", re.S)


class Ministral(ModelAdapter):
    default_model_id = "mistralai/Ministral-3-8B-Instruct-2512"
    video_input = False

    def __init__(self, model_id=None, fp8: bool = False, **kw):
        self.fp8 = fp8
        super().__init__(model_id or self.default_model_id, **kw)
        self.model.generation_config.max_length = None

    def _processor_kwargs(self) -> dict:
        return {"fix_mistral_regex": True}

    def _load_kwargs(self) -> dict:
        if self.fp8:
            return {}
        from transformers import FineGrainedFP8Config
        return {"quantization_config": FineGrainedFP8Config(dequantize=True)}

    def _chat_text(self, messages: list) -> str:
        text = super()._chat_text(messages)
        if messages[0]["role"] != "system":        
            text = _DEFAULT_SYSTEM.sub("", text, count=1)
        return text


register(MODELS, "ministral3_8b")(lambda **kw: Ministral(**kw))
