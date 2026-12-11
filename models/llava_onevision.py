from core.registry import MODELS, register
from models.base import ModelAdapter


class LlavaOneVision(ModelAdapter):
    default_model_id = "lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct"

    def __init__(self, model_id=None, trust_remote_code: bool = True, **kw):
        super().__init__(model_id, trust_remote_code=trust_remote_code, **kw)


register(MODELS, "llava_ov2_8b")(
    lambda **kw: LlavaOneVision(
        kw.pop("model_id", "lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct"), **kw))
