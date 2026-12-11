from core.registry import MODELS, register
from models.base import ModelAdapter


class InternVL(ModelAdapter):
    default_model_id = "OpenGVLab/InternVL3_5-8B-HF"

    def _video_size(self) -> dict | None:
        """Square size whose patch grid is even, read from the model config."""
        vc = getattr(self.model.config, "vision_config", None)
        if vc is None:
            return None
        first = lambda v: v[0] if isinstance(v, (tuple, list)) else v
        img = first(getattr(vc, "image_size", None))
        patch = first(getattr(vc, "patch_size", None))
        if not img or not patch or (img // patch) % 2:
            return None            
        return {"height": img, "width": img}

    def _video_kwargs(self, inp):
        kw = {"videos": [list(inp.frames)], "do_sample_frames": False}
        size = self._video_size()
        if size:
            kw["size"] = size
        return kw


register(MODELS, "internvl35_8b")(
    lambda **kw: InternVL(kw.pop("model_id", "OpenGVLab/InternVL3_5-8B-HF"), **kw))
