from transformers.video_utils import VideoMetadata

from core.registry import MODELS, register
from models.base import ModelAdapter

FALLBACK_FPS = 8.0


class Qwen3VL(ModelAdapter):
    default_model_id = "Qwen/Qwen3-VL-8B-Instruct"

    def _video_kwargs(self, inp):
        n = len(inp.frames)
        w, h = inp.frames[0].size
        meta = VideoMetadata(
            total_num_frames=n,
            fps=inp.fps or FALLBACK_FPS,
            frames_indices=list(range(n)),  
            width=w, height=h,
        )
        return {
            "videos": [list(inp.frames)],
            "video_metadata": [meta],
            "do_sample_frames": False,
            "cap_pixels_per_frame": self.extra.get("cap_pixels_per_frame", True),
        }


register(MODELS, "qwen3vl_8b")(
    lambda **kw: Qwen3VL(kw.pop("model_id", "Qwen/Qwen3-VL-8B-Instruct"), **kw))
