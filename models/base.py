"""Model adapter interface plus the generation bookkeeping every adapter shares.

Two methods matter:
  generate(inp)              -> Generation, with per-token logprobs and entropies
  score(inp, target_text)    -> logprob of each target token under teacher forcing

"""
from __future__ import annotations

import torch

from transformers import AutoModelForImageTextToText, AutoProcessor

from core.schema import Generation, PreparedInput, effective_mode

TOP_K = 5


def resolve_attn(requested: str = "auto", prefer: str | None = None) -> str:
    if requested != "auto":
        return requested
    if prefer:                    # architecture rules out the usual choice
        return prefer
    try:
        from transformers.utils.import_utils import is_flash_attn_2_available
        if is_flash_attn_2_available():
            return "flash_attention_2"
    except Exception:
        pass
    return "sdpa"


def resolve_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def step_stats(logits: torch.Tensor, chosen_id: int) -> tuple[float, float, list]:
    logits = logits.float()
    logprobs = torch.log_softmax(logits, dim=-1)
    probs = logprobs.exp()
    terms = probs * logprobs
    entropy = -torch.where(torch.isfinite(terms), terms,
                           torch.zeros_like(terms)).sum().item()
    top = torch.topk(logprobs, min(TOP_K, logprobs.shape[-1]))
    return (
        logprobs[chosen_id].item(),
        entropy,
        [(int(i), float(v)) for i, v in zip(top.indices, top.values)],
    )


def build_generation(tokenizer, out, prompt_len: int, row: int = 0,
                     stop_ids: frozenset = frozenset()) -> Generation:
    new_ids = out.sequences[row, prompt_len:].tolist()
    for i, token_id in enumerate(new_ids):
        if token_id in stop_ids:
            new_ids = new_ids[: i + 1]
            break

    logprobs, entropies, top5 = [], [], []
    for step, token_id in enumerate(new_ids):
        lp, ent, tk = step_stats(out.scores[step][row], token_id)
        logprobs.append(lp)
        entropies.append(ent)
        top5.append(tk)

    return Generation(
        text=tokenizer.decode(new_ids, skip_special_tokens=True).strip(),
        token_ids=new_ids,
        token_logprobs=logprobs,
        token_entropies=entropies,
        top5=top5,
        finish_reason="stop" if new_ids and new_ids[-1] in stop_ids else "length",
    )


def answer_logprobs(model, inputs: dict, target_ids: torch.Tensor) -> torch.Tensor:
    prompt_ids = inputs["input_ids"]
    prompt_len = prompt_ids.shape[1]
    n_new = target_ids.shape[1]

    fwd = dict(inputs)
    fwd["input_ids"] = torch.cat([prompt_ids, target_ids.to(prompt_ids.device)], dim=1)
    for key, val in inputs.items():
        if key == "input_ids" or not torch.is_tensor(val):
            continue
        if val.dim() != 2 or val.shape[1] != prompt_len:
            continue          
        fill = 1 if key == "attention_mask" else 0
        pad = torch.full((val.shape[0], n_new), fill, dtype=val.dtype, device=val.device)
        fwd[key] = torch.cat([val, pad], dim=1)

    logits = model(**fwd).logits
    logprobs = torch.log_softmax(logits[0, prompt_len - 1: -1].float(), dim=-1)
    tgt = target_ids[0].to(logprobs.device)
    return logprobs[torch.arange(len(tgt)), tgt]


def teacher_forced_logprobs(model, inputs: dict, target_ids: torch.Tensor) -> list[float]:
    with torch.no_grad():
        return answer_logprobs(model, inputs, target_ids).tolist()


class ModelAdapter:

    name: str
    system_role = True      
    default_model_id = ""
    attn_prefer: str | None = None   
    auto_class = AutoModelForImageTextToText
    video_input = True     

    def __init__(self, model_id: str | None = None, dtype: str = "bfloat16",
                 attn: str = "auto", device: str = "auto",
                 trust_remote_code: bool = False,
                 adapter_path: str | None = None, **extra):
        self.name = model_id or self.default_model_id
        self.attn = resolve_attn(attn, self.attn_prefer)
        self.device = resolve_device(device)
        self.extra = extra
        tr = {"trust_remote_code": True} if trust_remote_code else {}
        self.processor = AutoProcessor.from_pretrained(self.name, **tr, **self._processor_kwargs())
        self.tokenizer = self.processor.tokenizer
        self.model = self.auto_class.from_pretrained(
            self.name, dtype=getattr(torch, dtype),
            attn_implementation=self.attn, device_map=self.device, **tr, **self._load_kwargs(),
        ).eval()

        self.adapter_path = adapter_path
        if adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path).merge_and_unload().eval()

    
    def _processor_kwargs(self) -> dict:
        return {}

    def _load_kwargs(self) -> dict:
        return {}

    def _chat_text(self, messages: list) -> str:
        return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _video_kwargs(self, inp: PreparedInput) -> dict:
        return {"videos": [list(inp.frames)], "do_sample_frames": False}

    def _image_kwargs(self, inp: PreparedInput) -> dict:
        return {"images": list(inp.frames)}

    def _build_inputs(self, inp: PreparedInput, mode: str, copies: int = 1) -> dict:
        q = inp.question

        if inp.frames is None:
            media, media_kw = [], {}
        elif effective_mode(mode, inp.nature) == "video":
            if not self.video_input:
                raise ValueError(f"{self.name} has no video input: run it in image mode")
            media, media_kw = [{"type": "video"}], self._video_kwargs(inp)
        else:
            media = [{"type": "image"} for _ in inp.frames]
            media_kw = self._image_kwargs(inp)

        messages = []
        if inp.system and self.system_role:
            messages.append({"role": "system",
                             "content": [{"type": "text", "text": inp.system}]})
        elif inp.system:
            q = f"{inp.system}\n\n{q}"
        messages.append({"role": "user",
                         "content": media + [{"type": "text", "text": q}]})

        text = self._chat_text(messages)
        if "images" in media_kw:
            media_kw["images"] = [list(media_kw["images"])] * copies
        for key in ("videos", "video_metadata"):
            if key in media_kw:
                media_kw[key] = list(media_kw[key]) * copies
        inputs = self.processor(text=[text] * copies, return_tensors="pt", **media_kw)
        return {k: v.to(self.model.device) if hasattr(v, "to") else v
                for k, v in inputs.items()}

    def stop_ids(self) -> frozenset:
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        return frozenset(eos if isinstance(eos, (list, tuple)) else [eos])

    def generate(
        self, inp: PreparedInput, mode: str = "video",
        max_new_tokens: int = 64, do_sample: bool = False,
        temperature: float = 1.0, num_return_sequences: int = 1, seed: int | None = None,
    ) -> list[Generation]:
        inputs = self._build_inputs(inp, mode, copies=num_return_sequences)
        prompt_len = inputs["input_ids"].shape[1]

        if seed is not None:
            torch.manual_seed(seed)

        kw = dict(max_new_tokens=max_new_tokens, do_sample=do_sample,
                  output_scores=True, return_dict_in_generate=True)
        if do_sample:
            kw.update(temperature=temperature, top_p=1.0, top_k=0)

        with torch.no_grad():
            out = self.model.generate(**inputs, **kw)

        stops = self.stop_ids()
        return [build_generation(self.tokenizer, out, prompt_len, i, stops)
                for i in range(num_return_sequences)]

    def score(self, inp: PreparedInput, target, mode: str = "video") -> list[float]:
        if isinstance(target, str):
            target_ids = self.tokenizer(
                target, return_tensors="pt", add_special_tokens=False
            ).input_ids
        else:
            target_ids = torch.tensor([list(target)], dtype=torch.long)
        inputs = self._build_inputs(inp, mode)
        return teacher_forced_logprobs(self.model, inputs, target_ids)
