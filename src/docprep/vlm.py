"""Phase B: Qwen2.5-VL reading of whole images (the notebook `notebooks/phase_b_qwen_vl.ipynb`).

Kept out of `bench.py` because it needs torch and transformers, which are imported only inside
the functions, so importing this module costs nothing and the project's own tests do not need
either library. Everything here is fixed in advance by docs/PHASE_B.md (rules 12-16): the three
prompts, the image size limits and the generation settings are not tuned after seeing results.
"""
from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
# Every input (photo or card) is resized to at most this many pixels (one visual token per
# 28x28 px), so the photo and the card get the same budget of visual tokens.
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 1280 * 28 * 28
MAX_NEW_TOKENS = 384
# Greedy decoding with the repetition penalty Qwen ships in generation_config.json, like the other
# engines are run with their own defaults.
REPETITION_PENALTY = 1.05

PROMPTS: dict[str, str] = {
    "P1": "Read all the text in this image. Output only the text, line by line, exactly as printed.",
    "P2": ("This is a photo of an identity document. Transcribe every piece of text on it: names, "
           "dates, numbers, codes and labels, exactly as written, one line each. Do not translate "
           "and do not explain."),
    "P3": ("Transcribe all text visible in this image, keeping line breaks and reading order. Include "
           "small print, numbers and codes. If something is unreadable, skip it instead of guessing."),
}

Image = NDArray[np.uint8]


@dataclass(frozen=True)
class Reading:
    text: str
    n_tokens: int          # generated tokens (including the end marker)
    truncated: bool        # stopped at max_new_tokens instead of by the model
    n_visual: int          # visual tokens the image became

    @property
    def degenerate(self) -> bool:
        """A text cut off at the token limit that holds no letter or digit, e.g. 384 times "!".
        That is what a half-precision overflow looks like (the logits turn to NaN and the
        first vocabulary entry wins every step), not something the model chose to write."""
        return self.truncated and not any(ch.isalnum() for ch in self.text)


class Reader:
    """A loaded model plus its processor; `read` turns images into texts in batches."""

    def __init__(self, model, processor, dtype: str, batch_size: int) -> None:  # type: ignore[no-untyped-def]
        self.model, self.processor, self.dtype, self.batch_size = model, processor, dtype, batch_size
        tok = processor.tokenizer
        tok.padding_side = "left"                      # generation needs left padding in a batch
        self.stop_ids = {i for i in (tok.convert_tokens_to_ids("<|im_end|>"),
                                     tok.convert_tokens_to_ids("<|endoftext|>"))
                         if i is not None and i != tok.unk_token_id}

    def _chat_text(self, prompt: str) -> str:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _read_batch(self, images: Sequence[Image], prompt: str, max_new_tokens: int) -> list[Reading]:
        import torch
        from PIL import Image as PILImage
        pil = [PILImage.fromarray(cv2.cvtColor(i, cv2.COLOR_BGR2RGB)) for i in images]
        text = self._chat_text(prompt)
        inputs = self.processor(text=[text] * len(pil), images=pil, padding=True, return_tensors="pt")
        dev = next(self.model.parameters()).device
        inputs = inputs.to(dev)
        grid = inputs["image_grid_thw"].prod(dim=1) // 4          # merge 2x2 patches per token
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None,
                                      repetition_penalty=REPETITION_PENALTY)
        gen = out[:, inputs["input_ids"].shape[1]:].cpu()
        texts = self.processor.batch_decode(gen, skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False)
        res = []
        for row, t, nv in zip(gen.tolist(), texts, grid.tolist(), strict=True):
            stop = next((k for k, tid in enumerate(row) if tid in self.stop_ids), None)
            n = len(row) if stop is None else stop + 1
            res.append(Reading(t.strip(), n, stop is None, int(nv)))
        return res

    def read(self, images: Sequence[Image], prompt: str,
             max_new_tokens: int = MAX_NEW_TOKENS) -> list[Reading]:
        """Texts for `images`, in order. A batch that runs out of GPU memory is split in halves."""
        import torch
        out: list[Reading] = []
        for i in range(0, len(images), self.batch_size):
            out += self._read_safe(list(images[i:i + self.batch_size]), prompt, max_new_tokens, torch)
        return out

    def _read_safe(self, images: list[Image], prompt: str, max_new_tokens: int, torch) -> list[Reading]:  # type: ignore[no-untyped-def]
        try:
            return self._read_batch(images, prompt, max_new_tokens)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(images) == 1:
                raise
            mid = len(images) // 2
            print(f"  out of memory at batch {len(images)}: splitting", flush=True)
            return (self._read_safe(images[:mid], prompt, max_new_tokens, torch)
                    + self._read_safe(images[mid:], prompt, max_new_tokens, torch))


DTYPES = ("float16", "float16_vf32", "float32")


def load(dtype: str = "float16", batch_size: int = 8, model_id: str = MODEL_ID) -> Reader:
    """Load Qwen2.5-VL-3B-Instruct. `float16` on GPU 0 first. `float16_vf32` is the same with the
    vision tower kept in float32; `float32` is spread over every GPU. The last two are engineering
    fallbacks for when fp16 gives garbage on a T4 (see `canary`), not tuning knobs."""
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    td = {"float16": torch.float16, "float16_vf32": torch.float16, "float32": torch.float32}[dtype]
    kw = {"device_map": {"": 0}} if dtype.startswith("float16") else {"device_map": "auto"}
    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, dtype=td, **kw)
    except TypeError:                                  # older transformers call it torch_dtype
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, torch_dtype=td, **kw)
    model.eval()
    if dtype == "float16_vf32":
        model.model.visual.float()          # the processor's pixel values are cast to the tower's dtype
    processor = AutoProcessor.from_pretrained(model_id, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    ip = processor.image_processor
    ip.min_pixels, ip.max_pixels = MIN_PIXELS, MAX_PIXELS
    if hasattr(ip, "size") and isinstance(ip.size, dict):
        ip.size = {"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS}
    print(f"transformers {transformers.__version__}, torch {torch.__version__}, {dtype}, batch {batch_size}")
    return Reader(model, processor, dtype, batch_size)


def render_test_image() -> Image:
    """A card-like picture with known text, for the self-test."""
    img = np.full((640, 1010, 3), 235, np.uint8)
    for k, line in enumerate(("PASSPORT", "SMITH ANNA", "No 4821 7365", "DATE OF BIRTH 14.03.1987")):
        cv2.putText(img, line, (40, 110 + k * 140), cv2.FONT_HERSHEY_SIMPLEX, 1.7, (20, 20, 20), 3,
                    cv2.LINE_AA)
    return img


def self_test(reader: Reader) -> dict:
    """The model must read the rendered text, and the pixel cap must hold. Raises if it does not,
    which is how a broken fp16 run (empty or garbage output) shows up before any real work."""
    img = render_test_image()
    t0 = time.perf_counter()
    (r,) = reader.read([img], PROMPTS["P1"], max_new_tokens=96)
    flat = "".join(ch for ch in r.text.upper() if ch.isalnum())
    ok = all(w in flat for w in ("PASSPORT", "SMITH", "4821", "1987"))
    info = {"ok": ok, "dtype": reader.dtype, "text": r.text, "n_visual_tokens": r.n_visual,
            "seconds": round(time.perf_counter() - t0, 2)}
    if r.n_visual > MAX_PIXELS // (28 * 28):
        raise RuntimeError(f"pixel cap not applied: {r.n_visual} visual tokens")
    if not ok:
        raise RuntimeError(f"self-test failed ({reader.dtype}): {r.text!r}")
    return info


def canary(reader: Reader, images: Sequence[Image], prompt: str | None = None, max_new_tokens: int = 24) -> dict:
    """Read `images` for a few tokens and count the degenerate outputs (`Reading.degenerate`).

    The self-test above uses one small picture and cannot see an overflow that only large inputs
    trigger, which is how the first fp16 dev run produced 384 "!" for 29% of the raw photos while
    the self-test passed. The notebook feeds this the frames that failed then, plus others; a
    precision passes only if none of them is degenerate.
    """
    res = reader.read(images, prompt or PROMPTS["P1"], max_new_tokens=max_new_tokens)
    return {"n": len(res), "degenerate": sum(r.degenerate for r in res), "dtype": reader.dtype,
            "median_visual_tokens": sorted(r.n_visual for r in res)[len(res) // 2] if res else 0}
