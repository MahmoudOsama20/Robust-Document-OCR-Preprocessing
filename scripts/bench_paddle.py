"""Run PaddleOCR (recognition only, PP-OCRv5 server model) on the packed benchmark data.

PaddlePaddle and PyTorch fight over CUDA libraries when they share a process, so the notebook
runs this script in its own virtual environment and reads the CSV it writes.

    python scripts/bench_paddle.py --pack <dir with frames.jsonl> --sets dev --out <dir>
Writes <out>/fields_<sets>_paddleocr.csv and <out>/info_paddleocr.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from docprep import bench

CARDS = ("card_raw", "card_prep")


def build(use_gpu: bool) -> list[bench.Setting]:
    import paddle
    from paddleocr import TextRecognition
    gpu = use_gpu and paddle.device.is_compiled_with_cuda()
    model = TextRecognition(model_name="PP-OCRv5_server_rec", device="gpu:0" if gpu else "cpu")

    def read(crop):  # type: ignore[no-untyped-def]
        res = list(model.predict(input=crop, batch_size=1))
        if not res:
            return "", -1.0
        return str(res[0]["rec_text"]), float(res[0]["rec_score"])

    name = "paddleocr" if gpu else "paddleocr_cpu"
    sync = paddle.device.cuda.synchronize if gpu else None
    return [bench.Setting(f"{name}:{c}", bench.crop_reader(read, c), (c,), sync) for c in CARDS]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", default=["dev"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args(argv)
    frames = bench.load_frames(args.pack, args.sets)
    mem0 = bench.gpu_used_mb()
    t0 = time.perf_counter()
    settings = build(not args.cpu)
    load_s = time.perf_counter() - t0
    fr = next(f for f in frames if f["located"])
    for s in settings:                                   # self-test, printed to the notebook
        cards = bench.load_cards(args.pack, fr, s.needs)
        for f in fr["fields"][:4]:
            import numpy as np
            text, conf = s.read(cards, np.asarray(f["box"], np.float32), f["ftype"])
            print(f"  {s.name:26s} {f['gt']!r:28} -> {text!r} ({conf:.2f})", flush=True)
    rows = bench.run_settings(args.pack, frames, settings)
    mem1 = bench.gpu_used_mb()
    gpu = settings[0].name == "paddleocr:card_raw"
    info = {"engine": "paddleocr", "load_s": round(load_s, 1), "device": "gpu" if gpu else "cpu",
            "gpu_mb_nvidia_smi_delta": None if mem0 is None or mem1 is None else round(mem1 - mem0),
            "torch_peak_alloc_mb": None}
    args.out.mkdir(parents=True, exist_ok=True)
    bench.write_rows(args.out / f"fields_{'_'.join(args.sets)}_paddleocr.csv", rows)
    (args.out / "info_paddleocr.json").write_text(json.dumps(info))
    print(info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
