"""8-bit readers for the browser: each puzzle's reader quantized (int8 weights per channel, uint8 activations), about
3x faster on WebAssembly than the float one and a quarter of its size.

    pip install onnx onnxruntime
    python tools/quantize_onnx.py                    # every puzzle with checkpoints and saved real scans
    python tools/quantize_onnx.py --puzzle tangram --scans 20

Writes web/public/models/<puzzle>/reader.int8.onnx next to reader.onnx (tools/export_onnx.py); the page uses it when
it is there (?int8=0 to use the float one). The activation ranges are calibrated on the reader's real inputs: the
saved real scans (data/real/...), each photo located and cut exactly as a scan does, with its nudged looks. Afterwards
the quantized reader is compared with the float one on the same inputs (best guesses that differ, largest change in a
probability); check the scans too (web/tests/fast_eval.test.ts with READER=.../reader.int8.onnx).
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scanner.common import DATA, checkpoints_dir, read_photo  # noqa: E402
from tools.export_onnx import OUT, build, export, fix_pool  # noqa: E402

SOURCES = {"maltese": DATA / "real" / "pending", "tangram": DATA / "real" / "tangram" / "pending", "curvy": DATA / "real" / "curvy" / "pending",
           "megaminx": DATA / "real" / "megaminx" / "pending"}
#: Without saved real scans, a puzzle may calibrate on its rendered scans (folder of images/ and meta.jsonl, tools/
#: gen_dataset.py on branch full-version): twelve shots each.
RENDERED = {"megaminx": (Path.home() / "cube_scanner_data" / "megaminx" / "v1" / "scans", 12)}


def rendered_photos(key: str, scans: int):
    """(name, image bytes) per photo of the first ``scans`` rendered scans."""
    import json

    folder, per = RENDERED.get(key, (None, 0))
    if folder is None or not (folder / "meta.jsonl").exists():
        return []
    rows = [json.loads(line) for line in (folder / "meta.jsonl").read_text(encoding="utf-8").splitlines()[:scans * per]]
    out = []
    for r in rows:
        f = folder / r["file"]
        if f.exists():
            out.append(f.read_bytes())
    return out


def reader_inputs(key: str, v, scans: int, looks: int) -> list[dict[str, np.ndarray]]:
    """The reader's inputs for every photo of up to ``scans`` saved scans, one feed per look, as a scan cuts them."""
    feeds: list[dict[str, np.ndarray]] = []
    run = v.run

    def capture(model, *args):
        if model is v.reader:                                   # not the locator's runs
            for c, x in zip(args[0].cpu().numpy(), args[1].cpu().numpy()):
                feeds.append({"crops": c[None], "context": x[None]})
        return run(model, *args)

    v.run = capture
    try:
        dirs = sorted(p for p in SOURCES[key].iterdir() if (p / "shot0.jpg").exists())[:scans] if SOURCES[key].is_dir() else []
        photos = [(d / f"shot{k}.jpg").read_bytes() for d in dirs for k in range(6)] or rendered_photos(key, scans)
        for raw in photos:
            image = read_photo(raw)
            quad, _ = v.locate(image)
            if key == "curvy":
                from scanner.curvy.vision import picture_order
                quad = picture_order(quad)
            v.read(image, quad, looks=looks)
    finally:
        v.run = run
    return feeds


def main() -> None:
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puzzle", choices=["maltese", "tangram", "curvy", "megaminx"], action="append")
    ap.add_argument("--scans", type=int, default=6, help="saved real scans per puzzle to calibrate on (the first ones; the rest stay unseen for checking)")
    ap.add_argument("--looks", type=int, default=3, help="looks per photo (the nudged ones widen the ranges a little)")
    ap.add_argument("--method", choices=["minmax", "entropy", "percentile"], default="minmax")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    torch.manual_seed(0)
    for key in a.puzzle or ["maltese", "tangram", "curvy", "megaminx"]:
        if not (checkpoints_dir(key) / "reader.pt").exists():
            print(f"{key}: no reader in {checkpoints_dir(key)}, skipped")
            continue
        v, reader, (n, crop, ctx), outs = build(key)
        v.device = torch.device("cpu")
        v.locator.cpu().eval(), v.reader.cpu().eval(), reader.eval()
        feeds = reader_inputs(key, v, a.scans, a.looks)
        if not feeds:
            print(f"{key}: no saved real scans in {SOURCES[key]} to calibrate on, skipped")
            continue
        fix_pool(reader.reader, crop)
        with tempfile.TemporaryDirectory() as tmp:
            f32, pre = Path(tmp) / "reader.onnx", Path(tmp) / "reader.pre.onnx"
            args = (torch.from_numpy(feeds[0]["crops"]).repeat(2, 1, 1, 1, 1), torch.from_numpy(feeds[0]["context"]).repeat(2, 1, 1, 1))
            export(reader, args, f32, ["crops", "context"], outs, False)
            quant_pre_process(str(f32), str(pre))

            class Feeds(CalibrationDataReader):
                def __init__(self) -> None:
                    self.it = iter(feeds)

                def get_next(self):
                    return next(self.it, None)

            dst = a.out / key / "reader.int8.onnx"
            dst.parent.mkdir(parents=True, exist_ok=True)
            method = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy, "percentile": CalibrationMethod.Percentile}[a.method]
            quantize_static(str(pre), str(dst), Feeds(), quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8,
                            weight_type=QuantType.QInt8, per_channel=True, calibrate_method=method)
            # How far the 8-bit reader is from the float one on the same inputs.
            s32 = ort.InferenceSession(str(f32), providers=["CPUExecutionProvider"])
            s8 = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
            flips, total, worst = 0, 0, 0.0
            for f in feeds:
                for p, q in zip(s32.run(None, f), s8.run(None, f)):
                    flips += int((p.argmax(-1) != q.argmax(-1)).sum())
                    total += int(np.prod(p.shape[:-1]))
                    worst = max(worst, float(np.abs(p - q).max()))
        print(f"{key}: {dst.relative_to(ROOT) if dst.is_relative_to(ROOT) else dst}  {dst.stat().st_size / 1e6:.1f} MB  "
              f"calibrated on {len(feeds)} looks; best guesses that differ from the float reader {flips}/{total}, "
              f"largest change in a probability {worst:.3f}")


if __name__ == "__main__":
    main()
