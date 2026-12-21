"""Export every puzzle's networks to ONNX for the browser (web/public/models/<puzzle>/{locator,reader}.onnx).

    pip install onnx onnxruntime            # once, besides the scanner's own requirements
    python tools/export_onnx.py             # all puzzles whose checkpoints are in data/checkpoints
    python tools/export_onnx.py --puzzle tangram --fp32

The graphs take the pictures as uint8, as the networks do:
    locator  image (B, 3, 320, 320)                 -> heatmap logits (B, maps, 80, 80)
    reader   crops (B, n, 3, S, S), context (B, 3, C, C) -> probabilities (B, n, 8)   (temperature applied)
             the Maltese Gear Cube's: star (B, 4, 6), gear_colour (B, 4, 6), gear_quarter (B, 4, 4),
             edge (B, 4, 2, 6), centre (B, 4, 6)
B is free (the reader's B is the number of looks). Weights are stored as float16 with a Cast to float32 in front of
each (half the download; ONNX Runtime folds the casts when it loads, so the maths is float32). ``--fp32`` keeps them
as they are. Each export is checked against PyTorch on the CPU.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scanner.common import checkpoints_dir  # noqa: E402
from scanner.vision import LOCATOR_INPUT  # noqa: E402

OUT = ROOT / "web" / "public" / "models"
OPSET = 17


class Probs(nn.Module):
    """A reader whose output is its calibrated probabilities."""

    def __init__(self, reader: nn.Module, names: tuple[str, ...] | None) -> None:
        super().__init__()
        self.reader, self.names = reader, names

    def forward(self, crops: torch.Tensor, context: torch.Tensor):
        p = self.reader.probabilities(self.reader(crops, context))
        return tuple(p[k] for k in self.names) if self.names else p


class FixedAdaptivePool(nn.Module):
    """AdaptiveAvgPool2d for one known input size, written as slices (the ONNX exporter cannot size the adaptive
    one once the batch is free). Windows as PyTorch's: [floor(i * n / out), ceil((i + 1) * n / out))."""

    def __init__(self, size: int, out: int) -> None:
        super().__init__()
        self.windows = [(i * size // out, -(-(i + 1) * size // out)) for i in range(out)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = [torch.cat([x[:, :, a:b, c:d].mean((2, 3), keepdim=True) for c, d in self.windows], 3) for a, b in self.windows]
        return torch.cat(rows, 2)


def fix_pool(reader: nn.Module, crop: int) -> None:
    """The PositionReader's pool, for crops of ``crop`` pixels (its trunk divides by 16, rounding up)."""
    pool = getattr(reader, "pool", None)
    if isinstance(pool, nn.AdaptiveAvgPool2d):
        size = crop
        for _ in range(4):                                      # conv1 and layers 2-4 halve, rounding up
            size = (size + 1) // 2
        out = pool.output_size if isinstance(pool.output_size, int) else pool.output_size[0]
        reader.pool = FixedAdaptivePool(size, out)


def build(key: str):
    """(vision, locator, reader wrapper, reader input shapes, reader output names) for one puzzle."""
    if key == "maltese":
        from scanner.maltese.vision import CONTEXT, CROP, CROPS, MalteseVision, SlotReader
        v = MalteseVision(device="cpu").load()
        return v, Probs(v.reader, SlotReader.OUTPUTS), (len(CROPS), CROP, CONTEXT), list(SlotReader.OUTPUTS)
    if key == "tangram":
        from scanner.tangram.vision import CONTEXT, CROP, TangramVision
        v = TangramVision(device="cpu").load()
        return v, Probs(v.reader, None), (v.geom.n, CROP, CONTEXT), ["probs"]
    if key == "curvy":
        from scanner.curvy.vision import CONTEXT, CROP, CurvyVision
        v = CurvyVision(device="cpu").load()
        return v, Probs(v.reader, None), (v.geom.n, CROP, CONTEXT), ["probs"]
    if key == "megaminx":
        from scanner.megaminx.vision import CONTEXT, CROP, MegaminxVision
        v = MegaminxVision(device="cpu").load()
        return v, Probs(v.reader, None), (v.geom.n, CROP, CONTEXT), ["probs"]
    raise ValueError(key)


def store_half(path: Path) -> None:
    """Float32 weights (1024 values or more) -> float16 initialisers, each behind a Cast to float32."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(path))
    g = model.graph
    casts = []
    for init in list(g.initializer):
        if init.data_type != TensorProto.FLOAT:
            continue
        a = numpy_helper.to_array(init)
        if a.size < 1024:
            continue
        name = init.name
        half = numpy_helper.from_array(a.astype(np.float16), name + "__f16")
        g.initializer.remove(init)
        g.initializer.append(half)
        casts.append(helper.make_node("Cast", [half.name], [name], to=TensorProto.FLOAT, name=name + "__cast"))
    for i, node in enumerate(casts):
        g.node.insert(i, node)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def export(module: nn.Module, args: tuple, path: Path, inputs: list[str], outputs: list[str], half: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dyn = {n: {0: "batch"} for n in inputs + outputs}
    torch.onnx.export(module, args, str(path), input_names=inputs, output_names=outputs, dynamic_axes=dyn, opset_version=OPSET,
                      do_constant_folding=True, dynamo=False)
    if half:
        store_half(path)


def check(module: nn.Module, args: tuple, path: Path, inputs: list[str]) -> float:
    import onnxruntime as ort

    with torch.no_grad():
        want = module(*args)
    want = [want] if isinstance(want, torch.Tensor) else list(want)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {n: a.numpy() for n, a in zip(inputs, args)})
    return max(float(np.abs(w.numpy() - g).max()) for w, g in zip(want, got))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puzzle", choices=["maltese", "tangram", "curvy", "megaminx"], action="append")
    ap.add_argument("--fp32", action="store_true", help="store float32 weights (twice the size)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    torch.manual_seed(0)
    for key in a.puzzle or ["maltese", "tangram", "curvy", "megaminx"]:
        if not all((checkpoints_dir(key) / f"{n}.pt").exists() for n in ("locator", "reader")):
            print(f"{key}: no checkpoints in {checkpoints_dir(key)}, skipped")
            continue
        v, reader, (n, crop, ctx), outs = build(key)
        v.locator.eval(), reader.eval()
        with torch.no_grad():
            probe = torch.randint(0, 256, (1, n, 3, crop, crop), dtype=torch.uint8), torch.randint(0, 256, (1, 3, ctx, ctx), dtype=torch.uint8)
            before = reader(*probe)
            fix_pool(reader.reader, crop)
            after = reader(*probe)
            assert all(torch.allclose(b, c, atol=1e-6) for b, c in zip(*(([x] if isinstance(x, torch.Tensor) else x) for x in (before, after))))
        image = torch.randint(0, 256, (1, 3, LOCATOR_INPUT, LOCATOR_INPUT), dtype=torch.uint8)
        crops = torch.randint(0, 256, (2, n, 3, crop, crop), dtype=torch.uint8)
        context = torch.randint(0, 256, (2, 3, ctx, ctx), dtype=torch.uint8)
        for name, module, args, inputs, outputs in (("locator", v.locator, (image,), ["image"], ["heatmap"]),
                                                    ("reader", reader, (crops, context), ["crops", "context"], outs)):
            path = a.out / key / f"{name}.onnx"
            export(module, args, path, inputs, outputs, not a.fp32)
            err = check(module, args, path, inputs)
            print(f"{key} {name}: {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}  {path.stat().st_size / 1e6:.1f} MB  "
                  f"largest difference from PyTorch {err:.2e}")


if __name__ == "__main__":
    main()
