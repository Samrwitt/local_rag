#!/usr/bin/env python3
"""One-time export: MiniLM safetensors → ONNX (+ optional INT8) for Shelf.

Needs torch/transformers only on the builder machine. Runtime uses onnxruntime.
Vectors match the previous mean-pool + L2-normalize path (existing indexes OK).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def export(src: Path, dest: Path, *, quantize: bool = True) -> Path:
    import numpy as np
    import onnxruntime as ort
    import torch
    from transformers import AutoModel, AutoTokenizer

    dest.mkdir(parents=True, exist_ok=True)

    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
    ):
        p = src / name
        if p.is_file():
            shutil.copy2(p, dest / name)

    tokenizer = AutoTokenizer.from_pretrained(str(src), local_files_only=True)
    backbone = AutoModel.from_pretrained(str(src), local_files_only=True)
    backbone.eval()

    class PooledMiniLM(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.backbone = inner

        def forward(self, input_ids, attention_mask):
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            mask = attention_mask.unsqueeze(-1).float()
            summed = (out.last_hidden_state * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            pooled = summed / counts
            return torch.nn.functional.normalize(pooled, p=2, dim=1)

    model = PooledMiniLM(backbone)
    model.eval()

    sample = tokenizer(
        ["export probe", "second sentence for dynamic axes"],
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    )
    onnx_path = dest / "model.onnx"
    # Legacy exporter → single-file ONNX with dynamic batch/seq (no .onnx.data).
    torch.onnx.export(
        model,
        (sample["input_ids"], sample["attention_mask"]),
        str(onnx_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["sentence_embedding"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "sentence_embedding": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    with torch.no_grad():
        torch_out = model(sample["input_ids"], sample["attention_mask"]).cpu().numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(
        None,
        {
            "input_ids": sample["input_ids"].cpu().numpy(),
            "attention_mask": sample["attention_mask"].cpu().numpy(),
        },
    )[0]
    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    if max_diff > 1e-4:
        raise SystemExit(f"ONNX mismatch vs torch: max_diff={max_diff}")

    # Default runtime = FP32 for near-exact parity with the old torch index.
    # INT8 is optional (SHELF_EMBED_QUANT=1) for tiny machines.
    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        qpath = dest / "model.int8.onnx"
        quantize_dynamic(
            model_input=str(onnx_path),
            model_output=str(qpath),
            weight_type=QuantType.QInt8,
        )

    meta = {
        "base_model": "sentence-transformers/all-MiniLM-L6-v2",
        "pooling": "mean",
        "normalize": True,
        "dim": 384,
        "max_length": 256,
        "onnx": "model.onnx",
        "onnx_int8": "model.int8.onnx",
        "max_diff_vs_torch": max_diff,
    }
    (dest / "onnx_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (dest / "config.json").write_text(
        json.dumps(
            {
                "model_type": "bert",
                "hidden_size": 384,
                "shelf_onnx": True,
                "architectures": ["BertModel"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return onnx_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--src",
        type=Path,
        default=ROOT / "models" / "all-MiniLM-L6-v2",
        help="HF MiniLM folder with model.safetensors",
    )
    ap.add_argument(
        "--dest",
        type=Path,
        default=ROOT / "models" / "all-MiniLM-L6-v2-onnx",
        help="Output folder for ONNX + tokenizer",
    )
    ap.add_argument("--no-quantize", action="store_true")
    args = ap.parse_args()

    if not (args.src / "config.json").is_file():
        print(f"Missing source model at {args.src}", file=sys.stderr)
        return 1
    if not (args.src / "model.safetensors").is_file() and not (
        args.src / "pytorch_model.bin"
    ).is_file():
        print(f"No weights in {args.src}", file=sys.stderr)
        return 1

    out = export(args.src, args.dest, quantize=not args.no_quantize)
    size = out.stat().st_size
    data = out.with_suffix(out.suffix + ".data")
    if data.is_file():
        size += data.stat().st_size
    print(f"Exported {out} ({size / 1e6:.1f} MB total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
