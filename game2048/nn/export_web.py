"""Export a trained Board2048Net checkpoint to float16 binary for the Chrome extension."""

from __future__ import annotations

import argparse
import json
import struct
import zlib
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from .config import ModelConfig
from .model import Board2048Net


def _write_png_rgb(path: Path, size: int, pixels: bytes) -> None:
    """Write an uncompressed-source RGBA PNG using only Python stdlib."""
    raw = bytearray()
    stride = size * 4
    for y in range(size):
        raw.append(0)  # filter type 0 (None)
        raw.extend(pixels[y * stride : (y + 1) * stride])

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), level=9))
        + chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _draw_rounded_icon(size: int) -> bytes:
    """Render a crisp 2048-gold rounded-square icon with a stylized 2x2 grid."""
    buf = bytearray(size * size * 4)
    radius = size * 0.22
    bg = (237, 194, 46, 255)      # 2048 gold
    inner = (187, 173, 160, 255)  # board brown
    tile_a = (242, 177, 121, 255) # 8 orange
    tile_b = (246, 124, 95, 255)  # 32 coral
    tile_c = (238, 228, 218, 255) # 2 cream
    tile_d = (237, 207, 114, 255) # 128 gold

    def in_round_rect(x: float, y: float, x0: float, y0: float, x1: float, y1: float, r: float) -> bool:
        if x < x0 or x > x1 or y < y0 or y > y1:
            return False
        cx = min(max(x, x0 + r), x1 - r)
        cy = min(max(y, y0 + r), y1 - r)
        return (x - cx) ** 2 + (y - cy) ** 2 <= r * r

    pad = size * 0.14
    gap = size * 0.06
    mid = size * 0.5
    tile_r = max(1.0, size * 0.07)

    for y in range(size):
        for x in range(size):
            px = x + 0.5
            py = y + 0.5
            if not in_round_rect(px, py, 0.0, 0.0, float(size), float(size), radius):
                color = (0, 0, 0, 0)
            elif in_round_rect(px, py, pad - gap * 0.4, pad - gap * 0.4, size - pad + gap * 0.4, size - pad + gap * 0.4, tile_r * 1.2):
                if in_round_rect(px, py, pad, pad, mid - gap * 0.5, mid - gap * 0.5, tile_r):
                    color = tile_c
                elif in_round_rect(px, py, mid + gap * 0.5, pad, size - pad, mid - gap * 0.5, tile_r):
                    color = tile_a
                elif in_round_rect(px, py, pad, mid + gap * 0.5, mid - gap * 0.5, size - pad, tile_r):
                    color = tile_b
                elif in_round_rect(px, py, mid + gap * 0.5, mid + gap * 0.5, size - pad, size - pad, tile_r):
                    color = tile_d
                else:
                    color = inner
            else:
                color = bg
            off = (y * size + x) * 4
            buf[off : off + 4] = color
    return bytes(buf)


def generate_icons(icons_dir: Path) -> None:
    """Create icon16.png, icon48.png, and icon128.png for the Chrome extension."""
    for sz in (16, 48, 128):
        _write_png_rgb(icons_dir / f"icon{sz}.png", sz, _draw_rounded_icon(sz))


def _verify_fp16_roundtrip(model_cfg: ModelConfig, state_dict: dict[str, torch.Tensor]) -> float:
    """Return max abs output error between float32 and fp16-quantized weights."""
    net_f32 = Board2048Net(model_cfg)
    net_f32.load_state_dict(state_dict)
    net_f32.eval()

    f16_state = {k: v.to(dtype=torch.float16).to(dtype=torch.float32) for k, v in state_dict.items()}
    net_f16 = Board2048Net(model_cfg)
    net_f16.load_state_dict(f16_state)
    net_f16.eval()

    rng = torch.Generator().manual_seed(2048)
    samples = torch.randint(0, 12, (16, model_cfg.size, model_cfg.size), dtype=torch.uint8, generator=rng)
    with torch.no_grad():
        out_f32 = net_f32(samples)
        out_f16 = net_f16(samples)
    return float((out_f32 - out_f16).abs().max().item())


def export_checkpoint(
    checkpoint_path: Path,
    out_dir: Path,
    icons_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Export checkpoint weights to `weights.fp16.bin` and `model_meta.json`."""
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model_cfg_dict = dict(ckpt["model_config"])
    model_cfg = ModelConfig.from_dict(model_cfg_dict)
    train_cfg = dict(ckpt.get("train_config", {}))
    state_dict: dict[str, torch.Tensor] = ckpt["online_state_dict"]

    out_dir.mkdir(parents=True, exist_ok=True)
    tensors_meta: list[dict[str, Any]] = []
    chunks: list[np.ndarray] = []
    offset = 0

    for name, tensor in state_dict.items():
        arr = tensor.detach().cpu().to(dtype=torch.float16).contiguous().numpy()
        arr_le = arr.astype("<f2", copy=False).reshape(-1)
        length = int(arr_le.size)
        tensors_meta.append(
            {
                "name": name,
                "shape": [int(d) for d in tensor.shape],
                "offset": offset,
                "length": length,
            }
        )
        chunks.append(arr_le)
        offset += length

    weights_path = out_dir / "weights.fp16.bin"
    flat = np.concatenate(chunks) if chunks else np.empty((0,), dtype="<f2")
    flat.tofile(weights_path)

    max_err = _verify_fp16_roundtrip(model_cfg, state_dict)
    meta: dict[str, Any] = {
        "model_config": model_cfg.to_dict(),
        "gamma": float(train_cfg.get("gamma", 0.995)),
        "reward_scale": float(train_cfg.get("reward_scale", 1.0 / 2048.0)),
        "env_steps": int(ckpt.get("env_steps", 0)),
        "num_updates": int(ckpt.get("num_updates", 0)),
        "best_eval_score": float(ckpt.get("best_eval_score", 0.0)),
        "extra": ckpt.get("extra", {}),
        "dtype": "float16",
        "total_params": offset,
        "fp16_max_abs_err": max_err,
        "source_checkpoint": str(checkpoint_path),
        "tensors": tensors_meta,
    }
    meta_path = out_dir / "model_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if icons_dir is not None:
        generate_icons(icons_dir)

    return meta


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export a trained Board2048Net checkpoint to float16 web format."
    )
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/run1/best.pt",
        help="Path to .pt checkpoint (default: checkpoints/run1/best.pt).",
    )
    parser.add_argument(
        "--out",
        default="chrome_extension/model",
        help="Output directory for weights.fp16.bin and model_meta.json.",
    )
    parser.add_argument(
        "--icons-dir",
        default="chrome_extension/icons",
        help="Directory to generate extension PNG icons (pass empty string to skip).",
    )
    args = parser.parse_args(argv)

    ckpt_path = Path(args.checkpoint)
    out_dir = Path(args.out)
    icons_dir = Path(args.icons_dir) if args.icons_dir else None
    meta = export_checkpoint(ckpt_path, out_dir, icons_dir=icons_dir)
    size_mb = (out_dir / "weights.fp16.bin").stat().st_size / (1024 * 1024)
    print(
        f"Exported {meta['total_params']:,} params ({size_mb:.2f} MB float16) "
        f"from {ckpt_path} -> {out_dir}\n"
        f"  env_steps={meta['env_steps']} best_eval_score={meta['best_eval_score']:.1f} "
        f"gamma={meta['gamma']} fp16_max_abs_err={meta['fp16_max_abs_err']:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
