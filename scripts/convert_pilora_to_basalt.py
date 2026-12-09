#!/usr/bin/env python3
"""Convert the AtomicChat Qwen4 Pi-LoRA safetensors adapter to Basalt's L39 format."""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path

TENSOR_LAYOUT = (
    ("base_model.model.model.layers.39.self_attn.q_proj.lora_A.weight", (8, 2048)),
    ("base_model.model.model.layers.39.self_attn.q_proj.lora_B.weight", (8192, 8)),
    ("base_model.model.model.layers.39.self_attn.v_proj.lora_A.weight", (8, 2048)),
    ("base_model.model.model.layers.39.self_attn.v_proj.lora_B.weight", (512, 8)),
)
MAGIC = 0x524C4950
HEADER = struct.Struct("<6IfI")


def read_safetensors(path: Path) -> tuple[dict, memoryview]:
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError("safetensors file is shorter than its length prefix")
    (header_size,) = struct.unpack_from("<Q", data)
    header_end = 8 + header_size
    if header_size == 0 or header_end > len(data):
        raise ValueError("invalid safetensors JSON header length")
    header = json.loads(data[8:header_end])
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be a JSON object")
    return header, memoryview(data)[header_end:]


def validate_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("peft_type") != "LORA":
        raise ValueError("adapter_config.json must describe a LoRA adapter")
    if config.get("r") != 8 or config.get("lora_alpha") != 16:
        raise ValueError("expected rank 8 and lora_alpha 16")
    targets = config.get("target_modules", "")
    if not isinstance(targets, str) or "layers\\.39" not in targets or "q_proj|v_proj" not in targets:
        raise ValueError("adapter_config.json does not target layer-39 q_proj/v_proj")
    return config


def convert(input_dir: Path, output_path: Path) -> None:
    if sys.byteorder != "little":
        raise RuntimeError("Basalt's binary format currently requires a little-endian host")
    validate_config(input_dir / "adapter_config.json")
    tensors, payload = read_safetensors(input_dir / "adapter_model.safetensors")
    entries = {name: value for name, value in tensors.items() if name != "__metadata__"}
    expected_names = {name for name, _ in TENSOR_LAYOUT}
    if set(entries) != expected_names:
        missing = sorted(expected_names - set(entries))
        extra = sorted(set(entries) - expected_names)
        raise ValueError(f"unexpected adapter tensor set; missing={missing}, extra={extra}")

    ordered_payloads: list[memoryview] = []
    ranges: list[tuple[int, int]] = []
    for name, shape in TENSOR_LAYOUT:
        entry = entries[name]
        if entry.get("dtype") != "F32" or entry.get("shape") != list(shape):
            raise ValueError(f"{name}: expected FP32 tensor with shape {shape}")
        offsets = entry.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError(f"{name}: invalid data_offsets")
        start, end = offsets
        expected_bytes = struct.calcsize("<f") * _product(shape)
        if not isinstance(start, int) or not isinstance(end, int) or end - start != expected_bytes:
            raise ValueError(f"{name}: payload size does not match shape")
        if start < 0 or end > len(payload):
            raise ValueError(f"{name}: payload range is outside the file")
        ranges.append((start, end))
        ordered_payloads.append(payload[start:end])

    if sorted(ranges) != _contiguous_ranges(ranges, len(payload)):
        raise ValueError("tensor payload ranges overlap or do not cover the safetensors data")

    output = HEADER.pack(MAGIC, 39, 8, 2048, 8192, 512, 2.0, 0)
    output += b"".join(bytes(tensor) for tensor in ordered_payloads)
    if len(output) != 409632:
        raise AssertionError(f"unexpected output size: {len(output)}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(output)
    print(f"Wrote {output_path} ({len(output)} bytes)")


def _product(values: tuple[int, ...]) -> int:
    result = 1
    for value in values:
        result *= value
    return result


def _contiguous_ranges(ranges: list[tuple[int, int]], total_size: int) -> list[tuple[int, int]]:
    expected = []
    offset = 0
    for start, end in sorted(ranges):
        if start != offset:
            raise ValueError("tensor payload ranges overlap or contain gaps")
        expected.append((start, end))
        offset = end
    if offset != total_size:
        raise ValueError("unreferenced data remains in the safetensors payload")
    return expected


def main() -> int:
    default_dir = os.environ.get("BASALT_PILORA_DIR", "C:/AI/models/qwen4-pi-lora")
    default_output = os.environ.get(
        "BASALT_PILORA_OUTPUT", "C:/AI/models/qwen4-pi-lora/pilora_l39.bin"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path(default_dir))
    parser.add_argument("--output", type=Path, default=Path(default_output))
    args = parser.parse_args()
    try:
        convert(args.input_dir, args.output)
    except (OSError, ValueError, json.JSONDecodeError, struct.error) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
