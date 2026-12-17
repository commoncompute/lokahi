"""CPU vs Metal numerical parity tests for unquantized dense F32/BF16/F16 decoders.

Covers LightOnOCR-3's unquantized BF16 Qwen3.5 hybrid DeltaNet + attention
checkpoints and general dense BF16/F16/F32 checkpoints across:
- dense_embed_rows (embedding lookup)
- dense_mv (n=1 decode + add_dst)
- dense_mv_n (small-batch prefill, n <= 8)
- dense_mm_f (tiled 32x32 simdgroup_float8x8 prefill, n > 8 including edge tiles)
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from lokahi.fixtures import TinyDenseSpec, TinyQwen35Spec, write_tiny_dense, write_tiny_qwen35
from lokahi.formats.mlx_quant import QuantSpec, dequantize_affine
from lokahi.formats.safetensors import bf16_to_f32, f32_to_bf16, read_safetensors, write_safetensors

NATIVE_BIN = Path(__file__).resolve().parent.parent / "native" / "engine" / "build" / "lokahi"


def _dequantize_checkpoint_to_dense(src: Path, dst: Path, dtype: str) -> Path:
    """Converts a quantized synthetic checkpoint into an unquantized dense checkpoint."""
    dst.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    qcfg = cfg.pop("quantization", None) or cfg.pop("quantization_config", None) or {}
    cfg.pop("quantization_config", None)
    cfg["dtype"] = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}[dtype]
    if "text_config" in cfg and isinstance(cfg["text_config"], dict):
        cfg["text_config"]["dtype"] = cfg["dtype"]
    (dst / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    tensors, _meta = read_safetensors(src / "model.safetensors")
    names = set(tensors.keys())
    out_tensors: dict[str, tuple[str, np.ndarray]] = {}
    default_bits = int(qcfg.get("bits", 4))
    default_group = int(qcfg.get("group_size", 32))

    for name in sorted(names):
        if name.endswith(".scales") or name.endswith(".biases"):
            continue
        if name.endswith(".weight") and (name[:-7] + ".scales") in names:
            base = name[:-7]
            mod_q = qcfg.get(base, qcfg.get(base.removeprefix("language_model."), {}))
            bits = int(mod_q.get("bits", default_bits)) if isinstance(mod_q, dict) else default_bits
            group = int(mod_q.get("group_size", default_group)) if isinstance(mod_q, dict) else default_group
            _wd, words = tensors[name]
            sd, scales = tensors[base + ".scales"]
            _bd, biases = tensors[base + ".biases"]
            if sd == "BF16":
                scales = bf16_to_f32(scales)
                biases = bf16_to_f32(biases)
            else:
                scales = scales.astype(np.float32)
                biases = biases.astype(np.float32)
            mat = dequantize_affine(words, scales, biases, QuantSpec(group_size=group, bits=bits))
            if dtype == "BF16":
                out_tensors[name] = ("BF16", f32_to_bf16(mat))
            elif dtype == "F16":
                out_tensors[name] = ("F16", mat.astype(np.float16))
            else:
                out_tensors[name] = ("F32", mat.astype(np.float32))
        else:
            out_tensors[name] = tensors[name]

    write_safetensors(dst / "model.safetensors", out_tensors)
    return dst


def _run_generate(model_dir: Path, backend: str, tokens: list[int], max_tokens: int, kv_cache: str = "auto") -> dict:
    cmd = [
        str(NATIVE_BIN),
        "generate",
        "--model",
        str(model_dir),
        "--backend",
        backend,
        "--kv-cache",
        kv_cache,
        "--tokens",
        ",".join(str(t) for t in tokens),
        "--max-tokens",
        str(max_tokens),
        "--json",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(f"lokahi failed (rc={res.returncode}): {res.stderr}")
    return json.loads(res.stdout)


@pytest.mark.parametrize("dtype", ["BF16", "F16", "F32"])
@pytest.mark.parametrize("prompt_len", [5, 37])
def test_dense_qwen3_cpu_metal_parity(tmp_path: Path, dtype: str, prompt_len: int) -> None:
    if not NATIVE_BIN.exists():
        pytest.skip("native lokahi binary not built")
    qdir = write_tiny_dense(
        tmp_path / "q",
        TinyDenseSpec(model_type="qwen3", hidden_size=256, intermediate_size=384, num_hidden_layers=2, bits=4, group_size=32),
    )
    ddir = _dequantize_checkpoint_to_dense(qdir, tmp_path / f"dense-{dtype}", dtype)
    tokens = [1 + (i * 7) % 100 for i in range(prompt_len)]

    cpu = _run_generate(ddir, "cpu", tokens, max_tokens=6, kv_cache="f32")
    metal = _run_generate(ddir, "metal", tokens, max_tokens=6, kv_cache="paged-f16")
    assert metal["tokens"] == cpu["tokens"], (dtype, prompt_len, cpu, metal)


@pytest.mark.parametrize("prompt_len", [5, 40])
def test_dense_bf16_qwen35_lightonocr_family_cpu_metal_parity(tmp_path: Path, prompt_len: int) -> None:
    """Matches LightOnOCR-3-0.8B / 4B: unquantized BF16 Qwen3.5 (DeltaNet + full attention)."""
    if not NATIVE_BIN.exists():
        pytest.skip("native lokahi binary not built")
    qdir = write_tiny_qwen35(tmp_path / "q35", TinyQwen35Spec())
    ddir = _dequantize_checkpoint_to_dense(qdir, tmp_path / "dense-q35-bf16", "BF16")
    tokens = [2 + (i * 5) % 80 for i in range(prompt_len)]

    cpu = _run_generate(ddir, "cpu", tokens, max_tokens=6, kv_cache="f32")
    metal = _run_generate(ddir, "metal", tokens, max_tokens=6, kv_cache="paged-f16")
    assert metal["tokens"] == cpu["tokens"], (prompt_len, cpu, metal)
