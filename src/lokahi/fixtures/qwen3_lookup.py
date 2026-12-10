"""A generated one-layer Qwen3 checkpoint with a known register-lookup answer."""

from pathlib import Path
import json

import numpy as np

from ..formats.mlx_quant import pack_affine
from ..formats.safetensors import f32_to_bf16, write_safetensors
from .dense_tiny import TinyDenseSpec


def write_qwen3_lookup(directory: Path) -> Path:
    """Encode two record addresses and two payloads with exact affine weights."""
    directory.mkdir(parents=True, exist_ok=False)
    spec = TinyDenseSpec(
        model_type="qwen3", vocab_size=32, hidden_size=64, intermediate_size=64,
        head_dim=64, num_attention_heads=1, num_key_value_heads=1, num_hidden_layers=1,
        rope_theta=10_000_000, tie_word_embeddings=False, eight_bit_mlp_layers=(),
        extra={"max_position_embeddings": 131_088},
    )
    (directory / "config.json").write_text(json.dumps(spec.config()))
    tensors = {}

    def linear(name, matrix):
        groups = (len(matrix), matrix.shape[1] // spec.group_size)
        tensors[name + ".weight"] = ("U32", pack_affine((matrix + 8).astype(np.uint32), 4))
        tensors[name + ".scales"] = ("BF16", f32_to_bf16(np.ones(groups, dtype=np.float32)))
        tensors[name + ".biases"] = ("BF16", f32_to_bf16(np.full(groups, -8, dtype=np.float32)))

    def norm(name, scale):
        tensors[name + ".weight"] = ("BF16", f32_to_bf16(np.full(64, scale, dtype=np.float32)))

    # Channels 0 and 1 hold record and query addresses. Channel 2 carries
    # the signed payload. Channel 3 gives UNKNOWN a fixed nonzero score.
    embedding = np.zeros((32, 64))
    embedding[:, 3] = 1
    for token, address, payload in ((5, 1, 1), (6, 1, -1), (7, -1, 1), (8, -1, -1)):
        embedding[token, 0] = address
        embedding[token, 2] = payload
    embedding[9, 1], embedding[10, 1] = 1, -1
    linear("model.embed_tokens", embedding)

    layer = "model.layers.0."
    attn = layer + "self_attn."
    norm("model.norm", 1)
    norm(layer + "input_layernorm", 1)
    norm(layer + "post_attention_layernorm", 1)
    norm(attn + "q_norm", 2)
    norm(attn + "k_norm", 2)
    for projection, channel in (("q_proj", 1), ("k_proj", 0)):
        matrix = np.zeros((64, 64))
        # Use a slow RoPE coordinate so the address survives 128K positions.
        matrix[31, channel] = 1
        linear(attn + projection, matrix)
    values = np.zeros((64, 64))
    values[:, 2] = 1
    linear(attn + "v_proj", values)
    output = np.zeros((64, 64))
    output[4, 0] = 1
    linear(attn + "o_proj", output)
    for projection in ("gate_proj", "up_proj", "down_proj"):
        linear(layer + "mlp." + projection, np.zeros((64, 64)))

    head = np.zeros((32, 64))
    head[11, 4], head[12, 4], head[13, 3] = 1, -1, 1
    linear("lm_head", head)
    write_safetensors(directory / "model.safetensors", tensors)
    return directory


def lookup_cases(length: int):
    """Yield label, prompt, expected output ID, and the two record positions."""
    if not 536 <= length <= 131_072:
        raise ValueError("lookup fixture supports 536 through 131072 prompt tokens")
    left, right = length // 4, length // 2
    for name, first, second, query, answer in (
        ("a-red", 5, 8, 9, 11),
        ("a-blue", 6, 7, 9, 12),
        ("b-blue", 5, 8, 10, 12),
        ("a-absent", 4, 8, 9, 13),
    ):
        tokens = [4] * length
        tokens[left], tokens[right], tokens[-1] = first, second, query
        yield name, tokens, answer, (left, right)


def distractor_lookup_cases(length: int):
    """Vary one record while every sealed page holds other-address payloads."""
    if not 536 <= length <= 131_072:
        raise ValueError("lookup fixture supports 536 through 131072 prompt tokens")
    pos = np.arange(length)
    page, offset = np.divmod(pos - 4, 64)
    # Vary page density and payload. The lookup address is absent from this
    # background. The three paired A prompts differ at exactly one position.
    density = np.array([1, 4, 7])[page % 3]
    occupied = (offset % 8) < density
    red = ((offset + page) % 5) == 0
    target = 4 + ((length // 2 - 4) // 64) * 64 + 63
    for name, query, record, answer in (
        ("a-red", 9, 5, 11), ("a-blue", 9, 6, 12), ("a-absent", 9, 4, 13),
        ("b-blue", 10, 8, 12), ("b-absent", 10, 4, 13),
    ):
        other_red, other_blue = (7, 8) if query == 9 else (5, 6)
        tokens = np.where(occupied, np.where(red, other_red, other_blue), 4)
        tokens[target], tokens[-1] = record, query
        yield name, tokens, answer, target
