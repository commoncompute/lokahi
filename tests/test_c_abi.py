"""Correctness evidence for the C ABI (include/lokahi/lokahi.h) through ctypes.

This is the surface Swift and the Common Compute adapter link against, so it
is exercised directly rather than only through the CLI.
"""
from __future__ import annotations

import ctypes
import os
import tempfile
import sys
from pathlib import Path

import numpy as np
import pytest

from lokahi.fixtures import TinyGemma3Spec, TinyQwen35Spec, write_tiny_gemma3, write_tiny_qwen35
from lokahi.oracles import Gemma3Reference
from lokahi.oracles.sampling import SamplingParams, sample


class LoadOptions(ctypes.Structure):
    _fields_ = [
        ("backend", ctypes.c_char_p),
        ("max_context", ctypes.c_int32),
        ("prefill_chunk", ctypes.c_int32),
        ("cpu_threads", ctypes.c_int32),
    ]


class Policy(ctypes.Structure):
    _fields_ = [("mode", ctypes.c_char_p), ("backing_directory", ctypes.c_char_p),
                ("page_budget_bytes", ctypes.c_uint64), ("backing_budget_bytes", ctypes.c_uint64)]


class Timing(ctypes.Structure):
    _fields_ = [("prefill_seconds", ctypes.c_double), ("decode_seconds", ctypes.c_double), ("generated_tokens", ctypes.c_int32)]


class Sampling(ctypes.Structure):
    _fields_ = [
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("top_k", ctypes.c_int32),
        ("min_p", ctypes.c_float),
        ("seed", ctypes.c_uint64),
    ]


@pytest.fixture(scope="module")
def lib(native_cli):
    name = "liblokahi.dylib" if sys.platform == "darwin" else "liblokahi.so"
    library = ctypes.CDLL(str(Path(native_cli).parent / name))
    library.lokahi_last_error.restype = ctypes.c_char_p
    library.lokahi_model_backend.restype = ctypes.c_char_p
    return library


def _check(lib, code):
    assert code == 0, lib.lokahi_last_error().decode()


class GovernorPolicy(ctypes.Structure):
    _fields_ = [
        ("ram_budget_bytes", ctypes.c_uint64),
        ("ssd_budget_bytes", ctypes.c_uint64),
        ("objective", ctypes.c_int32),
        ("w_ram", ctypes.c_float),
        ("w_ssd", ctypes.c_float),
        ("w_speed", ctypes.c_float),
    ]


class GovernorTelemetry(ctypes.Structure):
    _fields_ = [
        ("proc_available_memory_bytes", ctypes.c_uint64),
        ("process_rss_bytes", ctypes.c_uint64),
        ("live_ram_bytes", ctypes.c_uint64),
        ("live_ssd_bytes", ctypes.c_uint64),
        ("memory_pressure", ctypes.c_int32),
        ("thermal_state", ctypes.c_int32),
        ("nvme_read_gb_s", ctypes.c_double),
        ("has_live_os_telemetry", ctypes.c_int32),
    ]


class GovernorDecision(ctypes.Structure):
    _fields_ = [
        ("kv_tier", ctypes.c_int32),
        ("fp16_tail_tokens", ctypes.c_uint32),
        ("max_video_frames", ctypes.c_uint32),
        ("max_video_pixels", ctypes.c_uint32),
        ("spill_cold_kv", ctypes.c_int32),
        ("drop_cold_kv", ctypes.c_int32),
        ("allow_ane_cache", ctypes.c_int32),
        ("draft_mode", ctypes.c_int32),
        ("admit_new_request", ctypes.c_int32),
        ("effective_ram_budget_bytes", ctypes.c_uint64),
    ]


def test_governor_policy_and_telemetry_through_abi(lib):
    gib = 1024 ** 3
    telemetry = GovernorTelemetry()
    _check(lib, lib.lokahi_telemetry_sample_v1(ctypes.byref(telemetry)))
    assert telemetry.process_rss_bytes > 0
    if sys.platform == "darwin":
        assert telemetry.has_live_os_telemetry == 1
        assert telemetry.proc_available_memory_bytes > 0

    decision = GovernorDecision()
    # Live evaluation (telemetry=NULL) succeeds under an explicit 11 GiB budget.
    balanced = GovernorPolicy(11 * gib, 4 * gib, 1, 0.0, 0.0, 0.0)
    _check(lib, lib.lokahi_governor_evaluate_v1(ctypes.byref(balanced), None, ctypes.byref(decision)))
    assert decision.effective_ram_budget_bytes <= 11 * gib

    # Synthetic critical memory pressure + zero SSD budget -> tq2_5, drop cold KV, no ANE cache.
    no_ssd = GovernorPolicy(11 * gib, 0, 1, 0.0, 0.0, 0.0)
    crit = GovernorTelemetry(128 * 1024 * 1024, 10 * gib, 10 * gib, 0, 2, 0, 0.0, 1)
    _check(lib, lib.lokahi_governor_evaluate_v1(ctypes.byref(no_ssd), ctypes.byref(crit), ctypes.byref(decision)))
    assert decision.kv_tier == 2  # tq2_5
    assert decision.fp16_tail_tokens == 16
    assert decision.spill_cold_kv == 0 and decision.drop_cold_kv == 1
    assert decision.allow_ane_cache == 0 and decision.draft_mode == 0 and decision.admit_new_request == 0

    # Invalid custom weights fail closed.
    bad = GovernorPolicy(11 * gib, 4 * gib, 4, 0.0, 0.0, 0.0)
    assert lib.lokahi_governor_evaluate_v1(ctypes.byref(bad), ctypes.byref(crit), ctypes.byref(decision)) != 0


def test_service_live_policy_resize_and_erase_namespace_through_abi(lib, tmp_path):
    import json
    from lokahi.fixtures.chat_model import write_tiny_chat_model

    directory = write_tiny_chat_model(tmp_path / "model")
    spill_dir = tmp_path / "spill"
    spill_dir.mkdir()
    config = json.dumps({
        "models": [{
            "id": "tiny-gemma",
            "revision": "rev1",
            "artifact_digest": "sha256:" + "a" * 64,
            "directory": str(directory),
        }],
        "backend": "cpu",
        "max_context": 64,
        "max_sequences": 0,  # auto-size from RAM budget
        "ram_budget_bytes": 4 * 1024 ** 3,
        "ssd_budget_bytes": 1 * 1024 ** 3,
        "kv_spill_dir": str(spill_dir),
    }).encode()
    svc = ctypes.c_void_p()
    _check(lib, lib.lokahi_service_create(config, len(config), ctypes.byref(svc)))
    try:
        unload_required = ctypes.c_int32(-1)
        # Slider dragged below loaded model weights -> unload_required = 1 without crashing.
        tiny_budget = GovernorPolicy(1, 0, 1, 0.0, 0.0, 0.0)
        _check(lib, lib.lokahi_service_set_policy_v1(svc, ctypes.byref(tiny_budget), ctypes.byref(unload_required)))
        assert unload_required.value == 1

        # Slider dragged back up -> unload_required = 0.
        generous = GovernorPolicy(4 * 1024 ** 3, 1 * 1024 ** 3, 1, 0.0, 0.0, 0.0)
        _check(lib, lib.lokahi_service_set_policy_v1(svc, ctypes.byref(generous), ctypes.byref(unload_required)))
        assert unload_required.value == 0

        # Explicit namespace erasure succeeds cleanly.
        erased = ctypes.c_uint64(99)
        _check(lib, lib.lokahi_service_erase_namespace_v1(svc, b"c_test_tenant", ctypes.byref(erased)))
        assert erased.value == 0
    finally:
        lib.lokahi_service_free(svc)


def test_abi_version_and_errors(lib):
    assert lib.lokahi_abi_version() == 2
    handle = ctypes.c_void_p()
    assert lib.lokahi_model_load(b"/nonexistent", None, ctypes.byref(handle)) != 0
    assert b"config.json" in lib.lokahi_last_error()


def test_model_prefill_decode_and_generate(lib, tmp_path):
    directory = write_tiny_gemma3(tmp_path / "model", TinyGemma3Spec())
    oracle = Gemma3Reference.load(directory)
    options = LoadOptions(b"cpu", 64, 512, 2)
    handle = ctypes.c_void_p()
    _check(lib, lib.lokahi_model_load(str(directory).encode(), ctypes.byref(options), ctypes.byref(handle)))
    try:
        assert lib.lokahi_model_backend(handle) == b"cpu"
        vocab = lib.lokahi_model_vocab_size(handle)
        prompt = [2, 5, 9, 33, 100]
        tokens = (ctypes.c_int32 * len(prompt))(*prompt)
        logits = (ctypes.c_float * vocab)()
        _check(lib, lib.lokahi_prefill(handle, tokens, len(prompt), logits))
        np.testing.assert_allclose(np.ctypeslib.as_array(logits), oracle.logits(prompt)[-1], rtol=0, atol=2e-3)
        assert lib.lokahi_model_position(handle) == len(prompt)

        lib.lokahi_model_reset(handle)
        out = (ctypes.c_int32 * 10)()
        count = ctypes.c_int32()
        timing = Timing()
        _check(lib, lib.lokahi_generate_greedy(handle, tokens, len(prompt), 10, 0, out, ctypes.byref(count), ctypes.byref(timing)))
        assert list(out[: count.value]) == oracle.greedy(prompt, 10)
        assert timing.generated_tokens == 10

        # Seeded generation: each token is the reference sampler's draw at its step.
        params = Sampling(temperature=4.0, top_p=1.0, top_k=40, min_p=0.0, seed=2024)
        lib.lokahi_model_reset(handle)
        _check(lib, lib.lokahi_generate(handle, tokens, len(prompt), 10, ctypes.byref(params), 0, out,
                                        ctypes.byref(count), None))
        sampled = list(out[: count.value])
        lib.lokahi_model_reset(handle)
        _check(lib, lib.lokahi_generate(handle, tokens, len(prompt), 10, ctypes.byref(params), 0, out,
                                        ctypes.byref(count), None))
        assert list(out[: count.value]) == sampled
        reference = SamplingParams(temperature=4.0, top_k=40, seed=2024)
        context = list(prompt)
        for step, token in enumerate(sampled):
            draw = sample(oracle.logits(context)[-1], reference, step)
            if draw.score_margin < 2e-2:
                break
            assert token == draw.token, step
            context.append(token)
        lib.lokahi_model_reset(handle)
        _check(lib, lib.lokahi_generate(handle, tokens, len(prompt), 10, None, 0, out, ctypes.byref(count), None))
        assert list(out[: count.value]) == oracle.greedy(prompt, 10)
    finally:
        lib.lokahi_model_free(handle)


def test_reference_sampler_and_parameter_errors(lib):
    logits = np.array([0.5, 3.0, 2.9, -1.0, 3.0, 0.0, 1.0], dtype=np.float32)
    buffer = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    token = ctypes.c_int32()
    params = Sampling(temperature=0.9, top_p=0.95, top_k=0, min_p=0.0, seed=77)
    reference = SamplingParams(temperature=0.9, top_p=0.95, seed=77)
    for step in range(32):
        _check(lib, lib.lokahi_sample(buffer, len(logits), ctypes.byref(params), step, ctypes.byref(token)))
        assert token.value == sample(logits, reference, step).token
    _check(lib, lib.lokahi_sample(buffer, len(logits), None, 0, ctypes.byref(token)))
    assert token.value == 1
    bad = Sampling(temperature=1.0, top_p=0.0, top_k=0, min_p=0.0, seed=0)
    assert lib.lokahi_sample(buffer, len(logits), ctypes.byref(bad), 0, ctypes.byref(token)) != 0
    assert b"top_p" in lib.lokahi_last_error()


def test_tokenizer_round_trip_and_capacity_contract(lib, tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    import test_tokenizer as fixtures

    reference = fixtures.gemma_style()
    reference.save(str(tmp_path / "tokenizer.json"))
    handle = ctypes.c_void_p()
    _check(lib, lib.lokahi_tokenizer_load(str(tmp_path).encode(), ctypes.byref(handle)))
    try:
        text = "Aloha kākou 🌊 <start_of_turn>".encode()
        expected = reference.encode(text.decode()).ids
        count = ctypes.c_int32()
        small = (ctypes.c_int32 * 1)()
        assert lib.lokahi_tokenize(handle, text, len(text), 1, small, 1, ctypes.byref(count)) != 0
        assert count.value == len(expected)
        ids = (ctypes.c_int32 * count.value)()
        _check(lib, lib.lokahi_tokenize(handle, text, len(text), 1, ids, count.value, ctypes.byref(count)))
        assert list(ids) == expected

        length = ctypes.c_size_t()
        assert lib.lokahi_detokenize(handle, ids, len(ids), 0, None, 0, ctypes.byref(length)) != 0
        buffer = ctypes.create_string_buffer(length.value + 1)
        _check(lib, lib.lokahi_detokenize(handle, ids, len(ids), 0, buffer, len(buffer), ctypes.byref(length)))
        assert buffer.value.decode() == reference.decode(expected, skip_special_tokens=False)
    finally:
        lib.lokahi_tokenizer_free(handle)


@pytest.mark.parametrize("hybrid", [False, True])
def test_change_page_limit_between_native_steps(lib, tmp_path, hybrid):
    directory = (write_tiny_qwen35(tmp_path / "model", TinyQwen35Spec()) if hybrid
                 else write_tiny_gemma3(tmp_path / "model", TinyGemma3Spec()))
    policy = Policy(b"paged-f16", None, 0, 0)
    options = LoadOptions(b"cpu", 128, 32, 1)
    handle = ctypes.c_void_p()
    _check(lib, lib.lokahi_model_load_paged_v1(bytes(directory), ctypes.byref(options), ctypes.byref(policy),
                                              ctypes.byref(handle)))
    try:
        tokens = (ctypes.c_int32 * 3)(4, 21, 37)
        _check(lib, lib.lokahi_model_set_kv_budget_v1(handle, 2, ctypes.c_uint64(0)))
        assert lib.lokahi_prefill(handle, tokens, 3, None) != 0 and b"private KV row" in lib.lokahi_last_error()
        assert lib.lokahi_model_position(handle) == 0
        _check(lib, lib.lokahi_model_set_kv_budget_v1(handle, 2, ctypes.c_uint64(2**32)))
        _check(lib, lib.lokahi_prefill(handle, tokens, 3, None))
        assert lib.lokahi_model_set_kv_budget_v1(handle, 2, ctypes.c_uint64(0)) != 0
        assert lib.lokahi_decode(handle, 39, None) != 0 and b"page byte budget" in lib.lokahi_last_error()
        assert lib.lokahi_model_position(handle) == 3
        _check(lib, lib.lokahi_model_set_kv_budget_v1(handle, 0, ctypes.c_uint64(2**32 + 16384)))
        vocab = lib.lokahi_model_vocab_size(handle)
        out = (ctypes.c_float * vocab)()
        _check(lib, lib.lokahi_decode(handle, 16, out))
        recovered = np.array(out)
        assert lib.lokahi_model_set_kv_budget_v1(handle, 0, ctypes.c_uint64(0)) != 0
        assert lib.lokahi_model_set_kv_budget_v1(handle, 1, ctypes.c_uint64(0)) != 0
        lib.lokahi_model_reset(handle)
        _check(lib, lib.lokahi_model_set_kv_budget_v1(handle, 0, ctypes.c_uint64(16384)))
        _check(lib, lib.lokahi_prefill(handle, tokens, 3, None))
        _check(lib, lib.lokahi_decode(handle, 16, out))
        np.testing.assert_array_equal(out, recovered)
    finally:
        lib.lokahi_model_free(handle)


@pytest.mark.skipif(sys.platform != "darwin" or not os.environ.get("LOKAHI_KV_SPILL_TEST_DIR"),
                    reason="requires a private local SSD directory")
def test_packed_spill_budget_and_restore_through_abi(lib, tmp_path):
    directory = write_tiny_gemma3(tmp_path / "gemma", TinyGemma3Spec(seed=12))
    options = LoadOptions(b"cpu", 256, 64, 2)
    unlimited = (1 << 64) - 1
    policy = Policy(b"tq2_5", None, unlimited, unlimited)
    handle = ctypes.c_void_p()
    _check(lib, lib.lokahi_model_load_paged_v1(os.fsencode(directory), ctypes.byref(options),
                                              ctypes.byref(policy), ctypes.byref(handle)))
    ids = (ctypes.c_int32 * 231)(*range(231))
    vocab = lib.lokahi_model_vocab_size(handle)
    logits = (ctypes.c_float * vocab)()
    pages = ctypes.c_uint64()
    submitted = ctypes.c_int32()
    stored, limit = ctypes.c_uint64(), ctypes.c_uint64()
    try:
        _check(lib, lib.lokahi_prefill(handle, ids, len(ids), logits))
        _check(lib, lib.lokahi_decode(handle, 23, logits))
        resident = bytes(logits)
        lib.lokahi_model_reset(handle)
        _check(lib, lib.lokahi_prefill(handle, ids, len(ids), logits))
        with tempfile.TemporaryDirectory(dir=os.environ["LOKAHI_KV_SPILL_TEST_DIR"]) as scratch:
            path = os.fsencode(scratch)

            def budget(n):
                return lib.lokahi_kv_set_spill_budget_v1(path, ctypes.c_uint64(n))

            def usage():
                _check(lib, lib.lokahi_kv_get_spill_budget_v1(path, ctypes.byref(stored), ctypes.byref(limit)))
                return stored.value, limit.value

            _check(lib, budget(0))
            assert lib.lokahi_model_spill_prefix_v1(handle, path, ctypes.byref(pages)) != 0
            assert b"budget exceeded" in lib.lokahi_last_error()
            assert usage() == (0, 0) and lib.lokahi_model_position(handle) == len(ids)
            _check(lib, budget(unlimited))
            _check(lib, lib.lokahi_model_spill_prefix_v1(handle, path, ctypes.byref(pages)))
            nbytes, cap = usage()
            assert pages.value > 0 and nbytes > 1 and cap == unlimited
            assert budget(nbytes - 1) != 0 and usage() == (nbytes, unlimited)
            _check(lib, budget(nbytes))
            _check(lib, lib.lokahi_model_try_prefetch_prefix_v1(handle, ctypes.byref(submitted)))
            assert submitted.value == 1
            _check(lib, lib.lokahi_model_try_prefetch_prefix_v1(handle, ctypes.byref(submitted)))
            assert submitted.value == 0
            _check(lib, lib.lokahi_model_restore_prefix_v1(handle))
            _check(lib, lib.lokahi_model_spill_prefix_v1(handle, path, ctypes.byref(pages)))
            assert usage() == (nbytes, nbytes)
            _check(lib, lib.lokahi_model_restore_prefix_v1(handle))
            _check(lib, lib.lokahi_decode(handle, 23, logits))
            assert bytes(logits) == resident
    finally:
        lib.lokahi_model_free(handle)
