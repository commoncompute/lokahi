"""Sealed packed KV resumes across independent native worker processes."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest

from lokahi.fixtures import (TinyDenseSpec, TinyGemma3Spec, TinyQwen35Spec,
                            write_tiny_dense, write_tiny_gemma3, write_tiny_qwen35)

pytestmark = pytest.mark.skipif(sys.platform != "darwin" or not os.environ.get("LOKAHI_KV_SPILL_TEST_DIR"),
                                reason="needs a private local macOS SSD directory")
METAL = pytest.mark.skipif("metal" not in os.environ.get("LOKAHI_TEST_BACKENDS", "").split(","),
                          reason="Metal backend required")


@pytest.fixture(scope="module")
def checkpoint_model(tmp_path_factory):
    return write_tiny_dense(tmp_path_factory.mktemp("resume-dense"), TinyDenseSpec(
        model_type="qwen3", num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=64, seed=9))


def worker(args, error=None):
    result = subprocess.run(list(map(str, args)), capture_output=True, text=True)
    if error:
        assert result.returncode and error in result.stderr, result.stderr
        return
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize("backend", ["cpu", pytest.param("metal", marks=METAL)])
@pytest.mark.parametrize("mode", ["tq2_5", "tq3_5"])
def test_resume_and_branch_at_sealed_pages(native_cli, tmp_path, checkpoint_model, backend, mode):
    rng = np.random.default_rng(71)
    ids = rng.integers(4, 124, size=453)
    tokens = tmp_path / "tokens"
    tuning = tmp_path / "tuning.json"
    tuning.write_text('{"prefill_passes_per_buffer":1}')
    tokens.write_text(" ".join(map(str, ids)))
    with tempfile.TemporaryDirectory(dir=os.environ["LOKAHI_KV_SPILL_TEST_DIR"]) as directory:
        args = [native_cli.with_name("lokahi_kv_checkpoint_bench"), checkpoint_model, directory, tokens, backend, mode]
        first = worker([*args, "save", 196, "-", "-"])
        parent = first["checkpoint"]
        next_page = worker([*args, "save", 324, parent, "-"])["checkpoint"]
        # Two different suffixes reuse the same saved pages. Neither run can
        # share process state with the worker that persisted the checkpoint.
        for branch in (0, 1):
            ids[341] += branch
            tokens.write_text(" ".join(map(str, ids)))
            raw = tmp_path / "resumed.f32"
            resumed = worker([*args, "finish", len(ids), next_page, raw])
            cli = ["--model", checkpoint_model, "--backend", backend, "--tokens-file", tokens, "--threads", "1",
                   "--max-context", len(ids) + 16, "--prefill-chunk", "512", "--kv-cache", mode, "--kv-fp16-tail", "128",
                   "--kv-page-layout", "channel-keys-corrected-values", "--tuning", tuning]
            full = worker([native_cli, "generate", *cli, "--max-new", "16"])
            control = tmp_path / "reference.f32"
            worker([native_cli, "logits", *cli, "--out", control])
            assert raw.read_bytes() == control.read_bytes()
            assert resumed["tokens"] == full["tokens"]
            assert resumed["start"] == 324 and resumed["end"] == len(ids)
            assert resumed["first_logits_sha256"] == hashlib.sha256(control.read_bytes()).hexdigest()
            assert resumed["last_prefill_packed_token_range"] == full["last_prefill_packed_token_range"]
        ids[0] += 1
        tokens.write_text(" ".join(map(str, ids)))
        worker([*args, "finish", len(ids), parent, "-"], "prompt prefix mismatch")
        ids[0] -= 1
        tokens.write_text(" ".join(map(str, ids)))
        wrong_mode = "tq3_5" if mode == "tq2_5" else "tq2_5"
        worker([*args[:-1], wrong_mode, "finish", len(ids), parent, "-"], "execution identity mismatch")
        worker([*args, "save", 323, parent, "-"], "save at 196")
        descriptor = json.loads((Path(directory) / next_page).read_bytes())
        target = Path(directory) / descriptor["pages"][1]
        content = target.read_bytes()
        target.write_bytes(bytes([content[0] ^ 1]) + content[1:])
        worker([*args, "finish", len(ids), next_page, "-"], "digest mismatch")
        target.write_bytes(content)
        retry = worker([*args, "finish", len(ids), next_page, "-"])
        assert retry["tokens"] == full["tokens"]


@pytest.mark.parametrize("cause", ["time_budget_reached", "resource_guard"])
def test_bounded_runner_resumes_after_declined_slice(native_cli, tmp_path, checkpoint_model, monkeypatch, cause):
    from argparse import Namespace
    from benchmarks import benchmark_checkpointed_retrieval as runner

    ids = [(i * 13 + 5) % 123 for i in range(389)]
    prompt = tmp_path / "ids"
    prompt.write_text(" ".join(map(str, ids)))
    with tempfile.TemporaryDirectory(dir=os.environ["LOKAHI_KV_SPILL_TEST_DIR"]) as directory:
        path = Path(directory) / "run"
        args = Namespace(worker=native_cli.with_name("lokahi_kv_checkpoint_bench"), model=checkpoint_model,
                         tokens_file=prompt, output_dir=path, backend="cpu", mode="tq2_5",
                         time_budget=90, pages_per_checkpoint=3, until=None, expected_answer=None, store_budget_bytes=None,
                         branch_from=None)
        executed = []
        original = runner.checked_generation

        def interrupt(argv, env, remaining, guard):
            executed.append((argv[-4], int(argv[-3])))
            if len(executed) == 2:
                if cause == "resource_guard":
                    def pressure():
                        raise ValueError("generated memory pressure")
                    with monkeypatch.context() as inner:
                        inner.setattr(runner, "admission", pressure)
                        guard()
                raise subprocess.TimeoutExpired(argv, remaining)
            return original(argv, env, remaining, guard)

        with monkeypatch.context() as ctx:
            ctx.setattr(runner, "checked_generation", interrupt)
            saved = runner.run(args)
        assert saved["status"] == cause and saved["committed_tokens"] == 196
        stop, = path.glob("stop-*.json")
        assert json.loads(stop.read_text()) == saved and saved["attempted_end"] == 388
        assert executed == [("save", 196), ("save", 388)] and not (path / "result.json").exists()
        final = runner.run(args)
        assert final["status"] == "complete" and final["start"] == 388
        direct = worker([args.worker, checkpoint_model, path / "objects", prompt, "cpu", "tq2_5", "finish", len(ids), "-", "-"])
        assert final["tokens"] == direct["tokens"] and final["first_logits_sha256"] == direct["first_logits_sha256"]
        before = (path / "progress.json").read_bytes()
        args.until = 324
        earlier = runner.run(args)
        assert earlier["committed_tokens"] == 324 and (path / "segment-000324.json").exists()
        assert (path / "progress.json").read_bytes() == before
        args.until = None
        assert runner.run(args) == final
        prompt.write_text(prompt.read_text().replace("5 ", "6 ", 1))
        with pytest.raises(ValueError, match="saved run identity differs"):
            runner.run(args)


def test_worker_uses_frozen_prompt_when_caller_rewrites_input(native_cli, tmp_path, checkpoint_model, monkeypatch):
    from argparse import Namespace
    from benchmarks import benchmark_checkpointed_retrieval as runner

    original = " ".join(str(i % 127) for i in range(260))
    prompt = tmp_path / "ids"
    prompt.write_text(original)
    with tempfile.TemporaryDirectory(dir=os.environ["LOKAHI_KV_SPILL_TEST_DIR"]) as directory:
        path = Path(directory) / "run"
        args = Namespace(worker=native_cli.with_name("lokahi_kv_checkpoint_bench"), model=checkpoint_model,
                         tokens_file=prompt, output_dir=path, backend="cpu", mode="tq2_5", cpu_threads=2,
                         time_budget=90, pages_per_checkpoint=16, until=None, expected_answer=None,
                         store_budget_bytes=None, branch_from=None)
        native = runner.checked_generation

        def rewrite_caller_input(argv, env, remaining, guard):
            prompt.write_text(original + " 7")
            return native(argv, env, remaining, guard)

        monkeypatch.setattr(runner, "checked_generation", rewrite_caller_input)
        result = runner.run(args)
        assert result["end"] == 260 and (path / "input.ids").read_text() == original
        assert result["prompt_sha256"] == hashlib.sha256(original.encode()).hexdigest()
        assert len(result["prompt_ids_sha256"]) == 64
        control = worker([args.worker, checkpoint_model, path / "objects", path / "input.ids",
                          "cpu", "tq2_5", "finish", 260, "-", "-", 2])
        assert result["first_logits_sha256"] == control["first_logits_sha256"]


def test_bounded_runner_branches_only_from_a_verified_common_prefix(native_cli, tmp_path, checkpoint_model):
    from argparse import Namespace
    from benchmarks import benchmark_checkpointed_retrieval as runner

    prompt = tmp_path / "ids"
    ids = [(i * 7 + 5) % 127 for i in range(389)]
    prompt.write_text(" ".join(map(str, ids)))
    with tempfile.TemporaryDirectory(dir=os.environ["LOKAHI_KV_SPILL_TEST_DIR"]) as directory:
        root = Path(directory)
        source = root / "source"
        args = Namespace(worker=native_cli.with_name("lokahi_kv_checkpoint_bench"), model=checkpoint_model,
                         tokens_file=prompt, output_dir=source, backend="cpu", mode="tq2_5",
                         time_budget=90, pages_per_checkpoint=3, until=196, expected_answer=None,
                         store_budget_bytes=2**20, branch_from=None)
        saved = runner.run(args)
        assert saved["committed_tokens"] == 196
        ids[200] += 1
        prompt.write_text(" ".join(map(str, ids)))
        args.branch_from, args.output_dir = source / "segment-000196.json", root / "branch"
        args.until = 324
        assert runner.run(args)["committed_tokens"] == 324
        args.until = None
        resumed = runner.run(args)
        assert resumed["start"] == 324 and not (args.output_dir / "objects").exists()
        direct = worker([args.worker, checkpoint_model, source / "objects", prompt, "cpu", "tq2_5",
                         "finish", len(ids), "-", "-"])
        assert resumed["tokens"] == direct["tokens"] and resumed["first_logits_sha256"] == direct["first_logits_sha256"]
        ids[195] += 1
        prompt.write_text(" ".join(map(str, ids)))
        args.output_dir = root / "rejected"
        with pytest.raises(ValueError, match="does not match the requested prompt prefix"):
            runner.run(args)
        assert not args.output_dir.exists()


@pytest.mark.parametrize("family", ["llama", "gemma3_text"])
def test_dense_family_checkpoint_matches_uninterrupted_logits(native_cli, tmp_path, family):
    if family == "llama":
        model = write_tiny_dense(tmp_path / "model", TinyDenseSpec(model_type="llama", head_dim=64, seed=12))
    else:
        model = write_tiny_gemma3(tmp_path / "model", TinyGemma3Spec(seed=12))
    tokens = tmp_path / "ids"
    tokens.write_text(" ".join(str((i * 17 + 3) % 127) for i in range(277)))
    with tempfile.TemporaryDirectory(dir=os.environ["LOKAHI_KV_SPILL_TEST_DIR"]) as directory:
        args = [native_cli.with_name("lokahi_kv_checkpoint_bench"), model, directory, tokens, "cpu", "tq2_5"]
        handle = worker([*args, "save", 196, "-", "-"])["checkpoint"]
        resumed = worker([*args, "finish", 277, handle, "-"])
        direct = worker([*args, "finish", 277, "-", "-"])
        assert resumed["tokens"] == direct["tokens"]
        assert resumed["first_logits_sha256"] == direct["first_logits_sha256"]


def test_saved_identity_rejects_changed_assets_and_descriptor(native_cli, tmp_path, checkpoint_model):
    model = tmp_path / "model"
    shutil.copytree(checkpoint_model, model)
    tokens = tmp_path / "ids"
    tokens.write_text(" ".join(str(i % 127) for i in range(277)))
    with tempfile.TemporaryDirectory(dir=os.environ["LOKAHI_KV_SPILL_TEST_DIR"]) as directory:
        args = [native_cli.with_name("lokahi_kv_checkpoint_bench"), model, directory, tokens, "cpu", "tq2_5"]
        handle = worker([*args, "save", 196, "-", "-"])["checkpoint"]
        finish = [*args, "finish", 277, handle, "-"]
        descriptor = Path(directory) / handle
        original = descriptor.read_bytes()
        descriptor.write_bytes(original.replace(b'"version":', b'"changed":'))
        worker(finish, "digest mismatch")
        descriptor.write_bytes(original)
        config = model / "config.json"
        original = config.read_bytes()
        config.write_bytes(original + b"\n")
        worker(finish, "execution identity mismatch")
        config.write_bytes(original)
        stops = model / "generation_config.json"
        had_stops = stops.exists()
        old_stops = stops.read_bytes() if had_stops else None
        stops.write_text('{"eos_token_id":[3,4,5]}')
        worker(finish, "execution identity mismatch")
        if had_stops:
            stops.write_bytes(old_stops)
        else:
            stops.unlink()
        weights = next(model.glob("*.safetensors"))
        with weights.open("r+b") as stream:
            stream.seek(-1, os.SEEK_END)
            last = stream.read(1)
            stream.seek(-1, os.SEEK_END)
            stream.write(bytes([last[0] ^ 1]))
        worker(finish, "execution identity mismatch")
        with weights.open("r+b") as stream:
            stream.seek(-1, os.SEEK_END)
            stream.write(last)
        assert worker(finish)["start"] == 196


@pytest.mark.parametrize("family", ["qwen3_5", "qwen3_5_moe", "qwen3_next"])
@pytest.mark.parametrize("mode", ["tq2_5", "tq3_5"])
def test_cpu_hybrid_restores_delta_and_convolution_history(native_cli, tmp_path, family, mode):
    spec = TinyQwen35Spec(model_type=family, seed=35)
    model = write_tiny_qwen35(tmp_path / "model", spec)
    tokens = tmp_path / "ids"
    ids = [(i * 7 + 5) % 127 for i in range(343)]
    tokens.write_text(" ".join(map(str, ids)))
    with tempfile.TemporaryDirectory(dir=os.environ["LOKAHI_KV_SPILL_TEST_DIR"]) as directory:
        args = [native_cli.with_name("lokahi_kv_checkpoint_bench"), model, directory, tokens, "cpu", mode]
        handle = worker([*args, "save", 260, "-", "-"])["checkpoint"]
        banks = json.loads((Path(directory) / handle).read_bytes())["recurrent"]
        assert len(banks) >= 2
        target = Path(directory) / banks[-1]
        original = target.read_bytes()
        target.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        worker([*args, "finish", len(ids), handle, "-"], "digest mismatch")
        target.write_bytes(original)
        for change in (0, 1):
            ids[273] += change
            tokens.write_text(" ".join(map(str, ids)))
            resume = worker([*args, "finish", len(ids), handle, "-"])
            direct = worker([*args, "finish", len(ids), "-", "-"])
            assert resume["tokens"] == direct["tokens"]
            assert resume["first_logits_sha256"] == direct["first_logits_sha256"]
            assert resume["last_prefill_packed_token_range"] == direct["last_prefill_packed_token_range"]


def test_two_processes_cannot_overcommit_checkpoint_store(native_cli, tmp_path, checkpoint_model):
    from benchmarks.benchmark_checkpointed_retrieval import set_budget

    bench = native_cli.with_name("lokahi_kv_checkpoint_bench")
    prompts = [tmp_path / f"{n}.ids" for n in (0, 1)]
    for n, path in enumerate(prompts):
        path.write_text(" ".join(str((i + n * 23) % 123) for i in range(261)))

    def cmd(store, path):
        return [str(x) for x in [bench, checkpoint_model, store, path, "cpu", "tq2_5", "save", 196, "-", "-"]]

    root = os.environ["LOKAHI_KV_SPILL_TEST_DIR"]
    with tempfile.TemporaryDirectory(dir=root) as calibration, tempfile.TemporaryDirectory(dir=root) as scratch:
        worker(cmd(calibration, prompts[0]))
        budget = sum(p.stat().st_size for p in Path(calibration).iterdir())
        set_budget(bench, scratch, budget)
        procs = [subprocess.Popen(cmd(scratch, p), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for p in prompts]
        outputs = [proc.communicate(timeout=60) for proc in procs]
        assert sorted(proc.returncode for proc in procs) == [0, 1]
        winner = next(i for i, proc in enumerate(procs) if proc.returncode == 0)
        assert "packed spill byte budget exceeded" in outputs[1 - winner][1]
        files = list(Path(scratch).iterdir())
        assert sum(p.stat().st_size for p in files if not p.name.startswith(".")) == budget
        assert all(not p.name.startswith(".pending-") for p in files)
        digest = json.loads(outputs[winner][0])["checkpoint"]
        saved = worker([bench, checkpoint_model, scratch, prompts[winner], "cpu", "tq2_5", "finish", 261, digest, "-"])
        assert saved["start"] == 196 and saved["tokens"]
