"""Correctness evidence for the wire v1 service (native/engine/src/service.h).

The service runs ``write_tiny_chat_model`` (a tiny generated Gemma 3 with a
byte-level tokenizer and a ChatML chat template), driven through
`lokahi serve` and through the C ABI. Every document it writes must pass the kit's reference verifier
(``verify_kit.validate_document``) and the per-request stream rules:
accepted first at sequence 0, sequences increasing, one terminal receipt.
Outputs are checked against independent references. Prompts are rendered
with jinja2 the way ``transformers`` does and tokenized with Hugging Face
``tokenizers``; tokens come from the NumPy model oracle.

This covers acceptance gate B (stream, cancel, reject, restart), plus gate
C's token and accounting parity, on a fixture model. Correctness evidence
only.
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from copy import deepcopy
from pathlib import Path

import pytest

pytest.importorskip("tokenizers")
jinja2 = pytest.importorskip("jinja2")

from lokahi.fixtures.chat_model import CHATML_TEMPLATE, EOS_TOKEN, write_tiny_chat_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "integrations" / "commoncompute" / "lokahi-wire-v1"
sys.path.insert(0, str(KIT / "tools"))
import verify_kit  # noqa: E402

MODEL = {
    "id": "tiny-gemma3",
    "revision": "a" * 40,
    "artifact_digest": "sha256:" + "b" * 64,
    "adapter_id": "gemma3",
    "quantization": "mlx-4bit-group32",
}
RUNTIME = "1" * 64
MESSAGES = [{"role": "system", "content": "Answer concisely."}, {"role": "user", "content": "Aloha kākou! Count to five."}]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Model directory, its NumPy oracle and its reference tokenizer."""

    from tokenizers import Tokenizer

    from lokahi.oracles import Gemma3Reference

    directory = write_tiny_chat_model(tmp_path_factory.mktemp("service-model"))
    return directory, Gemma3Reference.load(directory), Tokenizer.from_file(str(directory / "tokenizer.json"))


def _prompt_ids(reference, messages, template=CHATML_TEMPLATE, **flags) -> list[int]:
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    text = env.from_string(template).render(messages=messages, add_generation_prompt=True, bos_token="",
                                            eos_token=EOS_TOKEN, **flags)
    return reference.encode(text, add_special_tokens=False).ids


def _start(request_id: str, max_output: int = 16, **overrides) -> dict:
    now = int(time.time() * 1000)
    doc = json.loads((KIT / "fixtures" / "valid" / "start-greedy.json").read_text(encoding="utf-8"))
    doc.update(request_id=request_id, task_id=f"task-{request_id}", runtime_revision=RUNTIME, model=dict(MODEL),
               messages=deepcopy(MESSAGES), created_at_unix_ms=now, deadline_unix_ms=now + 120_000)
    doc["objective"].update(context_tokens=4096, max_output_tokens=max_output)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(doc.get(key), dict):
            doc[key].update(value)
        else:
            doc[key] = value
    return doc


def _control(action: str, target: str | None = None) -> dict:
    doc = {"schema_version": 1, "message_type": "control", "control_id": f"control-{action}-{time.time_ns()}",
           "action": action, "issued_at_unix_ms": int(time.time() * 1000)}
    if target is not None:
        doc["target_request_id"] = target
    return doc


def _config(path: Path, directory: Path, **options) -> Path:
    config = {"models": [dict(MODEL, directory=str(directory))], "backend": "cpu", "runtime_revision": RUNTIME,
              "max_context": 4600, **options}
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


class Streams:
    """Validates every document and groups them by request."""

    def __init__(self):
        self.by_request: dict[str, list[dict]] = {}

    def add(self, raw: bytes) -> dict:
        doc = json.loads(raw, object_pairs_hook=verify_kit._unique_object)
        kind = verify_kit.validate_document(doc, raw)
        assert kind in ("event", "receipt"), kind
        stream = self.by_request.setdefault(doc["request_id"], [])
        assert not stream or stream[-1]["message_type"] == "event", "document after the receipt"
        sequence = doc["sequence"] if kind == "event" else doc["terminal_sequence"]
        if stream:
            last = stream[-1]["sequence"]
            assert sequence > last, (last, sequence)
        elif kind == "event":
            assert sequence == 0 and doc["kind"] == "accepted", doc
        stream.append(doc)
        return doc

    def receipt(self, request_id: str) -> dict:
        stream = self.by_request[request_id]
        assert stream[-1]["message_type"] == "receipt"
        return stream[-1]

    def text(self, request_id: str) -> str:
        return "".join(d.get("text_delta", "") for d in self.by_request[request_id] if d["message_type"] == "event")


class Server:
    """`lokahi serve` with documents written and read line by line."""

    def __init__(self, cli: Path, config: Path, *, memory_report=None):
        command = [str(cli), "serve", "--config", str(config)]
        if memory_report is not None:
            command += ["--memory-report", str(memory_report)]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.streams = Streams()
        self.errors: list[str] = []
        self._err = threading.Thread(target=self._read_errors, daemon=True)
        self._err.start()

    def _read_errors(self):
        for line in self.process.stderr:
            self.errors.append(json.loads(line)["error"])

    def send(self, doc: dict | bytes):
        raw = doc if isinstance(doc, bytes) else json.dumps(doc, ensure_ascii=False).encode()
        self.process.stdin.write(raw + b"\n")
        self.process.stdin.flush()

    def read_until(self, predicate) -> dict:
        for line in self.process.stdout:
            doc = self.streams.add(line.rstrip(b"\n"))
            if predicate(doc):
                return doc
        raise AssertionError(f"stream ended; errors: {self.errors}")

    def receipt(self, request_id: str) -> dict:
        return self.read_until(lambda d: d["message_type"] == "receipt" and d["request_id"] == request_id)

    def close(self) -> int:
        self.process.stdin.close()
        for line in self.process.stdout:
            self.streams.add(line.rstrip(b"\n"))
        code = self.process.wait(timeout=120)
        self._err.join(timeout=10)
        return code


def _serve(cli, config, docs, *, memory_report=None) -> Server:
    server = Server(cli, config, memory_report=memory_report)
    for doc in docs:
        server.send(doc)
    assert server.close() == 0
    return server


def _expected_greedy(tiny, steps):
    _, oracle, reference = tiny
    prompt = _prompt_ids(reference, MESSAGES)
    tokens = oracle.greedy(prompt, steps)
    eos = reference.token_to_id(EOS_TOKEN)
    if eos in tokens:
        tokens = tokens[: tokens.index(eos) + 1]
    return prompt, tokens, reference.decode(tokens, skip_special_tokens=True)


def test_greedy_request_streams_the_oracle_output(native_cli, tiny, tmp_path):
    directory = tiny[0]
    prompt, tokens, text = _expected_greedy(tiny, 16)
    server = _serve(native_cli, _config(tmp_path / "c.json", directory, text_flush_ms=0), [_start("req-greedy")])
    receipt = server.streams.receipt("req-greedy")
    assert receipt["status"] == "completed", receipt
    assert receipt["output_text"] == text == server.streams.text("req-greedy")
    assert receipt["usage"] == {"prompt_tokens": len(prompt), "completion_tokens": len(tokens),
                                "total_tokens": len(prompt) + len(tokens)}
    assert receipt["finish_reason"] == ("stop" if len(tokens) < 16 else "length")
    deltas = [d for d in server.streams.by_request["req-greedy"] if d.get("kind") == "text_delta"]
    assert sum(d["generated_tokens_delta"] for d in deltas) <= len(tokens)
    assert receipt["execution"]["backend"] == "cpu" and receipt["metrics"]["maximum_batch_size"] == 1
    assert receipt["metrics"]["ttft_ms"] is not None and not server.errors


@pytest.mark.parametrize("thinking", [None, False, True])
def test_thinking_setting_applies_to_the_model_template(native_cli, tiny, tmp_path, thinking):
    from shutil import copytree

    directory, oracle, reference = tiny
    fixture = tmp_path / "model"
    copytree(directory, fixture)
    template = CHATML_TEMPLATE + (
        "{% if enable_thinking is defined and enable_thinking is false %}Direct answer only.\n{% endif %}"
    )
    tokenizer_config = fixture / "tokenizer_config.json"
    config = json.loads(tokenizer_config.read_text())
    config["chat_template"] = template
    tokenizer_config.write_text(json.dumps(config))
    flags = {} if thinking is None else {"enable_thinking": thinking}

    prompt = _prompt_ids(reference, MESSAGES, template, **flags)
    tokens = oracle.greedy(prompt, 16)
    eos = reference.token_to_id(EOS_TOKEN)
    if eos in tokens:
        tokens = tokens[: tokens.index(eos) + 1]
    server = _serve(native_cli, _config(tmp_path / "c.json", fixture, models=[
        dict(MODEL, directory=str(fixture), **flags),
    ]), [_start("req-template-thinking")])
    receipt = server.streams.receipt("req-template-thinking")
    assert receipt["status"] == "completed", receipt
    assert receipt["usage"]["prompt_tokens"] == len(prompt)
    assert receipt["output_text"] == reference.decode(tokens, skip_special_tokens=True)


@pytest.mark.parametrize("backend,max_sequences", [("cpu", 1), ("metal", 2)])
def test_mlx_eos_stops_and_is_excluded_from_usage(native_cli, tiny, tmp_path, backend, max_sequences):
    from shutil import copytree

    if backend == "metal":
        _metal_or_skip()
    directory, _, reference = tiny
    prompt, tokens, _ = _expected_greedy(tiny, 16)
    model_eos = reference.token_to_id(EOS_TOKEN)
    end = next(i for i, token in enumerate(tokens) if i > 0 and token != model_eos
               and token not in tokens[:i] and reference.id_to_token(token) is not None)
    fixture = tmp_path / "model"
    copytree(directory, fixture)
    tokenizer_config = fixture / "tokenizer_config.json"
    config = json.loads(tokenizer_config.read_text())
    config["eos_token"] = reference.id_to_token(tokens[end])
    tokenizer_config.write_text(json.dumps(config))

    settings = _config(tmp_path / "c.json", fixture, backend=backend, max_sequences=max_sequences,
                       models=[dict(MODEL, directory=str(fixture), match_mlx_eos=True)])
    server = _serve(native_cli, settings, [_start("req-mlx-eos")])
    receipt = server.streams.receipt("req-mlx-eos")
    assert receipt["status"] == "completed" and receipt["finish_reason"] == "stop", receipt
    assert receipt["output_text"] == reference.decode(tokens[:end], skip_special_tokens=True)
    assert receipt["usage"] == {"prompt_tokens": len(prompt), "completion_tokens": end,
                                "total_tokens": len(prompt) + end}


def test_service_config_sets_the_kv_cache(native_cli, tiny, tmp_path):
    # "kv_cache" reaches the model loader. Both FP16 layouts give the same
    # greedy text here, and an unknown type stops the service from starting.
    directory = tiny[0]
    bad = subprocess.run([str(native_cli), "serve", "--config", str(_config(tmp_path / "bad.json", directory,
                                                                             kv_cache="bf16"))],
                         input=b"", capture_output=True)
    assert bad.returncode != 0 and b"not 'bf16'" in bad.stderr and b"paged-f16" in bad.stderr
    invalid = _config(tmp_path / "center.json", directory, kv_cache="paged-f16", kv_center_keys=True)
    bad_center = subprocess.run([str(native_cli), "serve", "--config", str(invalid)], input=b"", capture_output=True)
    assert bad_center.returncode and b"kv-center-keys requires TurboQuant" in bad_center.stderr
    _, _, text = _expected_greedy(tiny, 16)
    for mode, options in (("f16", {}), ("paged-f16", {}), ("tq3_5", {"kv_fp16_tail": 256})):
        request = f"req-{mode}"
        server = _serve(native_cli, _config(tmp_path / f"{mode}.json", directory, kv_cache=mode, text_flush_ms=0, **options),
                        [_start(request)])
        receipt = server.streams.receipt(request)
        assert receipt["status"] == "completed" and receipt["output_text"] == text, receipt


@pytest.mark.parametrize(("mode", "tail", "message"), [
    ("f16", 64, "kv-fp16-tail requires TurboQuant"),
    ("tq3_5", 31, "between 32 and 256"),
    ("tq3_5", 257, "between 32 and 256"),
    ("tq3_5", 40.5, "expected integer"),
])
def test_service_validates_fp16_tail(native_cli, tiny, tmp_path, mode, tail, message):
    path = _config(tmp_path / "tail.json", tiny[0], kv_cache=mode, kv_fp16_tail=tail)
    result = subprocess.run([native_cli, "serve", "--config", path], input=b"", capture_output=True)
    assert result.returncode and message in result.stderr.decode()


@pytest.mark.parametrize(("mode", "layers", "message"), [
    ("f16", 1, "kv-fp16-layers requires TurboQuant"),
    ("tq3_5", 4, "smaller than the number of decoder layers"),
    ("tq3_5", -1, "out of range"),
    ("tq3_5", 2**32, "out of range"),
    ("tq3_5", 0.5, "expected integer"),
])
def test_service_validates_fp16_layers(native_cli, tiny, tmp_path, mode, layers, message):
    path = _config(tmp_path / "layers.json", tiny[0], kv_cache=mode, kv_fp16_layers=layers)
    result = subprocess.run([native_cli, "serve", "--config", path], input=b"", capture_output=True)
    assert result.returncode and message in result.stderr.decode()


@pytest.mark.parametrize(("option", "flag", "values", "repetitions", "max_new"), [
    ("kv_fp16_layers", "--kv-fp16-layers", (0, 2), 12, 6),
    ("kv_orthogonal_sketch", "--kv-orthogonal-sketch", (False, True), 10, 12),
])
def test_service_selects_cold_page_encoding(native_cli, tiny, tmp_path, option, flag, values, repetitions, max_new):
    directory, _, tokenizer = tiny
    messages = [{"role": "user", "content": "red green blue " * repetitions}]
    prompt = _prompt_ids(tokenizer, messages)
    outputs = []
    for value in values:
        args = [native_cli, "generate", "--model", directory, "--backend", "cpu", "--kv-cache", "tq3_5",
                "--kv-center-keys", "--kv-fp16-tail", "32", flag, str(int(value)),
                "--tokens", ",".join(map(str, prompt)), "--max-new", str(max_new)]
        tokens = json.loads(subprocess.check_output(args))["tokens"]
        config = _config(tmp_path / f"{option}-{value}.json", directory, kv_cache="tq3_5",
                         kv_center_keys=True, kv_fp16_tail=32, **{option: value})
        request = _start("req-retained", max_output=max_new, messages=messages)
        receipt = _serve(native_cli, config, [request]).streams.receipt("req-retained")
        assert receipt["status"] == "completed", receipt
        assert receipt["output_text"] == tokenizer.decode(tokens, skip_special_tokens=True)
        outputs.append(receipt["output_text"])
    assert outputs[0] != outputs[1]


def test_service_selects_channel_page_layout(native_cli, tiny, tmp_path):
    directory, _, tokenizer = tiny
    messages = [{"role": "user", "content": "red green blue " * 15}]
    ids = _prompt_ids(tokenizer, messages)
    args = [native_cli, "generate", "--model", directory, "--backend", "cpu", "--kv-cache", "tq2_5",
            "--kv-fp16-tail", "32", "--tokens", ",".join(map(str, ids)), "--max-new", "16"]
    default = json.loads(subprocess.check_output(args))
    texts = []
    for layout in ("standard", "channel-keys", "channel-keys-corrected-values"):
        generated = json.loads(subprocess.check_output([*args, "--kv-page-layout", layout]))
        if layout == "standard":
            assert generated["tokens"] == default["tokens"]
        else:
            assert generated["kv_page_layout"] == layout
        mem = generated["paged_kv_memory"]
        correction = mem.get("resident_value_correction_bytes", 0)
        assert (correction > 0) == (layout == "channel-keys-corrected-values")
        assert mem["resident_page_payload_bytes"] == correction + sum(mem[k] for k in (
            "resident_code_bytes", "resident_norm_bytes", "resident_key_center_bytes", "resident_fp16_row_bytes"))
        config = _config(tmp_path / f"{layout}.json", directory, kv_cache="tq2_5", kv_page_layout=layout,
                         kv_fp16_tail=32)
        receipt = _serve(native_cli, config, [_start("req-layout", messages=messages)]).streams.receipt("req-layout")
        assert receipt["status"] == "completed", receipt
        assert receipt["execution"]["plan_id"] == "lokahi-native-gemma3-v1"
        assert receipt["output_text"] == tokenizer.decode(generated["tokens"], skip_special_tokens=True)
        texts.append(receipt["output_text"])
    assert len(set(texts)) == 3


@pytest.mark.parametrize(("options", "error"), [
    ({"kv_page_layout": "unknown"}, "kv-page-layout expects"),
    ({"kv_cache": "paged-f16", "kv_page_layout": "channel-keys"}, "require TurboQuant"),
    ({"kv_cache": "tq2_5", "kv_page_layout": "channel-keys", "kv_center_keys": True}, "per-channel bounds"),
    ({"kv_cache": "tq3_5", "kv_page_layout": "channel-keys-corrected-values",
      "kv_orthogonal_sketch": True}, "per-channel bounds"),
])
def test_service_validates_page_layout(native_cli, tiny, tmp_path, options, error):
    path = _config(tmp_path / "config.json", tiny[0], **options)
    result = subprocess.run([native_cli, "serve", "--config", path], input=b"", capture_output=True)
    assert result.returncode and error in result.stderr.decode()


def test_service_config_sets_the_tuning(native_cli, tiny, tmp_path):
    # "tuning" reaches the model loader: a field out of range stops the
    # service from starting, and one in range serves the same greedy text.
    directory = tiny[0]
    bad = subprocess.run([str(native_cli), "serve", "--config", str(_config(tmp_path / "bad.json", directory,
                                                                             tuning={"inflight_steps": 0}))],
                         input=b"", capture_output=True)
    assert bad.returncode != 0 and b"tuning: inflight_steps must be in [1, 8]" in bad.stderr
    _, _, text = _expected_greedy(tiny, 16)
    server = _serve(native_cli, _config(tmp_path / "c.json", directory, tuning={"inflight_steps": 4},
                                        text_flush_ms=0), [_start("req-tuned")])
    receipt = server.streams.receipt("req-tuned")
    assert receipt["status"] == "completed" and receipt["output_text"] == text, receipt


def test_text_is_coalesced_into_few_events(native_cli, tiny, tmp_path):
    server = _serve(native_cli, _config(tmp_path / "c.json", tiny[0], text_flush_ms=60_000), [_start("req-coalesce")])
    deltas = [d for d in server.streams.by_request["req-coalesce"] if d.get("kind") == "text_delta"]
    assert len(deltas) <= 1 and server.streams.text("req-coalesce") == server.streams.receipt("req-coalesce")["output_text"]


def test_seeded_sampling_is_reproducible_and_matches_generate(native_cli, tiny, tmp_path):
    directory, _, reference = tiny
    sampling = {"temperature": 1.5, "top_p": 0.95, "seed": -42, "stop": []}
    docs = [_start("req-seed-a", 24, sampling=sampling), _start("req-seed-b", 24, sampling=sampling)]
    server = _serve(native_cli, _config(tmp_path / "c.json", directory), docs)
    a, b = server.streams.receipt("req-seed-a"), server.streams.receipt("req-seed-b")
    assert a["output_text"] == b["output_text"]
    prompt = _prompt_ids(reference, MESSAGES)
    generated = subprocess.run(
        [str(native_cli), "generate", "--model", str(directory), "--backend", "cpu", "--tokens",
         ",".join(map(str, prompt)), "--max-new", "24", "--temperature", "1.5", "--top-p", "0.95",
         "--seed", str((-42) % (1 << 64))], capture_output=True, text=True, check=True)
    tokens = json.loads(generated.stdout)["tokens"]
    eos = reference.token_to_id(EOS_TOKEN)
    if eos in tokens:
        tokens = tokens[: tokens.index(eos) + 1]
    assert a["output_text"] == reference.decode(tokens, skip_special_tokens=True)
    assert a["usage"]["completion_tokens"] == len(tokens)


def test_stop_string_ends_the_output_before_it(native_cli, tiny, tmp_path):
    _, _, text = _expected_greedy(tiny, 16)
    if len(text) < 6:
        pytest.skip("greedy output too short to place a stop string")
    stop = text[len(text) // 2: len(text) // 2 + 2]
    doc = _start("req-stop", 16, sampling={"temperature": 0.0, "top_p": 1.0, "seed": 7, "stop": [stop]})
    server = _serve(native_cli, _config(tmp_path / "c.json", tiny[0], text_flush_ms=0), [doc])
    receipt = server.streams.receipt("req-stop")
    assert receipt["status"] == "completed" and receipt["finish_reason"] == "stop"
    assert receipt["output_text"] == text[: text.find(stop)] == server.streams.text("req-stop")


def test_unservable_requests_get_one_rejected_receipt(native_cli, tiny, tmp_path):
    now = int(time.time() * 1000)
    cases = {
        "req-unknown-model": (_start("req-unknown-model", model=dict(MODEL, revision="c" * 40)),
                              "unsupported-model-revision"),
        "req-old-runtime": (_start("req-old-runtime", runtime_revision="2" * 64), "runtime-revision-mismatch"),
        "req-expired": (_start("req-expired", created_at_unix_ms=now - 10_000, deadline_unix_ms=now - 1_000),
                        "deadline-exceeded"),
        "req-too-long": (_start("req-too-long", 400, objective={"context_tokens": 64}), "context-exceeded"),
        "req-small-memory": (_start("req-small-memory", memory={"max_resident_weight_bytes": 1}), "memory-limit"),
    }
    docs = [doc for doc, _ in cases.values()] + [_control("drain"), _start("req-after-drain")]
    server = _serve(native_cli, _config(tmp_path / "c.json", tiny[0]), docs)
    for request_id, (_, code) in list(cases.items()) + [("req-after-drain", (None, "service-draining"))]:
        stream = server.streams.by_request[request_id]
        assert len(stream) == 1, stream
        receipt = stream[0]
        assert receipt["status"] == "rejected" and receipt["terminal_sequence"] == 0
        assert receipt["failure"]["code"] == code and receipt["failure"]["stage"] == "not_started"


def test_invalid_documents_and_duplicates_produce_no_output(native_cli, tiny, tmp_path):
    server = Server(native_cli, _config(tmp_path / "c.json", tiny[0], text_flush_ms=0))
    invalid = sorted((KIT / "fixtures" / "invalid").glob("*.json"))
    for path in invalid:
        server.send(path.read_bytes().replace(b"\n", b" "))
    server.send(b"not json")
    for path in (KIT / "fixtures" / "valid").glob("event-*.json"):
        server.send(path.read_bytes().replace(b"\n", b" "))  # events are not accepted as input
    long = _start("req-dup", 3000)
    server.send(long)
    server.read_until(lambda d: d.get("kind") == "accepted")
    server.send(long)  # still in flight
    server.send(_control("cancel", "req-dup"))
    receipt = server.receipt("req-dup")
    assert server.close() == 0
    assert receipt["status"] in ("cancelled", "completed")
    assert len(server.errors) == len(invalid) + 1 + 2 + 1, server.errors
    assert any("already in flight" in e for e in server.errors)
    assert set(server.streams.by_request) == {"req-dup"}


def test_cancel_queued_and_running_requests(native_cli, tiny, tmp_path):
    server = Server(native_cli, _config(tmp_path / "c.json", tiny[0], text_flush_ms=0, queue_limit=4))
    server.send(_start("req-running", 4000))
    server.send(_start("req-queued", 8))
    server.read_until(lambda d: d["request_id"] == "req-running" and d.get("kind") == "text_delta")
    server.send(_control("cancel", "req-queued"))
    server.send(_control("cancel", "req-running"))
    server.send(_control("cancel", "req-never-sent"))  # unknown targets are ignored
    assert server.close() == 0
    queued = server.streams.receipt("req-queued")
    assert queued["status"] == "cancelled" and queued["failure"]["stage"] == "not_started"
    assert [d.get("kind") for d in server.streams.by_request["req-queued"][:-1]] == ["accepted", "queue_state"]
    running = server.streams.receipt("req-running")
    assert running["status"] == "cancelled" and running["failure"]["stage"] == "partial_output"
    assert running["output_text"] == server.streams.text("req-running")
    assert 0 < running["usage"]["completion_tokens"] < 4000
    # Cancelling after the receipt is a no-op too.
    again = Server(native_cli, _config(tmp_path / "c2.json", tiny[0]))
    again.send(_start("req-done"))
    again.receipt("req-done")
    again.send(_control("cancel", "req-done"))
    assert again.close() == 0 and len(again.streams.by_request["req-done"]) >= 2 and not again.errors


def test_a_full_queue_rejects_as_retryable(native_cli, tiny, tmp_path):
    server = Server(native_cli, _config(tmp_path / "c.json", tiny[0], text_flush_ms=0, queue_limit=0))
    server.send(_start("req-busy", 4000))
    server.read_until(lambda d: d["request_id"] == "req-busy" and d.get("kind") == "text_delta")
    server.send(_start("req-overflow"))
    rejected = server.receipt("req-overflow")
    server.send(_control("cancel", "req-busy"))
    assert server.close() == 0
    assert rejected["failure"]["code"] == "overloaded" and rejected["failure"]["retryable"] is True


def test_deadline_stops_a_running_request(native_cli, tiny, tmp_path):
    now = int(time.time() * 1000)
    doc = _start("req-deadline", 4000, created_at_unix_ms=now, deadline_unix_ms=now + 1500)
    server = _serve(native_cli, _config(tmp_path / "c.json", tiny[0], text_flush_ms=0), [doc])
    receipt = server.streams.receipt("req-deadline")
    if receipt["status"] == "completed":
        pytest.skip("the fixture finished 4000 tokens inside the deadline on this machine")
    assert receipt["status"] == "failed" and receipt["finish_reason"] == "error"
    assert receipt["failure"]["code"] == "deadline-exceeded"
    assert receipt["failure"]["stage"] in ("running", "partial_output")


ENVELOPE = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_char), ctypes.c_size_t)


# Continuous batching (max_sequences > 1, Metal): requests share the model,
# each in its own sequence, and every step decodes the running ones in one
# pass. Each must stream exactly what it streams served alone.
def _metal_or_skip():
    if "metal" not in os.environ.get("LOKAHI_TEST_BACKENDS", "cpu"):
        pytest.skip("Metal only")


def _alone(native_cli, tiny, tmp_path, docs, **load) -> dict[str, tuple[str, dict]]:
    """Each request served by itself (max_sequences 1): its text and receipt."""
    out = {}
    for doc in docs:
        server = _serve(native_cli, _config(tmp_path / f"alone-{doc['request_id']}.json", tiny[0], backend="metal",
                                            text_flush_ms=0, **load), [doc])
        out[doc["request_id"]] = (server.streams.text(doc["request_id"]), server.streams.receipt(doc["request_id"]))
    return out


@pytest.mark.parametrize("mode", ["auto", "paged-f16", "tq2_5"])
def test_batched_requests_stream_what_each_streams_alone(native_cli, tiny, tmp_path, mode):
    _metal_or_skip()
    docs = [_start("batch-a", 16), _start("batch-b", 9), _start("batch-c", 12),
            _start("batch-d", 16, sampling={"temperature": 0.8, "top_p": 0.9, "seed": 7}),
            _start("batch-e", 5), _start("batch-f", 14)]
    alone = _alone(native_cli, tiny, tmp_path, docs, kv_cache=mode)
    config = _config(tmp_path / "batched.json", tiny[0], backend="metal", text_flush_ms=0, max_sequences=4, kv_cache=mode)
    server = _serve(native_cli, config, docs)
    largest = 0
    for doc in docs:
        rid = doc["request_id"]
        text, receipt = alone[rid]
        got = server.streams.receipt(rid)
        assert got["status"] == "completed", got
        assert got["output_text"] == text == server.streams.text(rid) == receipt["output_text"], rid
        assert got["usage"] == receipt["usage"] and got["finish_reason"] == receipt["finish_reason"], rid
        assert got["execution"]["route"] == "batch_generator"
        largest = max(largest, got["metrics"]["maximum_batch_size"])
    # Six requests through four sequences: some ran four at once, and the last
    # two started as earlier ones finished.
    assert largest == 4 and not server.errors


def _messages_at(reference, length, character="x"):
    messages = [{"role": "user", "content": ""}]
    messages[0]["content"] = character * (length - len(_prompt_ids(reference, messages)))
    assert len(_prompt_ids(reference, messages)) == length
    return messages


@pytest.mark.parametrize(("mode", "sequences"), [("tq2_5", 1), ("tq3_5", 2)])
def test_receipt_identifies_corrected_metal_prefill(native_cli, tiny, tmp_path, mode, sequences):
    _metal_or_skip()
    directory, _, tokenizer = tiny
    docs = [_start("cold", 8, messages=_messages_at(tokenizer, 180)),
            _start("boundary", 8, messages=_messages_at(tokenizer, 100, "y")),
            _start("short", 8, messages=_messages_at(tokenizer, 60, "z"))]
    # At a 32-token FP16 tail the first cold page is published at token 100.
    # The boundary request can use it in decode, after its prefill has ended.
    for layout in ("channel-keys", "channel-keys-corrected-values"):
        config = _config(tmp_path / f"{layout}.json", directory, backend="metal", kv_cache=mode,
                         kv_page_layout=layout, kv_fp16_tail=32, max_sequences=sequences)
        streams = _serve(native_cli, config, docs).streams
        for doc in docs:
            rid = doc["request_id"]
            receipt = streams.receipt(rid)
            assert receipt["status"] == "completed" and receipt["execution"]["backend"] == "metal"
            expected = "lokahi-native-gemma3-v1"
            if layout == "channel-keys-corrected-values" and rid == "cold":
                expected += f":{mode}:channel-keys-corrected-values:prefill"
            assert receipt["execution"]["plan_id"] == expected


@pytest.mark.parametrize("backend", ["cpu", "metal"])
def test_private_row_limit_rejects_without_streaming(native_cli, tiny, tmp_path, backend):
    if backend == "metal":
        _metal_or_skip()
    doc = _start("private-rows", 8, messages=_messages_at(tiny[2], 60))
    config = _config(tmp_path / "limit.json", tiny[0], backend=backend, kv_cache="paged-f16",
                     kv_private_row_budget_bytes=0)
    streams = _serve(native_cli, config, [doc]).streams
    receipt = streams.receipt("private-rows")
    assert receipt["status"] == "failed" and receipt["failure"]["code"] == "memory-limit"
    assert receipt["usage"]["completion_tokens"] == 0 and streams.text("private-rows") == ""


@pytest.mark.parametrize(("backend", "cap"), [("cpu", 4 * 2**20), ("metal", 10 * 2**20)])
def test_runtime_budget_spans_prefill_and_unblocks_later_request(native_cli, tiny, tmp_path, backend, cap):
    if backend == "metal":
        _metal_or_skip()
    request = _start("long-prefill", 8, messages=_messages_at(tiny[2], 3800))
    control = _start("normal", 16)
    config = _config(tmp_path / "runtime-cap.json", tiny[0], backend=backend, kv_cache="paged-f16",
                     ram_budget_bytes=cap)
    report = tmp_path / "peaks.json"
    streams = _serve(native_cli, config, [request, control], memory_report=report).streams
    peaks = json.loads(report.read_text())
    assert 0 < peaks["peak_inference_allocation_bytes"] <= cap and peaks["peak_ssd_scratch_bytes"] == 0
    assert peaks["peak_process_rss_bytes"] > 0
    failed = streams.receipt("long-prefill")
    assert failed["status"] == "failed" and failed["failure"]["code"] == "memory-limit"
    assert "runtime inference memory" in failed["failure"]["message"]
    assert failed["usage"]["completion_tokens"] == 0 and streams.text("long-prefill") == ""
    expected = _expected_greedy(tiny, 16)[2]
    result = streams.receipt("normal")
    assert result["status"] == "completed" and result["output_text"] == expected


def test_runtime_budget_includes_resident_weights_at_startup(native_cli, tiny, tmp_path):
    config = _config(tmp_path / "too-small.json", tiny[0], ram_budget_bytes=1)
    result = subprocess.run([native_cli, "serve", "--config", config], input=b"", capture_output=True)
    assert result.returncode != 0 and b"runtime inference memory byte budget exceeded" in result.stderr


def test_wire_runtime_budget_counts_resident_contiguous_kv(native_cli, tiny, tmp_path):
    # Two global FP32 attention layers at this context occupy 256 MiB on
    # their own. The generated checkpoint and actual prompt stay small.
    config = _config(tmp_path / "fixed-cache.json", tiny[0], backend="cpu", max_context=131072)
    low = _start("resident-too-large", memory={"max_runtime_memory_bytes": 256 * 2**20,
                                                     "max_resident_weight_bytes": 256 * 2**20})
    high = _start("resident-fits", 16)
    streams = _serve(native_cli, config, [low, high]).streams
    rejected = streams.receipt("resident-too-large")
    assert rejected["failure"]["code"] == "memory-limit" and rejected["failure"]["stage"] == "not_started"
    assert rejected["usage"]["completion_tokens"] == 0 and streams.text("resident-too-large") == ""
    assert streams.receipt("resident-fits")["output_text"] == _expected_greedy(tiny, 16)[2]


@pytest.mark.skipif(sys.platform != "darwin" or not os.environ.get("LOKAHI_KV_SPILL_TEST_DIR"),
                    reason="file-backed KV needs private local SSD scratch on macOS")
@pytest.mark.parametrize("backend", ["cpu", "metal"])
def test_service_ssd_budget_refuses_file_backing_only(native_cli, tiny, tmp_path, backend):
    if backend == "metal":
        _metal_or_skip()
    # Four layers with two width-64 KV heads store 2,048 bytes per FP16
    # token. The 100-token prompt seals one full 64-token SSD page.
    page_bytes = 64 * 2048
    with tempfile.TemporaryDirectory(dir=os.environ["LOKAHI_KV_SPILL_TEST_DIR"]) as scratch:
        for cap in (0, page_bytes):
            config = _config(tmp_path / f"ssd-{cap}.json", tiny[0], backend=backend, kv_cache="paged-f16",
                             kv_backing_dir=scratch, ssd_budget_bytes=cap)
            docs = [_start("uses-file", 4, messages=_messages_at(tiny[2], 100)),
                    _start("fits-ram", 4, messages=_messages_at(tiny[2], 32))]
            report = tmp_path / f"ssd-{cap}-peaks.json"
            streams = _serve(native_cli, config, docs, memory_report=report).streams
            result = streams.receipt("uses-file")
            if cap:
                assert result["status"] == "completed"
            else:
                assert result["failure"]["code"] == "memory-limit"
                assert "runtime SSD scratch" in result["failure"]["message"]
                assert result["usage"]["completion_tokens"] == 0 and streams.text("uses-file") == ""
            assert json.loads(report.read_text())["peak_ssd_scratch_bytes"] == cap
            assert streams.receipt("fits-ram")["status"] == "completed"
            assert not list(Path(scratch).iterdir())


def test_page_limit_meters_tokens_before_failure(native_cli, tiny, tmp_path):
    boundary = _start("boundary", 20, messages=_messages_at(tiny[2], 60))
    config = _config(tmp_path / "limit.json", tiny[0], kv_cache="paged-f16",
                     kv_page_budget_bytes=32768, text_flush_ms=0)
    streams = _serve(native_cli, config, [boundary]).streams
    receipt = streams.receipt("boundary")
    assert receipt["failure"]["code"] == "memory-limit"
    assert receipt["usage"] == {"prompt_tokens": 60, "completion_tokens": 8, "total_tokens": 68}
    assert receipt["output_text"] == streams.text("boundary")


def test_paged_batch_keeps_peer_stream_on_budget_failure(native_cli, tiny, tmp_path):
    _metal_or_skip()
    survivor = _start("small", 20, messages=_messages_at(tiny[2], 27))
    boundary = _start("boundary", 20, messages=_messages_at(tiny[2], 60))
    expected, _ = _alone(native_cli, tiny, tmp_path, [survivor], kv_cache="paged-f16")["small"]
    config = _config(tmp_path / "bounded.json", tiny[0], backend="metal", max_sequences=2,
                     kv_cache="paged-f16", kv_page_budget_bytes=32768, text_flush_ms=0)
    streams = _serve(native_cli, config, [survivor, boundary]).streams
    completed, failed = streams.receipt("small"), streams.receipt("boundary")
    assert completed["status"] == "completed" and completed["output_text"] == expected
    assert completed["metrics"]["maximum_batch_size"] == 2
    assert failed["status"] == "failed" and failed["failure"]["code"] == "memory-limit"
    assert failed["usage"]["completion_tokens"] == 8


def test_cancelling_one_batched_request_leaves_the_others(native_cli, tiny, tmp_path):
    _metal_or_skip()
    docs = [_start("keep-a", 16), _start("drop-b", 4000 - 3000), _start("keep-c", 12)]
    alone = _alone(native_cli, tiny, tmp_path, [docs[0], docs[2]])
    server = Server(native_cli, _config(tmp_path / "cancel.json", tiny[0], backend="metal", text_flush_ms=0,
                                        max_sequences=4))
    for doc in docs:
        server.send(doc)
    server.read_until(lambda d: d.get("request_id") == "drop-b" and d.get("kind") == "text_delta")
    server.send(_control("cancel", "drop-b"))
    assert server.close() == 0
    assert server.streams.receipt("drop-b")["status"] == "cancelled"
    for rid in ("keep-a", "keep-c"):
        assert server.streams.receipt(rid)["output_text"] == alone[rid][0], rid


@pytest.fixture(scope="module")
def lib(native_cli):
    name = "liblokahi.dylib" if sys.platform == "darwin" else "liblokahi.so"
    library = ctypes.CDLL(str(Path(native_cli).parent / name))
    library.lokahi_last_error.restype = ctypes.c_char_p
    library.lokahi_service_create.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
    library.lokahi_service_start.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ENVELOPE,
                                             ctypes.c_void_p]
    library.lokahi_service_start_rgb.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p,
                                                 ctypes.c_size_t, ENVELOPE, ctypes.c_void_p]
    library.lokahi_service_control.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    library.lokahi_service_free.argtypes = [ctypes.c_void_p]
    return library


def test_c_abi_service_streams_and_frees_with_receipts(lib, tiny, tmp_path):
    assert lib.lokahi_service_mlx_policy_version() == 1
    directory = tiny[0]
    _, _, text = _expected_greedy(tiny, 16)
    config = _config(tmp_path / "c.json", directory, text_flush_ms=0).read_bytes()
    streams = Streams()
    lock = threading.Lock()
    done = threading.Event()

    @ENVELOPE
    def sink(context, data, length):
        with lock:
            doc = streams.add(ctypes.string_at(data, length))
        if doc["message_type"] == "receipt" and doc["request_id"] == "req-abi":
            done.set()

    service = ctypes.c_void_p()
    assert lib.lokahi_service_create(config, len(config), ctypes.byref(service)) == 0, lib.lokahi_last_error()
    try:
        start = json.dumps(_start("req-abi")).encode()
        assert lib.lokahi_service_start(service, start, len(start), sink, None) == 0, lib.lokahi_last_error()
        assert done.wait(60)
        assert streams.receipt("req-abi")["output_text"] == text
        bad = b'{"schema_version": 1}'
        assert lib.lokahi_service_start(service, bad, len(bad), sink, None) != 0
        assert lib.lokahi_service_control(service, bad, len(bad)) != 0
        descriptor = {"format": "rgb8", "width": 2, "height": 2, "byte_length": 12}
        image = json.dumps(_start("req-abi-image", operation="vlm.generate", image=descriptor,
                                  messages=[{"role": "user", "content": "Read the image."}])).encode()
        pixels = bytes(12)
        assert lib.lokahi_service_start(service, image, len(image), sink, None) != 0
        assert lib.lokahi_service_start_rgb(service, image, len(image), pixels, 11, sink, None) != 0
        assert lib.lokahi_service_start_rgb(service, image, len(image), pixels, 12, sink, None) == 0, lib.lokahi_last_error()
        assert streams.receipt("req-abi-image")["failure"]["code"] == "unsupported-image-input"
        long = json.dumps(_start("req-abi-long", 4000)).encode()
        assert lib.lokahi_service_start(service, long, len(long), sink, None) == 0
    finally:
        lib.lokahi_service_free(service)  # cancels the long request and delivers its receipt first
    receipt = streams.receipt("req-abi-long")
    assert receipt["status"] in ("cancelled", "completed")


def test_sealed_page_limit_reports_a_bounded_failure(native_cli, tiny, tmp_path):
    config = _config(tmp_path / "limit.json", tiny[0], backend="cpu", kv_cache="paged-f16", kv_page_budget_bytes=0)
    reply = _serve(native_cli, config, [_start("bounded")]).streams.receipt("bounded")
    assert reply["status"] == "failed" and reply["failure"]["code"] == "memory-limit"
    assert reply["failure"]["stage"] == "running" and not reply["failure"]["retryable"]
    assert "KV page byte budget exceeded" in reply["failure"]["message"]


@pytest.mark.parametrize("value", [-1, 1.5, "16384", 2**54])
def test_page_limit_rejects_inexact_config(native_cli, tiny, tmp_path, value):
    path = _config(tmp_path / "invalid.json", tiny[0], backend="cpu", kv_cache="paged-f16", kv_page_budget_bytes=value)
    result = subprocess.run([native_cli, "serve", "--config", path], input=b"", capture_output=True)
    assert result.returncode != 0


@pytest.mark.parametrize("arch", ["gemma3", "qwen3_5"])
@pytest.mark.parametrize("backend", ["cpu", "metal"])
def test_multiturn_conversation_cache_warm_and_encrypted_cold_ssd(arch, backend, tmp_path):
    if backend == "metal" and "metal" not in os.environ.get("LOKAHI_TEST_BACKENDS", "cpu").split(","):
        pytest.skip("metal backend not enabled in LOKAHI_TEST_BACKENDS")

    from lokahi.fixtures.chat_model import CHATML_TEMPLATE, EOS_TOKEN, SPECIAL_TOKENS, VOCAB_SIZE, tokenizer_json
    from lokahi.fixtures.qwen35_tiny import TinyQwen35Spec, write_tiny_qwen35

    model_dir = tmp_path / f"model-{arch}"
    if arch == "gemma3":
        write_tiny_chat_model(model_dir, seed=7)
    else:
        eos = 256 + SPECIAL_TOKENS.index(EOS_TOKEN)
        write_tiny_qwen35(model_dir, TinyQwen35Spec(vocab_size=VOCAB_SIZE, seed=7, extra={"eos_token_id": [eos]}))
        (model_dir / "tokenizer.json").write_text(json.dumps(tokenizer_json(), ensure_ascii=False), encoding="utf-8")
        (model_dir / "tokenizer_config.json").write_text(
            json.dumps({"chat_template": CHATML_TEMPLATE, "bos_token": None, "eos_token": EOS_TOKEN}),
            encoding="utf-8",
        )

    lib_path = ROOT / "native" / "engine" / "build" / ("liblokahi.dylib" if sys.platform == "darwin" else "liblokahi.so")
    if not lib_path.exists():
        pytest.skip("shared library not built")
    lib = ctypes.CDLL(str(lib_path))

    class GovernorPolicy(ctypes.Structure):
        _fields_ = [
            ("ram_budget_bytes", ctypes.c_uint64),
            ("ssd_budget_bytes", ctypes.c_uint64),
            ("objective", ctypes.c_uint8),
            ("w_ram", ctypes.c_float),
            ("w_ssd", ctypes.c_float),
            ("w_speed", ctypes.c_float),
        ]

    ENVELOPE = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t)
    lib.lokahi_service_create.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
    lib.lokahi_service_create.restype = ctypes.c_int32
    lib.lokahi_service_free.argtypes = [ctypes.c_void_p]
    lib.lokahi_service_start.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ENVELOPE, ctypes.c_void_p]
    lib.lokahi_service_start.restype = ctypes.c_int32
    lib.lokahi_service_set_policy_v1.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(GovernorPolicy), ctypes.POINTER(ctypes.c_int32)
    ]
    lib.lokahi_service_set_policy_v1.restype = ctypes.c_int32
    lib.lokahi_service_erase_namespace_v1.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint64)
    ]
    lib.lokahi_service_erase_namespace_v1.restype = ctypes.c_int32
    lib.lokahi_last_error.restype = ctypes.c_char_p

    spill_dir = tmp_path / f"spill-{arch}-{backend}"
    spill_dir.mkdir()
    sys_msg = {"role": "system", "content": "You are Lōkahi, a fast Apple Silicon assistant running locally on Mac."}
    turn1_msgs = [sys_msg, {"role": "user", "content": "Summarize unified memory in one short phrase."}]

    cfg_bytes = json.dumps({
        "models": [dict(MODEL, directory=str(model_dir))],
        "backend": backend,
        "runtime_revision": RUNTIME,
        "max_context": 512,
        "max_sequences": 1 if backend == "cpu" else 2,
        "ram_budget_bytes": 2 * 1024 ** 3,
        "ssd_budget_bytes": 512 * 1024 ** 2,
        "ssd_reserve_bytes": 1024 * 1024,
        "kv_spill_dir": str(spill_dir),
    }).encode("utf-8")

    streams = Streams()
    lock = threading.Lock()
    events: dict[str, threading.Event] = {}

    @ENVELOPE
    def sink(_ctx, data, length):
        raw = ctypes.string_at(data, length)
        with lock:
            doc = streams.add(raw)
            ev = events.get(doc["request_id"])
            if doc["message_type"] == "receipt" and ev is not None:
                ev.set()

    def call(service, req_id: str, messages: list[dict], **extra) -> dict:
        ev = threading.Event()
        with lock:
            events[req_id] = ev
        payload = json.dumps(_start(req_id, max_output=6, messages=messages, **extra)).encode("utf-8")
        assert lib.lokahi_service_start(service, payload, len(payload), sink, None) == 0, lib.lokahi_last_error()
        assert ev.wait(60)
        receipt = streams.receipt(req_id)
        assert receipt["status"] == "completed", receipt
        return receipt

    svc = ctypes.c_void_p()
    assert lib.lokahi_service_create(cfg_bytes, len(cfg_bytes), ctypes.byref(svc)) == 0, lib.lokahi_last_error()
    try:
        # Turn 1: parks conversation state in Warm RAM under c_tenant_alpha / conv_1.
        r1 = call(svc, "t1", turn1_msgs, cache_namespace="c_tenant_alpha", conversation_id="conv_1")
        turn2_msgs = turn1_msgs + [
            {"role": "assistant", "content": r1["output_text"]},
            {"role": "user", "content": "Now give one detail about NVMe."},
        ]

        # Fresh uncached baseline (no cache_namespace) for Turn 2 output reference.
        r2_uncached = call(svc, "t2-uncached", turn2_msgs)

        # Turn 2 Warm RAM hit under c_tenant_alpha / conv_1.
        r2_warm = call(svc, "t2-warm", turn2_msgs, cache_namespace="c_tenant_alpha", conversation_id="conv_1")
        if backend == "cpu":
            assert r2_warm["output_text"] == r2_uncached["output_text"]

        # Re-park Turn 1 state under conv_cold, then tighten RAM slider below weights to force
        # immediate encrypted Cold SSD demotion (.lokahi.enc), then restore budget and resume Turn 2!
        _ = call(svc, "t1-cold", turn1_msgs, cache_namespace="c_tenant_alpha", conversation_id="conv_cold")
        unload = ctypes.c_int32(-1)
        tight = GovernorPolicy(1, 512 * 1024 ** 2, 1, 0.0, 0.0, 0.0)
        assert lib.lokahi_service_set_policy_v1(svc, ctypes.byref(tight), ctypes.byref(unload)) == 0
        assert unload.value == 1
        enc_files = list(spill_dir.glob("*.lokahi.enc"))
        assert len(enc_files) >= 1, "expected encrypted Cold SSD spill blobs on RAM slider contraction"

        generous = GovernorPolicy(2 * 1024 ** 3, 512 * 1024 ** 2, 1, 0.0, 0.0, 0.0)
        assert lib.lokahi_service_set_policy_v1(svc, ctypes.byref(generous), ctypes.byref(unload)) == 0
        assert unload.value == 0

        # Cold SSD hit must decrypt & produce the EXACT bit-identical output of the Warm RAM hit!
        r2_cold = call(svc, "t2-cold", turn2_msgs, cache_namespace="c_tenant_alpha", conversation_id="conv_cold")
        assert r2_cold["output_text"] == r2_warm["output_text"]

        # Sibling conversation in same namespace reuses shared system prompt cleanly.
        sibling_msgs = [sys_msg, {"role": "user", "content": "Different sibling question."}]
        r_sib_uncached = call(svc, "sib-uncached", sibling_msgs)
        r_sib_cached = call(svc, "sib-cached", sibling_msgs, cache_namespace="c_tenant_alpha", conversation_id="conv_2")
        if backend == "cpu":
            assert r_sib_cached["output_text"] == r_sib_uncached["output_text"]

        # Explicit cryptographic namespace erasure wipes both Warm RAM and Cold SSD blobs.
        assert lib.lokahi_service_set_policy_v1(svc, ctypes.byref(tight), ctypes.byref(unload)) == 0
        assert len(list(spill_dir.glob("*.lokahi.enc"))) >= 1
        erased = ctypes.c_uint64(0)
        assert lib.lokahi_service_erase_namespace_v1(svc, b"c_tenant_alpha", ctypes.byref(erased)) == 0
        assert erased.value >= 2
        assert list(spill_dir.glob("*.lokahi.enc")) == []
    finally:
        lib.lokahi_service_free(svc)


@pytest.mark.parametrize("mode", ["paged-f16", "tq2_5"])
def test_batched_hybrid_qwen35_paged_kv_matches_alone(native_cli, tmp_path, mode):
    _metal_or_skip()
    from lokahi.fixtures.chat_model import CHATML_TEMPLATE, EOS_TOKEN, SPECIAL_TOKENS, VOCAB_SIZE, tokenizer_json
    from lokahi.fixtures.qwen35_tiny import TinyQwen35Spec, write_tiny_qwen35

    model_dir = tmp_path / f"qwen35-{mode}"
    eos = 256 + SPECIAL_TOKENS.index(EOS_TOKEN)
    write_tiny_qwen35(model_dir, TinyQwen35Spec(vocab_size=VOCAB_SIZE, seed=11, extra={"eos_token_id": [eos]}))
    (model_dir / "tokenizer.json").write_text(json.dumps(tokenizer_json(), ensure_ascii=False), encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": CHATML_TEMPLATE, "bos_token": None, "eos_token": EOS_TOKEN}),
        encoding="utf-8",
    )
    qwen_model = dict(MODEL, id="tiny-qwen35", adapter_id="qwen3_5")
    prompts = [
        [{"role": "user", "content": "First hybrid chat prompt."}],
        [{"role": "user", "content": "Second longer hybrid DeltaNet + GQA chat prompt for paged batching."}],
        [{"role": "user", "content": "Third concurrent request."}],
        [{"role": "user", "content": "Fourth concurrent request with seeded sampling."}],
    ]
    docs = [
        _start("q-a", 12, model=qwen_model, messages=prompts[0]),
        _start("q-b", 9, model=qwen_model, messages=prompts[1]),
        _start("q-c", 14, model=qwen_model, messages=prompts[2]),
        _start("q-d", 10, model=qwen_model, messages=prompts[3],
               sampling={"temperature": 0.7, "top_p": 0.9, "seed": 19}),
    ]
    alone: dict[str, tuple[str, dict]] = {}
    for doc in docs:
        rid = doc["request_id"]
        cfg = _config(tmp_path / f"alone-{rid}.json", model_dir, models=[dict(qwen_model, directory=str(model_dir))],
                      backend="metal", text_flush_ms=0, kv_cache=mode)
        srv = _serve(native_cli, cfg, [doc])
        alone[rid] = (srv.streams.text(rid), srv.streams.receipt(rid))

    batched_cfg = _config(tmp_path / "batched-qwen.json", model_dir,
                          models=[dict(qwen_model, directory=str(model_dir))],
                          backend="metal", text_flush_ms=0, max_sequences=4, kv_cache=mode)
    server = _serve(native_cli, batched_cfg, docs)
    largest = 0
    for doc in docs:
        rid = doc["request_id"]
        text, receipt = alone[rid]
        got = server.streams.receipt(rid)
        assert got["status"] == "completed", got
        assert got["output_text"] == text == server.streams.text(rid) == receipt["output_text"], rid
        assert got["usage"] == receipt["usage"] and got["finish_reason"] == receipt["finish_reason"], rid
        assert got["execution"]["route"] == "batch_generator"
        largest = max(largest, got["metrics"]["maximum_batch_size"])
    assert largest == 4 and not server.errors
