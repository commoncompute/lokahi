"""Shared fixtures for the Lokahi test suite."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "native" / "engine"


@pytest.fixture(scope="session")
def native_cli(tmp_path_factory) -> Path:
    prebuilt = os.environ.get("LOKAHI_NATIVE_BUILD_DIR")
    if prebuilt:
        cli = Path(prebuilt) / "lokahi"
        if not cli.exists():
            pytest.fail(f"LOKAHI_NATIVE_BUILD_DIR has no lokahi binary: {cli}")
        return cli
    if shutil.which("cmake") is None or shutil.which("c++") is None:
        pytest.skip("cmake and a C++ compiler are required to build the native engine")
    build = tmp_path_factory.mktemp("native-build")
    subprocess.run(
        ["cmake", "-S", str(ENGINE), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["cmake", "--build", str(build), "-j", str(os.cpu_count() or 2)],
        check=True,
        capture_output=True,
    )
    return build / "lokahi"


@pytest.fixture
def full_vocab_chat_model(tmp_path):
    """Give every output logit a real tokenizer ID for strict token replay."""
    from lokahi.fixtures.chat_model import SPECIAL_TOKENS, VOCAB_SIZE, write_tiny_chat_model

    model = write_tiny_chat_model(tmp_path / "model")
    path = model / "tokenizer.json"
    tokenizer = json.loads(path.read_text())
    for index in range(256 + len(SPECIAL_TOKENS), VOCAB_SIZE):
        tokenizer["added_tokens"].append({**tokenizer["added_tokens"][-1],
                                          "id": index, "content": f"<|reserved_{index}|>"})
    path.write_text(json.dumps(tokenizer))
    return model
