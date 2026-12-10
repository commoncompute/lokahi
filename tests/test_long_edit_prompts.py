import subprocess

import pytest

from benchmarks.benchmark_native_edit import FIX, TARGET, git
from benchmarks.prepare_native_edit import edit_prompts, format_example_system


def test_multi_file_edit_prompt_keeps_target_and_request_at_every_length():
    def tokenize(texts):
        return [list(text.encode()) for text in texts]

    def sources():
        yield "a", "abcdef"
        yield "b", "12345"
        raise AssertionError("read beyond the largest requested context")

    rows = list(edit_prompts(tokenize, "<", "target", "?>", [19, 12], sources()))
    assert [bytes(ids) for _, ids, _ in rows] == [b"<targetabcdef1234?>", b"<targetabc?>"]
    assert rows[0][2] == [{"path": "a", "token_start": 7, "tokens_used": 6},
                          {"path": "b", "token_start": 13, "tokens_used": 4}]
    assert rows[1][2] == [{"path": "a", "token_start": 7, "tokens_used": 3}]
    with pytest.raises(ValueError, match="cannot fill"):
        list(edit_prompts(tokenize, "<", "target", ">", [20], [("a", "abcdef")]))


def test_format_example_applies_to_unrelated_file_and_keeps_parent_excerpt(tmp_path):
    parent = git("show", f"{FIX}^:{TARGET}").decode()
    system = format_example_system(parent)
    assert system.endswith("".join(parent.splitlines(keepends=True)[60:76]))
    assert "check_fragment_layout" not in system
    patch = system[system.index("--- a/"):system.index("\nRepository excerpts")]
    target = tmp_path / "src" / "logging.cpp"
    target.parent.mkdir()
    original = ("void setup() {\n  auto file = open_log();\n  auto writer = make_writer(file);\n"
                "  writer.configure();\n  writer.start();\n  watch(writer);\n}\n")
    target.write_text(original)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "apply", "-"], input=patch, text=True, check=True)
    assert target.read_text() == original.replace("  writer.start();", "  writer.flush();\n  writer.start();")
