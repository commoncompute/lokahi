"""Deterministic input fixtures and task oracles for the Phase 1 scoreboard."""
from __future__ import annotations

import difflib
import hashlib
import re
from bisect import bisect_left
from collections import defaultdict
from typing import Any


EDIT_PATH = "src/retries.py"
EDIT_SOURCE = "def retry_budget():\n    return 2\n"
EDIT_REQUESTS = (
    "Change retry_budget() in src/retries.py to return 3 instead of 2. Return only a unified diff.",
    "Raise the retry budget from two to three in src/retries.py. Output one unified diff only.",
    "In src/retries.py the retry_budget function must return 3. Reply with the unified patch only.",
    "Fix src/retries.py so retry_budget() returns 3. Give only the unified diff.",
)
EDIT_EXPECTED = "".join(difflib.unified_diff(
    EDIT_SOURCE.splitlines(keepends=True),
    EDIT_SOURCE.replace("return 2", "return 3").splitlines(keepends=True),
    fromfile=f"a/{EDIT_PATH}", tofile=f"b/{EDIT_PATH}",
))

TOOL_ARGUMENTS: dict[str, Any] = {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"},
}, "required": ["city", "days"], "additionalProperties": False}
TOOL_EXPECTED = {"name": "lookup_forecast", "arguments": {"city": "Boise", "days": 3}}
TOOL_SCHEMA: dict[str, Any] = {"type": "object", "properties": {
    "name": {"type": "string", "enum": ["lookup_forecast", "lookup_timezone"]},
    "arguments": TOOL_ARGUMENTS,
}, "required": ["name", "arguments"], "additionalProperties": False}
TOOL_REQUEST = (
    'Choose a tool for a three-day weather forecast in Boise. Available tools: '
    'lookup_forecast(city: string, days: integer), lookup_timezone(city: string, days: integer). '
    'Output a JSON object with only "name" and "arguments".'
)

OCR_SIZE = (1400, 1000)
OCR_ROWS = (
    ("SKU", "Item", "Qty", "Total"),
    ("A173", "Cable", "4", "$36.00"),
    ("B248", "Bracket", "7", "$59.50"),
    ("C361", "Seal", "2", "$13.80"),
    ("D459", "Filter", "12", "$144.00"),
    ("E082", "Clamp", "9", "$40.50"),
)
OCR_REQUEST = (
    "Transcribe the full grid in the image as a Markdown table. Keep every column and row in order, "
    "including the header. Preserve exact characters and amounts. Output only the table."
)
VIDEO_SIZE = (224, 224)
VIDEO_FPS = 2.0
VIDEO_DURATION_CHOICES = (900, 1800)
VIDEO_QUESTIONS = (
    "At what video time does the red square first appear? Reply with just one MM:SS timestamp.",
    "At what video time does the blue circle first appear? Reply with just one MM:SS timestamp.",
)


def repo_prompts(tokenizer, prefix_tokens: int, lanes: int) -> tuple[list[int], list[list[int]]]:
    """Build one exact token prefix and lane-specific turns using the local chat template."""
    marker = "LOKAHI_REPOSITORY_FIXTURE_CONTENT"
    encoded = []
    for request in EDIT_REQUESTS[:lanes]:
        rendered = tokenizer.apply_chat_template(
            [{"role": "system", "content": "Repository contents follow.\n" + marker},
             {"role": "user", "content": request}],
            tokenize=False, add_generation_prompt=True,
        )
        before, after = rendered.split(marker)
        encoded.append((tokenizer.encode(before, add_special_tokens=False),
                        tokenizer.encode(after, add_special_tokens=False)))
    opening = encoded[0][0]
    if any(head != opening for head, _ in encoded):
        raise ValueError("chat template changed the shared repository prefix")
    remaining = prefix_tokens - len(opening)
    modules = "\n".join(
        f"# File: src/modules/worker_{i:05d}.py\n"
        f"def worker_{i:05d}(items):\n"
        f"    return [item + {i} for item in items if item >= {i % 71}]\n"
        for i in range(prefix_tokens // 12 + 1)
    )
    body = tokenizer.encode(modules, add_special_tokens=False)
    if remaining <= 0 or len(body) < remaining:
        raise ValueError("could not build the requested repository prefix")
    target = tokenizer.encode(f"\n# File: {EDIT_PATH}\n{EDIT_SOURCE}", add_special_tokens=False)
    return opening + body[:remaining], [target + suffix for _, suffix in encoded]


def edit_matches(text: str) -> bool:
    lines = [line.rstrip() for line in text.strip().splitlines()]
    if lines and lines[0] in ("```diff", "```patch", "```") and lines[-1] == "```":
        lines = lines[1:-1]
    while lines and lines[0].startswith(("diff --git ", "index ")):
        lines.pop(0)
    return lines == EDIT_EXPECTED.splitlines()


def replay_prompt_lookup(prompt: list[int], generated: list[int], max_draft: int = 4) -> dict[str, int]:
    """Score prompt-lookup proposals against greedy tokens without timing speculation."""
    stream = prompt + generated
    positions = {}
    for width in (3, 2, 1):
        occurrences = defaultdict(list)
        for index in range(1, len(stream) - width):
            occurrences[tuple(stream[index:index + width])].append(index)
        positions[width] = occurrences
    proposed = accepted = 0
    position = len(prompt) + 1  # Prefill already emitted the first token.
    while position < len(stream):
        limit = min(max_draft, len(stream) - position - 1)  # Reserve the target token.
        draft = []
        for width, occurrences in positions.items():
            matches = occurrences.get(tuple(stream[position - width:position]), [])
            previous = bisect_left(matches, position - width) - 1
            if previous >= 0 and limit:
                start = matches[previous] + width
                draft = stream[start:min(start + limit, position)]
                break
        matching = 0
        for candidate, reference in zip(draft, stream[position:]):
            if candidate != reference:
                break
            matching += 1
        proposed += len(draft)
        accepted += matching
        position += matching + 1
    return {"proposed": proposed, "accepted": accepted}


def ocr_image():
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", OCR_SIZE, "#fcfaf4")
    draw = ImageDraw.Draw(image)
    draw.text((95, 85), "WAREHOUSE PICK LIST", fill="#17263a", font=ImageFont.load_default(56))
    draw.text((95, 163), "Dispatch manifest 0431", fill="#314c62", font=ImageFont.load_default(34))
    font = ImageFont.load_default(42)
    columns = (95, 345, 705, 905, 1305)
    for index, row in enumerate(OCR_ROWS):
        top = 259 + index * 96
        draw.rectangle((columns[0], top, columns[-1], top + 96),
                       fill="#dae7ed" if index == 0 else "#ffffff", outline="#354957", width=2)
        for left, cell in zip(columns, row):
            draw.line((left, top, left, top + 96), fill="#354957", width=2)
            draw.text((left + 25, top + 25), cell, fill="#20282e", font=font)
    return image


def score_ocr(text: str) -> dict[str, Any]:
    rows = []
    for line in text.splitlines():
        if line.count("|") < 3:
            continue
        cells = tuple(cell.strip() for cell in line.strip().strip("|").split("|"))
        if all(re.fullmatch(r":?-{1,}:?", cell) for cell in cells):
            continue
        rows.append(cells)
    matched = sum(
        actual == expected
        for row, reference in zip(rows, OCR_ROWS)
        for actual, expected in zip(row, reference)
    )
    count = sum(map(len, OCR_ROWS))
    return {"matched_cells": matched, "expected_cells": count, "exact_table": tuple(rows) == OCR_ROWS}


def video_sample_indices(count: int, source_frame_count: int) -> list[int]:
    """Sample adjacent pairs on the original 2 fps timeline."""
    if count < 2 or count % 2 or source_frame_count < count:
        raise ValueError("the video fixture needs an even sample count within the source timeline")
    pairs = count // 2
    return [pair * source_frame_count // pairs + offset
            for pair in range(pairs) for offset in (0, 1)]


def video_frames(count: int, *, source_frame_count: int | None = None):
    """Return decoded RGB frames and the two event onset times in seconds."""
    import numpy as np
    from PIL import Image, ImageDraw

    source_count = count if source_frame_count is None else source_frame_count
    indices = range(count) if source_count == count else video_sample_indices(count, source_count)
    first, second = source_count // 4, 5 * source_count // 8
    frames = []
    for index in indices:
        image = Image.new("RGB", VIDEO_SIZE, "#243245")
        draw = ImageDraw.Draw(image)
        if first <= index < first + source_count // 8:
            draw.rectangle((45, 45, 178, 178), fill="#ff3636")
        elif second <= index < second + source_count // 8:
            draw.ellipse((45, 45, 178, 178), fill="#36a8ff")
        else:
            x = 10 + (3 * index) % 170
            draw.rectangle((x, 190, x + 24, 211), fill="#8390a1")
        frames.append(np.asarray(image))
    return np.stack(frames), (first / VIDEO_FPS, second / VIDEO_FPS)


def score_timestamp(text: str, expected: float) -> dict[str, Any]:
    match = re.fullmatch(r"\s*(\d{2}):([0-5]\d)\s*", text)
    seconds = 60 * int(match[1]) + int(match[2]) if match else None
    error = abs(seconds - expected) if seconds is not None else None
    return {"expected_seconds": expected, "parsed_seconds": seconds, "absolute_error_seconds": error,
            "within_one_second": error is not None and error <= 1.0}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()
