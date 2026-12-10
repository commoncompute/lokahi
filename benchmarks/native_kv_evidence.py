"""Read cache identity, packed coverage and allocation from saved native generations."""

from benchmarks.benchmark_native_retrieval import PAGE_LAYOUTS, TURBOQUANT_MODES, confirm_page_layout, layout_for_mode


def count_packed_positions(bounds, positions):
    if bounds is None or positions is None:
        return None
    begin, end = bounds
    return sum(begin <= position < end for position in positions)


def generation_cache_evidence(manifest, row, raw, prompt_length):
    mode = row["mode"]
    if "kv_cache" in raw and raw["kv_cache"] != mode:
        raise ValueError("decoder cache mode differs from the scored row")
    layout = layout_for_mode(mode, manifest.get("kv_page_layout", "standard"))
    if layout not in PAGE_LAYOUTS or row.get("kv_page_layout", "standard") != layout:
        raise ValueError("row page layout differs from manifest")
    confirm_page_layout(raw, layout)
    if "kv_center_keys" in manifest:
        centered = mode in TURBOQUANT_MODES and manifest["kv_center_keys"]
        if row.get("kv_center_keys") is not centered:
            raise ValueError("row key centering differs from manifest")

    memory = raw.get("paged_kv_memory", {})
    if not isinstance(memory, dict):
        raise ValueError("invalid native paged KV memory report")
    counters = ("fp16_equivalent_bytes", "resident_page_allocation_bytes", "private_row_allocation_bytes",
                "spilled_payload_bytes")
    for key in (*counters, "resident_code_bytes", "resident_key_center_bytes", "resident_value_correction_bytes"):
        if key in memory and (type(memory[key]) is not int or memory[key] < 0):
            raise ValueError(f"invalid native sequence KV counter {key}")
    if (mode in TURBOQUANT_MODES and layout == "standard" and "kv_center_keys" in row
            and memory.get("resident_code_bytes", 0) > 0 and "resident_key_center_bytes" in memory):
        if (memory["resident_key_center_bytes"] > 0) is not row["kv_center_keys"]:
            raise ValueError("resident packed key centers differ from the scored row")
    if layout == "channel-keys-corrected-values" and memory.get("resident_code_bytes", 0) > 0:
        if not memory.get("resident_value_correction_bytes", 0):
            raise ValueError("resident packed codes lack the requested value corrections")
    bounds = raw.get("last_prefill_packed_token_range")
    if bounds is not None:
        if (not isinstance(bounds, list) or len(bounds) != 2 or any(type(i) is not int for i in bounds)
                or not 0 <= bounds[0] <= bounds[1] <= prompt_length):
            raise ValueError("invalid packed token range at the final prompt query")
        if bounds != [0, 0]:
            if mode not in TURBOQUANT_MODES or bounds[0] != 4 or bounds[1] == 4 or (bounds[1] - 4) % 64:
                raise ValueError("range does not describe complete packed pages after the FP16 sink")
            if memory.get("resident_code_bytes") == 0 and memory.get("spilled_payload_bytes") == 0:
                raise ValueError("range reports packed tokens without stored codes")
    elif mode not in TURBOQUANT_MODES:
        bounds = [0, 0]

    ratio = None
    if all(key in memory for key in counters):
        logical, pages, private, spilled = (memory[key] for key in counters)
        if logical and not spilled and pages + private:
            ratio = logical / (pages + private)
    return {"reported_kv_cache": raw.get("kv_cache"), "last_prefill_packed_token_range": bounds,
            "sequence_kv_allocation_ratio_after_generation": ratio}
