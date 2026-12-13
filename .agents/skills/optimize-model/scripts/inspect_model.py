#!/usr/bin/env python3
"""Read-only model & host pre-flight inspector for the `optimize-model` skill.

Accepts:
  - a local model snapshot directory (containing config.json),
  - a direct path to a config.json file, or
  - a Common Compute catalog model ID (resolved offline from commoncomputeai's
    MLXCatalogData.swift and GeneratedModelResourceProfiles.swift, plus any
    already-cached local snapshot under Strata / lokahi-ssd / HuggingFace Hub).

Never downloads anything and never accesses /Volumes/Tyler HDD.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

LOKAHI_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CC_ROOT = LOKAHI_ROOT.parent / "commoncomputeai"
DEFAULT_ENGINE = LOKAHI_ROOT / "native/engine/build/lokahi"
RESERVE_GIB = 40.0


def _disk_report() -> dict:
    usage = shutil.disk_usage(Path.home())
    free_gib = usage.free / (1024 ** 3)
    return {
        "free_bytes": usage.free,
        "free_gib": round(free_gib, 2),
        "reserve_gib": RESERVE_GIB,
        "ssd_reserve_ok": free_gib >= RESERVE_GIB,
    }


def _lookup_commoncompute_catalog(model_id: str, cc_root: Path) -> dict | None:
    catalog_swift = cc_root / "apps/provider/CommonCompute/Models/MLXCatalogData.swift"
    profiles_swift = cc_root / "apps/provider/CommonCompute/Models/GeneratedModelResourceProfiles.swift"
    lokahi_policy = cc_root / "apps/provider/CommonCompute/Execution/LokahiProviderPolicy.swift"
    resource_configs = cc_root / "packages/workloads/src/modelResourceConfigs.json"
    info: dict = {}
    if catalog_swift.is_file():
        pattern = re.compile(
            r'MLXCatalogEntry\(\s*id:\s*"' + re.escape(model_id) + r'"\s*,\s*repo:\s*"([^"]+)"'
            r'\s*,\s*revision:\s*"([0-9a-f]{40})"\s*,\s*kind:\s*\.([a-zA-Z]+)'
            r'\s*,\s*minMemoryGB:\s*(\d+)\s*,\s*weightsGB:\s*([0-9.]+)\s*\)'
        )
        m = pattern.search(catalog_swift.read_text())
        if m:
            info.update(
                model_id=model_id,
                repo=m.group(1),
                revision=m.group(2),
                kind=m.group(3),
                min_memory_gb=int(m.group(4)),
                weights_gb=float(m.group(5)),
            )
    if profiles_swift.is_file():
        p_pat = re.compile(
            r'"' + re.escape(model_id) + r'"\s*:\s*\.init\(\s*revision:\s*"([0-9a-f]{40})"'
            r'\s*,\s*minimumMemoryGB:\s*(\d+)\s*,\s*minimumGPUCores:\s*(\d+)'
            r'\s*,\s*weightsBytes:\s*(\d+)\s*,\s*kvBytesPerToken:\s*(\d+)'
            r'\s*,\s*vision:\s*(true|false)'
        )
        m = p_pat.search(profiles_swift.read_text())
        if m:
            info.update(
                model_id=model_id,
                revision=m.group(1),
                minimum_memory_gb=int(m.group(2)),
                minimum_gpu_cores=int(m.group(3)),
                weights_bytes=int(m.group(4)),
                kv_bytes_per_token=int(m.group(5)),
                vision=m.group(6) == "true",
            )
    if lokahi_policy.is_file():
        lp_text = lokahi_policy.read_text()
        info["in_commoncompute_lokahi_policy"] = f'modelID: "{model_id}"' in lp_text
    if resource_configs.is_file():
        rc_data = json.loads(resource_configs.read_text())
        if model_id in rc_data and isinstance(rc_data[model_id], dict):
            entry = rc_data[model_id]
            info.setdefault("repo", entry.get("repo"))
            info.setdefault("revision", entry.get("revision"))
            if isinstance(entry.get("config"), dict):
                info["pinned_config"] = entry["config"]
    return info or None


def _find_local_snapshots(model_id: str | None, repo: str | None, revision: str | None) -> list[str]:
    found: list[Path] = []
    home = Path.home()
    candidates: list[Path] = []
    if repo:
        slug = "models--" + repo.replace("/", "--")
        for hub_root in (
            home / ".cache/huggingface/hub",
            home / "Library/Application Support/Strata/models",
            home / "lokahi-ssd/models",
        ):
            snap_root = hub_root / slug / "snapshots"
            if revision and (snap_root / revision).is_dir():
                candidates.append(snap_root / revision)
            elif snap_root.is_dir():
                candidates.extend(sorted(p for p in snap_root.iterdir() if p.is_dir()))
            direct = hub_root / repo.split("/")[-1]
            if direct.is_dir():
                candidates.append(direct)
    if model_id:
        for root in (
            home / "Library/Application Support/Strata/models",
            home / "lokahi-ssd/models",
        ):
            if (root / model_id).is_dir():
                candidates.append(root / model_id)
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if str(resolved).startswith("/Volumes/Tyler HDD"):
            continue
        if resolved not in seen and (resolved / "config.json").is_file():
            seen.add(resolved)
            found.append(resolved)
    return [str(p) for p in found]


def _extract_traits(raw: dict) -> dict:
    text = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else raw
    vision = raw.get("vision_config") if isinstance(raw.get("vision_config"), dict) else None
    heads = text.get("num_attention_heads")
    kv_heads = text.get("num_key_value_heads", heads)
    hidden = text.get("hidden_size")
    head_dim = text.get("head_dim") or ((hidden // heads) if hidden and heads else None)
    rope = text.get("rope_scaling") or text.get("rope_parameters") or {}
    quant = raw.get("quantization") or raw.get("quantization_config") or text.get("quantization")
    experts = text.get("num_experts") or text.get("num_local_experts") or text.get("n_routed_experts") or 0
    has_gdn = bool(text.get("linear_num_value_heads")) or "linear_attention" in (text.get("layer_types") or ())
    has_mla = bool(text.get("kv_lora_rank"))

    from lokahi.lab.tune import relevant_fields

    return {
        "top_model_type": raw.get("model_type"),
        "text_model_type": text.get("model_type", raw.get("model_type")),
        "vision_model_type": vision.get("model_type") if vision else None,
        "has_vision": vision is not None,
        "vocab_size": text.get("vocab_size"),
        "hidden_size": hidden,
        "intermediate_size": text.get("intermediate_size"),
        "num_hidden_layers": text.get("num_hidden_layers"),
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "gqa_group_size": (heads // kv_heads) if (heads and kv_heads) else None,
        "head_dim": head_dim,
        "metal_head_dim_supported": head_dim in (64, 128, 256, 512) if head_dim else None,
        "partial_rotary_factor": rope.get("partial_rotary_factor", text.get("partial_rotary_factor", 1.0)),
        "rope_type": rope.get("rope_type") or rope.get("type") or "default",
        "sliding_window": text.get("sliding_window"),
        "num_experts": experts,
        "has_gated_deltanet": has_gdn,
        "has_mla": has_mla,
        "quantization": quant,
        "recommended_kv_cache": "auto" if (has_mla or vision is not None) else "paged-f16",
        "relevant_tuning_fields": relevant_fields(raw),
    }


def _probe_engine(engine: Path, snapshot_dir: Path) -> dict:
    if not engine.is_file():
        return {"built": False, "engine": str(engine)}
    probes = {}
    for backend in ("cpu", "metal"):
        proc = subprocess.run(
            [str(engine), "info", "--model", str(snapshot_dir), "--backend", backend],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode == 0:
            probes[backend] = {"supported": True, "info": json.loads(proc.stdout.strip().splitlines()[-1])}
        else:
            probes[backend] = {"supported": False, "error": proc.stderr.strip()}
    return {"built": True, "engine": str(engine), "backends": probes}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", help="local snapshot directory, config.json path, or Common Compute model ID")
    parser.add_argument("--engine", type=Path, default=DEFAULT_ENGINE, help="path to built lokahi CLI binary")
    parser.add_argument("--cc-root", type=Path, default=DEFAULT_CC_ROOT, help="path to commoncomputeai checkout")
    args = parser.parse_args()

    from lokahi.lab.system import system_info

    report: dict = {
        "hardware": system_info(),
        "disk": _disk_report(),
    }

    target_path = Path(args.target).expanduser()
    if str(target_path).startswith("/Volumes/Tyler HDD") and not str(target_path).startswith("/Volumes/Tyler HDD 6TB"):
        raise SystemExit("refusing to access failed /Volumes/Tyler HDD path")

    snapshot_dir: Path | None = None
    config_path: Path | None = None
    if target_path.is_dir() and (target_path / "config.json").is_file():
        snapshot_dir = target_path.resolve()
        config_path = snapshot_dir / "config.json"
    elif target_path.is_file() and target_path.name.endswith(".json"):
        config_path = target_path.resolve()
    else:
        catalog = _lookup_commoncompute_catalog(args.target, args.cc_root)
        report["commoncompute_catalog"] = catalog
        local = _find_local_snapshots(
            args.target,
            catalog.get("repo") if catalog else None,
            catalog.get("revision") if catalog else None,
        )
        report["local_snapshots"] = local
        if local:
            snapshot_dir = Path(local[0])
            config_path = snapshot_dir / "config.json"

    if config_path is not None:
        raw_cfg = json.loads(config_path.read_text())
        report["config_path"] = str(config_path)
        report["traits"] = _extract_traits(raw_cfg)
    elif isinstance(report.get("commoncompute_catalog"), dict) and isinstance(
        report["commoncompute_catalog"].get("pinned_config"), dict
    ):
        report["traits"] = _extract_traits(report["commoncompute_catalog"]["pinned_config"])
    if snapshot_dir is not None:
        shards = sorted(p.name for p in snapshot_dir.glob("*.safetensors"))
        report["snapshot_dir"] = str(snapshot_dir)
        report["safetensors_shards"] = len(shards)
        report["has_tokenizer_json"] = (snapshot_dir / "tokenizer.json").is_file()
        if shards:
            report["engine_probe"] = _probe_engine(args.engine, snapshot_dir)

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
