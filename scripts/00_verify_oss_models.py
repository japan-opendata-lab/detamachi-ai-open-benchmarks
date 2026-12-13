"""
ローカル Ollama モデルのライセンス実検品および OSS モデル台帳生成スクリプト。

目的:
  - ~/.ollama/models/manifests 配下の全モデル定義と license blob を実測検査する。
  - OSI承認ライセンス (Apache-2.0 / MIT) のモデルのみを検証対象 (eligible=True) として採択し、
    Gemma Terms of Use 等の独自規約モデルは明示的に除外記録 (eligible=False) とする。
  - GPU情報とモデル重みの sha256 ダイジェストを記録した oss_model_registry.json を出力する。
"""

import glob
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parents[1]
PROTOCOL_DIR = BASE_DIR / "protocol"
REGISTRY_PATH = PROTOCOL_DIR / "oss_model_registry.json"

APPROVED_SPDX = {"Apache-2.0", "MIT"}


def detect_license(license_text: str) -> str:
    """ライセンス blob 原文から SPDX 識別子または除外区分を判定する。"""
    if not license_text:
        return "MISSING-Excluded"
    head = " ".join(license_text[:1000].split())
    if "Apache License" in head and ("2.0" in head or "Version 2.0" in head):
        return "Apache-2.0"
    if "MIT License" in head or "Permission is hereby granted, free of charge" in head:
        return "MIT"
    if "Gemma Terms of Use" in head:
        return "Gemma-Terms-Excluded"
    return "OTHER-Excluded"


def parse_param_b(tag_str: str) -> float:
    """モデル名タグから概算パラメータ数（Billion）を抽出する（並び順用）。"""
    m = re.search(r"(\d+(?:\.\d+)?)b", tag_str.lower())
    if m:
        return float(m.group(1))
    if "phi4" in tag_str.lower():
        return 14.0
    return 99.0


def get_gpu_info() -> Dict[str, Any]:
    """nvidia-smi からローカル GPU ハードウェア情報を取得する。"""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "gpu_name": parts[0] if len(parts) > 0 else "unknown",
            "vram_total_str": parts[1] if len(parts) > 1 else "unknown",
            "driver_version": parts[2] if len(parts) > 2 else "unknown",
        }
    except Exception as exc:
        return {"error": str(exc)}


def get_ollama_version() -> str:
    """ローカル Ollama CLI のバージョン文字列を取得する。"""
    exe = os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe")
    cmd = [exe if os.path.exists(exe) else "ollama", "--version"]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=5)
        return out.strip()
    except Exception as exc:
        return f"unknown ({exc})"


def scan_ollama_manifests() -> List[Dict[str, Any]]:
    """ローカル ~/.ollama/models/manifests を走査してモデル一覧とライセンス実測値を収集する。"""
    base = Path.home() / ".ollama" / "models"
    manifests_root = base / "manifests"
    blobs_root = base / "blobs"

    records: List[Dict[str, Any]] = []
    for mf_str in sorted(glob.glob(str(manifests_root / "**" / "*"), recursive=True)):
        mf = Path(mf_str)
        if not mf.is_file():
            continue

        rel_parts = mf.relative_to(manifests_root).parts
        # registry.ollama.ai / library / <name> / <tag>
        if len(rel_parts) >= 2:
            model_repo = rel_parts[-2]
            model_tag = rel_parts[-1]
            ollama_name = f"{model_repo}:{model_tag}"
        else:
            ollama_name = "/".join(rel_parts)

        with mf.open("r", encoding="utf-8") as f:
            manifest_json = json.load(f)

        model_digest = ""
        model_size_bytes = 0
        license_text = ""
        license_digest = ""

        for layer in manifest_json.get("layers", []):
            mt = layer.get("mediaType", "")
            if mt == "application/vnd.ollama.image.model":
                model_digest = layer.get("digest", "")
                model_size_bytes = int(layer.get("size", 0))
            elif mt == "application/vnd.ollama.image.license":
                license_digest = layer.get("digest", "")
                blob_path = blobs_root / license_digest.replace(":", "-")
                if blob_path.exists():
                    license_text = blob_path.read_text(encoding="utf-8", errors="replace")

        spdx = detect_license(license_text)
        eligible = spdx in APPROVED_SPDX
        snippet = " ".join(license_text.split())[:160] if license_text else "NONE"

        records.append(
            {
                "ollama_name": ollama_name,
                "param_b_approx": parse_param_b(ollama_name),
                "model_size_bytes": model_size_bytes,
                "model_size_gb": round(model_size_bytes / 1e9, 2),
                "model_digest_sha256": model_digest,
                "license_digest_sha256": license_digest,
                "license_spdx": spdx,
                "eligible": eligible,
                "exclusion_reason": ""
                if eligible
                else f"Non-OSI or unverified license ({spdx})",
                "license_excerpt": snippet,
                "manifest_rel_path": str(mf.relative_to(manifests_root)).replace("\\", "/"),
            }
        )

    records.sort(key=lambda r: (not r["eligible"], r["model_size_bytes"], r["ollama_name"]))
    return records


def main() -> None:
    PROTOCOL_DIR.mkdir(parents=True, exist_ok=True)
    records = scan_ollama_manifests()
    eligible_models = [r for r in records if r["eligible"]]
    excluded_models = [r for r in records if not r["eligible"]]

    # 厳格アサーション：OSI承認ライセンス (Apache-2.0 / MIT) の7モデルであることを検証
    assert len(eligible_models) == 7, (
        f"Expected 7 eligible OSI models, got {len(eligible_models)}: "
        f"{[m['ollama_name'] for m in eligible_models]}"
    )
    for m in eligible_models:
        assert m["license_spdx"] in APPROVED_SPDX, f"Unapproved license in eligible: {m}"

    payload = {
        "schema_version": "1.0.0",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": "OSI-approved open source models only (Apache-2.0 or MIT); Gemma Terms of Use and proprietary/cloud APIs strictly excluded.",
        "hardware": get_gpu_info(),
        "ollama_version": get_ollama_version(),
        "eligible_count": len(eligible_models),
        "excluded_count": len(excluded_models),
        "eligible_models": eligible_models,
        "excluded_models": excluded_models,
    }

    REGISTRY_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Verified OSS Model Registry -> {REGISTRY_PATH}")
    print(f"     GPU: {payload['hardware']}")
    print(f"     Ollama: {payload['ollama_version']}")
    print(f"     Eligible ({len(eligible_models)}):")
    for m in eligible_models:
        print(f"       - {m['ollama_name']:20s} | {m['license_spdx']:10s} | {m['model_size_gb']:.2f} GB | {m['model_digest_sha256'][:19]}")
    print(f"     Excluded ({len(excluded_models)}):")
    for m in excluded_models:
        print(f"       - {m['ollama_name']:20s} | {m['license_spdx']}")


if __name__ == "__main__":
    main()
