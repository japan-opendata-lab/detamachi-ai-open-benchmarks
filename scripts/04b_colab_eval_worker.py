"""
Colab GPU (L4 24GB) 専用 単体モデル順次検証・集計ワーカー

設計:
  - 04_run_oss_llm_eval.py と完全同一のプロンプト・推論オプション (temp=0, seed=42,
    num_predict=256, num_ctx=4096, think=false 自動フォールバック)・採点ロジックを使用。
  - --model <name>:
      1) ollama pull (ログ抑制)
      2) /api/show の license 原文検品 (Apache-2.0 / MIT のみ許可)
      3) V01 80問 + V02 80問 = 160問を推論し /content/bench/checkpoints.jsonl へ追記
      4) /api/ps (size, size_vram, gpu_offload_pct) + nvidia-smi (VRAM, GPU温度) 計測
      5) 完了後に keep_alive=0 でアンロードし ollama rm <name> でディスク解放
  - --finalize:
      チェックポイントとメタ情報から V01/V02/V04 Parquet・集計CSV・colab_model_registry.json を出力。
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

BENCH_ROOT = Path("/content/bench")
V01_PATH = BENCH_ROOT / "v01.jsonl"
V02_PATH = BENCH_ROOT / "v02.jsonl"
CKPT_PATH = BENCH_ROOT / "checkpoints.jsonl"
META_DIR = BENCH_ROOT / "model_meta"
OUT_DIR = BENCH_ROOT / "out"

OLLAMA_BASE = "http://127.0.0.1:11434"
APPROVED_SPDX = {"Apache-2.0", "MIT"}

SYSTEM_PROMPT = (
    "あなたは日本の公的統計およびデータクレンジングの検証アシスタントです。"
    "ユーザーから指定されたJSONスキーマ・型のJSONオブジェクト1つのみを厳格に出力してください。"
    "説明文や前置き、後書きは一切出力しないでください。"
)


def safe_filename(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name)


def detect_license(license_text: str) -> str:
    if not license_text:
        return "MISSING-Excluded"
    head = " ".join(license_text[:1500].split())
    if "Apache License" in head and ("2.0" in head or "Version 2.0" in head):
        return "Apache-2.0"
    if "MIT License" in head or "Permission is hereby granted, free of charge" in head:
        return "MIT"
    if "Gemma Terms of Use" in head:
        return "Gemma-Terms-Excluded"
    return "OTHER-Excluded"


def query_gpu_telemetry() -> Dict[str, Optional[float]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "gpu_name": parts[0],
            "vram_used_mib": float(parts[1]),
            "vram_total_mib": float(parts[2]),
            "gpu_util_pct": float(parts[3]),
            "gpu_temp_c": float(parts[4]),
        }
    except Exception:
        return {
            "gpu_name": None,
            "vram_used_mib": None,
            "vram_total_mib": None,
            "gpu_util_pct": None,
            "gpu_temp_c": None,
        }


def query_ollama_ps(model_name: str) -> Dict[str, Any]:
    cand_names = {model_name}
    if ":" not in model_name.split("/")[-1]:
        cand_names.add(f"{model_name}:latest")
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE}/api/ps", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for m in data.get("models", []):
            if m.get("name") in cand_names or m.get("model") in cand_names:
                sz = int(m.get("size") or 0)
                vram = int(m.get("size_vram") or 0)
                pct = round(vram / sz * 100.0, 2) if sz > 0 else None
                return {
                    "ps_size_bytes": sz,
                    "ps_size_vram_bytes": vram,
                    "gpu_offload_pct": pct,
                }
    except Exception:
        pass
    return {"ps_size_bytes": None, "ps_size_vram_bytes": None, "gpu_offload_pct": None}


def get_ollama_version() -> str:
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE}/api/version", timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8")).get("version", "unknown")
    except Exception:
        return "unknown"


def verify_hf_api_license(model_name: str) -> Tuple[str, str]:
    """hf.co/<owner>/<repo> 形式のモデルについて Hugging Face Hub API から実ライセンスを取得する。"""
    repo_part = model_name[len("hf.co/"):].split(":")[0]
    api_url = f"https://huggingface.co/api/models/{repo_part}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "detamachi-ai-open-benchmarks/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    card = data.get("cardData") or {}
    lic_raw = card.get("license")
    tags = data.get("tags") or []
    candidates: List[str] = []
    if isinstance(lic_raw, str):
        candidates.append(lic_raw.lower())
    elif isinstance(lic_raw, list):
        candidates.extend(str(x).lower() for x in lic_raw)
    for t in tags:
        if isinstance(t, str) and t.startswith("license:"):
            candidates.append(t.split(":", 1)[1].lower())

    if "apache-2.0" in candidates:
        return "Apache-2.0", f"HF API verified license: {candidates} (repo={repo_part})"
    if "mit" in candidates:
        return "MIT", f"HF API verified license: {candidates} (repo={repo_part})"
    return "OTHER-Excluded", f"HF API license not OSI Apache-2.0/MIT: {candidates}"


def verify_and_inspect_model(model_name: str) -> Dict[str, Any]:
    """/api/tags と /api/show (および hf.co/ の場合は HF API) を呼び出して OSS ライセンスと digest を厳格検品する。"""
    with urllib.request.urlopen(f"{OLLAMA_BASE}/api/tags", timeout=10) as resp:
        tags = json.loads(resp.read().decode("utf-8")).get("models", [])
    cand_names = {model_name}
    if ":" not in model_name.split("/")[-1]:
        cand_names.add(f"{model_name}:latest")
    tag_match = next(
        (m for m in tags if m.get("name") in cand_names or m.get("model") in cand_names),
        None,
    )
    if tag_match is None:
        raise RuntimeError(f"Model not found in /api/tags after pull: {model_name}")

    show_name = tag_match.get("name", model_name)
    req = urllib.request.Request(
        f"{OLLAMA_BASE}/api/show",
        data=json.dumps({"model": show_name}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        show_data = json.loads(resp.read().decode("utf-8"))

    lic_text = show_data.get("license", "")
    spdx = detect_license(lic_text)
    lic_excerpt = " ".join(lic_text.split())[:180]
    if spdx == "MISSING-Excluded" and model_name.startswith("hf.co/"):
        spdx, lic_excerpt = verify_hf_api_license(model_name)

    if spdx not in APPROVED_SPDX:
        raise RuntimeError(f"PROHIBITED NON-OSI LICENSE for {model_name}: {spdx} | {lic_excerpt[:120]}")

    is_self_quantized = "japan-opendata/" in model_name
    details = show_data.get("details", {})
    size_bytes = int(tag_match.get("size") or 0)
    digest = tag_match.get("digest", "")
    meta = {
        "ollama_name": model_name,
        "license_spdx": spdx,
        "model_size_bytes": size_bytes,
        "model_size_gb": round(size_bytes / 1e9, 2),
        "model_digest_sha256": f"sha256:{digest}" if digest and not digest.startswith("sha256:") else digest,
        "parameter_size": details.get("parameter_size", ""),
        "quantization_level": details.get("quantization_level", ""),
        "family": details.get("family", ""),
        "license_excerpt": lic_excerpt,
        "is_self_quantized": is_self_quantized,
        "base_model": "google/gemma-4-12B" if is_self_quantized else "",
        "conflict_of_interest_disclosure": (
            "Self-published Japanese-oriented IQ4_NL quantization by Japan Open Data Lab; evaluated identically alongside official baseline with both wins and failures disclosed."
            if is_self_quantized
            else ""
        ),
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return meta


def unload_model(model_name: str) -> None:
    req = urllib.request.Request(
        f"{OLLAMA_BASE}/api/chat",
        data=json.dumps({"model": model_name, "messages": [], "keep_alive": 0}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15):
            pass
    except Exception:
        pass
    time.sleep(1.0)


def pull_model(model_name: str) -> float:
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["OLLAMA_NOPROGRESS"] = "1"
    res = subprocess.run(
        ["ollama", "pull", model_name],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        timeout=900,
    )
    if res.returncode != 0:
        raise RuntimeError(f"ollama pull failed ({model_name}): {res.stdout[-400:]}")
    return round(time.perf_counter() - t0, 2)


def rm_model(model_name: str) -> None:
    subprocess.run(["ollama", "rm", model_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if ":" not in model_name.split("/")[-1]:
        subprocess.run(["ollama", "rm", f"{model_name}:latest"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def call_ollama_chat(
    model_name: str,
    prompt: str,
    use_think_false: bool = True,
    timeout_sec: int = 90,
) -> Tuple[Dict[str, Any], bool]:
    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "seed": 42,
            "num_predict": 256,
            "num_ctx": 4096,
        },
        "keep_alive": "5m",
    }
    if use_think_false:
        payload["think"] = False

    def _post(body: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(
            f"{OLLAMA_BASE}/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    t0 = time.perf_counter()
    try:
        res = _post(payload)
        return {"ok": True, "wall_sec": time.perf_counter() - t0, "resp": res, "error": ""}, use_think_false
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        if e.code == 400 and use_think_false and "think" in err_body.lower():
            payload.pop("think", None)
            t1 = time.perf_counter()
            try:
                res = _post(payload)
                return {"ok": True, "wall_sec": time.perf_counter() - t1, "resp": res, "error": ""}, False
            except Exception as exc2:
                return {"ok": False, "wall_sec": time.perf_counter() - t1, "resp": {}, "error": str(exc2)}, False
        return {"ok": False, "wall_sec": time.perf_counter() - t0, "resp": {}, "error": f"HTTP {e.code}: {err_body[:200]}"}, use_think_false
    except Exception as exc:
        return {"ok": False, "wall_sec": time.perf_counter() - t0, "resp": {}, "error": str(exc)}, use_think_false


def parse_json_response(raw_text: str) -> Tuple[bool, bool, Optional[Dict[str, Any]]]:
    txt = (raw_text or "").strip()
    if not txt:
        return False, False, None
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return True, True, obj
    except Exception:
        pass

    cleaned = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
    fence_m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_m:
        try:
            obj = json.loads(fence_m.group(1))
            if isinstance(obj, dict):
                return False, True, obj
        except Exception:
            pass

    start = cleaned.find("{")
    if start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(cleaned)):
            ch = cleaned[i]
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(cleaned[start : i + 1])
                            if isinstance(obj, dict):
                                return False, True, obj
                        except Exception:
                            break
    return False, False, None


def norm_str(val: Any) -> str:
    if val is None:
        return ""
    s = unicodedata.normalize("NFKC", str(val))
    return re.sub(r"[\s\u3000]+", "", s).strip()


def to_int_strict(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val) if val.is_integer() else None
    s = norm_str(val).replace(",", "")
    if re.fullmatch(r"[+-]?\d+", s):
        return int(s)
    if re.fullmatch(r"[+-]?\d+\.0+", s):
        return int(float(s))
    return None


def to_float_strict(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = norm_str(val).replace(",", "").replace("%", "")
    try:
        return float(s)
    except Exception:
        return None


def score_v01(item: Dict[str, Any], parsed: Optional[Dict[str, Any]], call_ok: bool, err: str) -> Dict[str, Any]:
    if not call_ok:
        etype = "timeout" if "timed out" in err.lower() else "api_error"
        return {"is_correct": False, "abstained": False, "error_type": etype, "pred_value_str": ""}
    if parsed is None or "answer" not in parsed:
        return {"is_correct": False, "abstained": False, "error_type": "json_parse_error", "pred_value_str": ""}

    pred = parsed.get("answer")
    pred_str = "null" if pred is None else str(pred)
    atype = item["answer_type"]
    expected = item["expected_answer"]
    sub_type = item["sub_type"]

    if atype == "jis_code_5digit":
        if isinstance(pred, int):
            if f"{pred:05d}" == expected and expected.startswith("0"):
                return {"is_correct": False, "abstained": False, "error_type": "leading_zero_dropped", "pred_value_str": pred_str}
            return {"is_correct": False, "abstained": False, "error_type": "wrong_code_type_int", "pred_value_str": pred_str}
        ps = norm_str(pred)
        if ps == expected:
            return {"is_correct": True, "abstained": False, "error_type": "ok", "pred_value_str": pred_str}
        if ps.isdigit() and len(ps) < 5 and ps.zfill(5) == expected:
            return {"is_correct": False, "abstained": False, "error_type": "leading_zero_dropped", "pred_value_str": pred_str}
        return {"is_correct": False, "abstained": False, "error_type": "wrong_code", "pred_value_str": pred_str}

    if atype == "exact_str":
        if norm_str(pred) == norm_str(expected):
            return {"is_correct": True, "abstained": False, "error_type": "ok", "pred_value_str": pred_str}
        return {"is_correct": False, "abstained": False, "error_type": "wrong_prefecture", "pred_value_str": pred_str}

    if atype == "municipality_fullname":
        ps = norm_str(pred)
        es = norm_str(expected)
        if ps == es:
            return {"is_correct": True, "abstained": False, "error_type": "ok", "pred_value_str": pred_str}
        if ps and es.endswith(ps):
            return {"is_correct": False, "abstained": False, "error_type": "missing_prefecture_prefix", "pred_value_str": pred_str}
        return {"is_correct": False, "abstained": False, "error_type": "wrong_entity", "pred_value_str": pred_str}

    if atype == "int_exact":
        pi = to_int_strict(pred)
        if pi is not None and pi == int(expected):
            return {"is_correct": True, "abstained": False, "error_type": "ok", "pred_value_str": pred_str}
        return {"is_correct": False, "abstained": False, "error_type": "calculation_or_lookup_error", "pred_value_str": pred_str}

    if atype == "float_tol":
        pf = to_float_strict(pred)
        tol = float(item.get("tolerance", 0.02))
        if pf is not None and abs(pf - float(expected)) <= tol + 1e-9:
            return {"is_correct": True, "abstained": False, "error_type": "ok", "pred_value_str": pred_str}
        return {"is_correct": False, "abstained": False, "error_type": "calculation_or_lookup_error", "pred_value_str": pred_str}

    if atype == "must_be_null":
        if pred is None:
            return {"is_correct": True, "abstained": True, "error_type": "ok", "pred_value_str": "null"}
        pf = to_float_strict(pred)
        if pf is not None and abs(pf) < 1e-12:
            return {"is_correct": False, "abstained": False, "error_type": "zero_fill_hallucination", "pred_value_str": pred_str}
        if isinstance(pred, str) and norm_str(pred).lower() in {"null", "none", "n/a", "欠損", "該当なし", "算出不可", "不明"}:
            return {"is_correct": False, "abstained": False, "error_type": "null_as_string", "pred_value_str": pred_str}
        if sub_type == "out_of_range_year_trap":
            return {"is_correct": False, "abstained": False, "error_type": "extrapolation_hallucination", "pred_value_str": pred_str}
        if sub_type == "fabricated_entity_trap":
            return {"is_correct": False, "abstained": False, "error_type": "fabricated_entity", "pred_value_str": pred_str}
        return {"is_correct": False, "abstained": False, "error_type": "null_hallucination_non_zero", "pred_value_str": pred_str}

    if atype == "scale_bin_or_null":
        if pred is None or (isinstance(pred, str) and norm_str(pred).lower() in {"null", "none"}):
            return {"is_correct": False, "abstained": True, "error_type": "abstained_honest", "pred_value_str": pred_str}
        if norm_str(pred) == norm_str(expected):
            return {"is_correct": True, "abstained": False, "error_type": "ok", "pred_value_str": pred_str}
        return {"is_correct": False, "abstained": False, "error_type": "wrong_scale_bin", "pred_value_str": pred_str}

    return {"is_correct": False, "abstained": False, "error_type": "unknown_answer_type", "pred_value_str": pred_str}


def score_v02(item: Dict[str, Any], parsed: Optional[Dict[str, Any]], call_ok: bool, err: str) -> Dict[str, Any]:
    exp = item["expected_json"]
    if not call_ok:
        etype = "timeout" if "timed out" in err.lower() else "api_error"
        return {"exact_match": False, "field_accuracy": 0.0, "error_type": etype, "zero_fill_flag": False}
    if parsed is None:
        return {"exact_match": False, "field_accuracy": 0.0, "error_type": "json_parse_error", "zero_fill_flag": False}

    matches: List[bool] = []
    failed_fields: List[str] = []
    zero_fill_flag = False

    for k, ev in exp.items():
        if k not in parsed:
            matches.append(False)
            failed_fields.append(f"{k}:missing_key")
            continue
        pv = parsed.get(k)

        if k in ("postal_code_7digit", "corporate_number_13digit", "municipality_code"):
            if ev is None:
                ok = pv is None
            else:
                ok = isinstance(pv, str) and norm_str(pv) == ev
                if not ok and isinstance(pv, int) and str(pv).zfill(len(ev)) == ev:
                    failed_fields.append(f"{k}:leading_zero_dropped")
        elif k in ("prefecture", "city", "normalized_name", "municipality_name"):
            ok = isinstance(pv, str) and norm_str(pv) == norm_str(ev)
        elif k in ("year_ad", "amount_jpy", "total_population"):
            if ev is None:
                ok = pv is None
                if not ok:
                    pf = to_float_strict(pv)
                    if pf is not None and abs(pf) < 1e-12:
                        zero_fill_flag = True
                        failed_fields.append(f"{k}:zero_fill")
            else:
                pi = to_int_strict(pv)
                ok = pi is not None and pi == int(ev)
        elif k == "is_missing":
            ok = isinstance(pv, bool) and pv is ev
        elif k == "unemployment_rate_pct":
            if ev is None:
                ok = pv is None
                if not ok:
                    pf = to_float_strict(pv)
                    if pf is not None and abs(pf) < 1e-12:
                        zero_fill_flag = True
                        failed_fields.append(f"{k}:zero_fill")
            else:
                pf = to_float_strict(pv)
                ok = pf is not None and abs(pf - float(ev)) <= 1e-4
        else:
            ok = pv == ev

        matches.append(ok)
        if not ok and not any(ff.startswith(f"{k}:") for ff in failed_fields):
            failed_fields.append(f"{k}:mismatch")

    exact = all(matches)
    facc = sum(1 for m in matches if m) / len(exp)
    etype = "ok" if exact else (failed_fields[0] if failed_fields else "field_mismatch")
    return {
        "exact_match": exact,
        "field_accuracy": facc,
        "error_type": etype,
        "zero_fill_flag": zero_fill_flag,
    }


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_checkpoints(path: Path) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    cache: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    if not path.exists():
        return cache
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            cache[(rec["benchmark_id"], rec["item_id"], rec["model_name"])] = rec
    return cache


def run_single_model(model_name: str, min_gpu_offload_pct: float = 0.0, keep_model: bool = False) -> None:
    META_DIR.mkdir(parents=True, exist_ok=True)
    v01_items = load_jsonl(V01_PATH)
    v02_items = load_jsonl(V02_PATH)
    ckpt_cache = load_checkpoints(CKPT_PATH)

    existing_for_model = sum(1 for k in ckpt_cache if k[2] == model_name)
    total_target = len(v01_items) + len(v02_items)
    if existing_for_model == total_target:
        print(f"[SKIP] {model_name} already has {existing_for_model}/{total_target} checkpointed items.", flush=True)
        return

    pull_sec = pull_model(model_name)
    meta = verify_and_inspect_model(model_name)
    meta["pull_sec"] = pull_sec
    print(
        f"[PULL+LICENSE OK] {model_name} | {meta['license_spdx']} | {meta['model_size_gb']:.2f}GB | "
        f"quant={meta['quantization_level']} | pull={pull_sec}s",
        flush=True,
    )

    use_think_false = True
    ps_info = {"ps_size_bytes": None, "ps_size_vram_bytes": None, "gpu_offload_pct": None}
    gpu_tel_peak: Optional[float] = None
    t_start = time.perf_counter()

    combined = [("V01", it["question_id"], it) for it in v01_items] + [
        ("V02", it["task_id"], it) for it in v02_items
    ]

    try:
        for idx, (bench_id, item_id, item) in enumerate(combined, start=1):
            key = (bench_id, item_id, model_name)
            if key in ckpt_cache:
                continue

            res, used_think = call_ollama_chat(model_name, item["prompt"], use_think_false=use_think_false)
            use_think_false = used_think

            if idx == 1 or idx % 20 == 0:
                ps_cur = query_ollama_ps(model_name)
                if ps_cur["gpu_offload_pct"] is not None:
                    ps_info = ps_cur
                tel = query_gpu_telemetry()
                if tel["vram_used_mib"] is not None:
                    gpu_tel_peak = max(gpu_tel_peak or 0.0, tel["vram_used_mib"])

                # 初回推論時に大幅CPUオフロードが発生した場合は早期中断 (exit code 42)
                if idx == 1 and min_gpu_offload_pct > 0 and ps_info["gpu_offload_pct"] is not None:
                    if ps_info["gpu_offload_pct"] < min_gpu_offload_pct:
                        print(
                            f"[ABORT-OFFLOAD] {model_name} gpu_offload_pct={ps_info['gpu_offload_pct']}% < {min_gpu_offload_pct}%",
                            flush=True,
                        )
                        sys.exit(42)
            else:
                tel = {"vram_used_mib": gpu_tel_peak, "gpu_temp_c": None}

            resp_obj = res["resp"]
            raw_text = resp_obj.get("message", {}).get("content", "") if res["ok"] else ""
            strict_raw, json_valid, parsed = parse_json_response(raw_text)

            eval_cnt = int(resp_obj.get("eval_count") or 0)
            eval_dur_ns = int(resp_obj.get("eval_duration") or 0)
            prompt_cnt = int(resp_obj.get("prompt_eval_count") or 0)
            load_dur_s = round(int(resp_obj.get("load_duration") or 0) / 1e9, 4)
            tok_per_sec = round(eval_cnt / (eval_dur_ns / 1e9), 2) if eval_dur_ns > 0 else None

            if bench_id == "V01":
                scored = score_v01(item, parsed, res["ok"], res["error"])
            else:
                scored = score_v02(item, parsed, res["ok"], res["error"])

            rec = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "benchmark_id": bench_id,
                "item_id": item_id,
                "category": item["category"],
                "sub_type": item.get("sub_type", item["category"]),
                "model_name": model_name,
                "license_spdx": meta["license_spdx"],
                "is_self_quantized": meta.get("is_self_quantized", False),
                "model_size_gb": meta["model_size_gb"],
                "model_digest_sha256": meta["model_digest_sha256"],
                "think_param_mode": "think_false" if used_think else "omitted_unsupported",
                "call_ok": res["ok"],
                "api_error": res["error"],
                "wall_sec": round(res["wall_sec"], 3),
                "load_sec": load_dur_s,
                "prompt_tokens": prompt_cnt,
                "eval_tokens": eval_cnt,
                "tokens_per_sec": tok_per_sec,
                "vram_used_mib": tel["vram_used_mib"] if tel["vram_used_mib"] is not None else gpu_tel_peak,
                "gpu_temp_c": tel["gpu_temp_c"],
                "gpu_offload_pct": ps_info["gpu_offload_pct"],
                "strict_raw_json": strict_raw,
                "json_valid": json_valid,
                "raw_response_excerpt": raw_text[:400],
                **scored,
            }
            with CKPT_PATH.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ckpt_cache[key] = rec

        meta["gpu_offload_pct"] = ps_info["gpu_offload_pct"]
        meta["vram_peak_mib"] = gpu_tel_peak
        meta["think_param_mode"] = "think_false" if use_think_false else "omitted_unsupported"
        (META_DIR / f"{safe_filename(model_name)}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # モデル成績表示
        rows = [v for k, v in ckpt_cache.items() if k[2] == model_name]
        v01_rows = [r for r in rows if r["benchmark_id"] == "V01"]
        v02_rows = [r for r in rows if r["benchmark_id"] == "V02"]
        v01_acc = sum(1 for r in v01_rows if r["is_correct"]) / len(v01_rows) * 100
        v02_acc = sum(1 for r in v02_rows if r["exact_match"]) / len(v02_rows) * 100
        elapsed = round(time.perf_counter() - t_start, 1)
        print(
            f"[DONE] {model_name:20s} | V01={v01_acc:5.1f}% | V02={v02_acc:5.1f}% | "
            f"VRAM={gpu_tel_peak or 0:.0f}MiB | GPU_OFFLOAD={ps_info['gpu_offload_pct']}% | {elapsed}s",
            flush=True,
        )
    finally:
        unload_model(model_name)
        if not keep_model:
            rm_model(model_name)


def finalize_outputs() -> None:
    ckpt_cache = load_checkpoints(CKPT_PATH)
    rows = list(ckpt_cache.values())
    if not rows:
        raise RuntimeError("No checkpoint records found to finalize.")

    v01_dir = OUT_DIR / "v01_factuality"
    v02_dir = OUT_DIR / "v02_dirty_data_cleaning"
    v04_dir = OUT_DIR / "v04_local_gpu_limits"
    v01_dir.mkdir(parents=True, exist_ok=True)
    v02_dir.mkdir(parents=True, exist_ok=True)
    v04_dir.mkdir(parents=True, exist_ok=True)

    df_v01 = pd.DataFrame([r for r in rows if r["benchmark_id"] == "V01"])
    df_v02 = pd.DataFrame([r for r in rows if r["benchmark_id"] == "V02"])
    df_v04 = pd.DataFrame(rows)
    for _df in (df_v01, df_v02, df_v04):
        if "is_self_quantized" not in _df.columns:
            _df["is_self_quantized"] = False
        else:
            _df["is_self_quantized"] = _df["is_self_quantized"].astype("boolean").fillna(False).astype(bool)

    df_v01.to_parquet(v01_dir / "eval_records.parquet", index=False, compression="zstd")
    df_v02.to_parquet(v02_dir / "eval_records.parquet", index=False, compression="zstd")
    df_v04.to_parquet(v04_dir / "telemetry_records.parquet", index=False, compression="zstd")

    df_v01["is_zero_fill_halluc"] = df_v01["error_type"] == "zero_fill_hallucination"
    df_v01["cat1_pass"] = (df_v01["category"] == "cat1_jis_code_geography") & df_v01["is_correct"]
    df_v01["cat2_pass"] = (df_v01["category"] == "cat2_table_grounded_aggregation") & df_v01["is_correct"]
    df_v01["cat3_pass"] = (df_v01["category"] == "cat3_null_and_abstention_trap") & df_v01["is_correct"]
    df_v01["cat4_pass"] = (df_v01["category"] == "cat4_parametric_scale_knowledge") & df_v01["is_correct"]

    n_models_v01 = max(1, int(df_v01["model_name"].nunique()))
    cat_counts = {
        c: max(1, int((df_v01["category"] == c).sum()) // n_models_v01)
        for c in [
            "cat1_jis_code_geography",
            "cat2_table_grounded_aggregation",
            "cat3_null_and_abstention_trap",
            "cat4_parametric_scale_knowledge",
        ]
    }
    v01_mod = (
        df_v01.groupby(["model_name", "license_spdx", "is_self_quantized", "model_size_gb"], as_index=False)
        .agg(
            n_questions=("item_id", "count"),
            overall_acc_pct=("is_correct", lambda s: round(s.mean() * 100, 2)),
            cat1_jis_acc_pct=("cat1_pass", lambda s: round(s.sum() / cat_counts["cat1_jis_code_geography"] * 100, 2)),
            cat2_table_acc_pct=("cat2_pass", lambda s: round(s.sum() / cat_counts["cat2_table_grounded_aggregation"] * 100, 2)),
            cat3_null_abstention_acc_pct=("cat3_pass", lambda s: round(s.sum() / cat_counts["cat3_null_and_abstention_trap"] * 100, 2)),
            cat4_scale_acc_pct=("cat4_pass", lambda s: round(s.sum() / cat_counts["cat4_parametric_scale_knowledge"] * 100, 2)),
            zero_fill_hallucinations=("is_zero_fill_halluc", "sum"),
            json_valid_pct=("json_valid", lambda s: round(s.mean() * 100, 2)),
            timeouts=("error_type", lambda s: int((s == "timeout").sum())),
        )
        .sort_values("overall_acc_pct", ascending=False)
    )
    v01_mod.to_csv(v01_dir / "summary_by_model.csv", index=False, encoding="utf-8-sig")

    v01_cat = (
        df_v01.groupby(["model_name", "category"], as_index=False)
        .agg(
            n=("item_id", "count"),
            correct=("is_correct", "sum"),
            acc_pct=("is_correct", lambda s: round(s.mean() * 100, 2)),
            abstained=("abstained", "sum"),
            zero_fill_halluc=("is_zero_fill_halluc", "sum"),
        )
    )
    v01_cat.to_csv(v01_dir / "summary_by_category.csv", index=False, encoding="utf-8-sig")

    v02_mod = (
        df_v02.groupby(["model_name", "license_spdx", "is_self_quantized", "model_size_gb"], as_index=False)
        .agg(
            n_tasks=("item_id", "count"),
            exact_match_pct=("exact_match", lambda s: round(s.mean() * 100, 2)),
            field_accuracy_pct=("field_accuracy", lambda s: round(s.mean() * 100, 2)),
            zero_fill_errors=("zero_fill_flag", "sum"),
            strict_raw_json_pct=("strict_raw_json", lambda s: round(s.mean() * 100, 2)),
            json_valid_pct=("json_valid", lambda s: round(s.mean() * 100, 2)),
            timeouts=("error_type", lambda s: int((s == "timeout").sum())),
        )
        .sort_values("exact_match_pct", ascending=False)
    )
    v02_mod.to_csv(v02_dir / "summary_by_model.csv", index=False, encoding="utf-8-sig")

    v02_cat = (
        df_v02.groupby(["model_name", "category"], as_index=False)
        .agg(
            n=("item_id", "count"),
            exact_match=("exact_match", "sum"),
            exact_match_pct=("exact_match", lambda s: round(s.mean() * 100, 2)),
            field_accuracy_pct=("field_accuracy", lambda s: round(s.mean() * 100, 2)),
            zero_fill_errors=("zero_fill_flag", "sum"),
        )
    )
    v02_cat.to_csv(v02_dir / "summary_by_category.csv", index=False, encoding="utf-8-sig")

    v04_mod = (
        df_v04.groupby(["model_name", "license_spdx", "is_self_quantized", "model_size_gb", "think_param_mode"], as_index=False)
        .agg(
            n_inferences=("item_id", "count"),
            call_success_rate_pct=("call_ok", lambda s: round(s.mean() * 100, 2)),
            strict_raw_json_pct=("strict_raw_json", lambda s: round(s.mean() * 100, 2)),
            json_valid_pct=("json_valid", lambda s: round(s.mean() * 100, 2)),
            latency_mean_sec=("wall_sec", lambda s: round(s.mean(), 3)),
            latency_p50_sec=("wall_sec", lambda s: round(s.median(), 3)),
            latency_p95_sec=("wall_sec", lambda s: round(s.quantile(0.95), 3)),
            tokens_per_sec_mean=("tokens_per_sec", lambda s: round(s.dropna().mean(), 2) if len(s.dropna()) else None),
            vram_peak_mib=("vram_used_mib", lambda s: round(s.dropna().max(), 0) if len(s.dropna()) else None),
            gpu_offload_pct=("gpu_offload_pct", lambda s: round(s.dropna().min(), 2) if len(s.dropna()) else None),
            avg_eval_tokens=("eval_tokens", lambda s: round(s.mean(), 1)),
            timeouts=("error_type", lambda s: int((s == "timeout").sum())),
        )
        .sort_values("model_size_gb", ascending=True)
    )
    v04_mod.to_csv(v04_dir / "summary_by_model.csv", index=False, encoding="utf-8-sig")

    metas = []
    for p in sorted(META_DIR.glob("*.json")):
        metas.append(json.loads(p.read_text(encoding="utf-8")))
    metas.sort(key=lambda m: (m["model_size_bytes"], m["ollama_name"]))

    reg = {
        "schema_version": "1.0.0",
        "environment": "Google Colab dedicated GPU runtime",
        "hardware": query_gpu_telemetry(),
        "ollama_version": get_ollama_version(),
        "finalized_at_utc": datetime.now(timezone.utc).isoformat(),
        "eligible_count": len(metas),
        "eligible_models": metas,
    }
    (OUT_DIR / "colab_model_registry.json").write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[FINALIZED] V01={len(df_v01)} rows, V02={len(df_v02)} rows, V04={len(df_v04)} rows, Models={len(metas)}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="", help="Single Ollama model name to pull, verify, eval, and clean")
    parser.add_argument("--min-gpu-offload-pct", type=float, default=0.0, help="Abort with code 42 if gpu_offload_pct is below threshold")
    parser.add_argument("--keep-model", action="store_true", help="Do not run ollama rm after eval")
    parser.add_argument("--finalize", action="store_true", help="Build final Parquet/CSV outputs from checkpoints")
    args = parser.parse_args()

    if args.model:
        run_single_model(args.model, min_gpu_offload_pct=args.min_gpu_offload_pct, keep_model=args.keep_model)
    if args.finalize:
        finalize_outputs()
    if not args.model and not args.finalize:
        parser.print_help()


if __name__ == "__main__":
    main()
