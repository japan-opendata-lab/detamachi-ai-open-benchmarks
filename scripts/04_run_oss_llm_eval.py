"""
V01・V02・V04: OSI準拠ローカルOSS LLM（Apache-2.0 / MIT 限定）一括検証＆GPUテレメトリ計測スクリプト

機能:
  - protocol/oss_model_registry.json から eligible=True (Apache-2.0 / MIT) の7モデルのみを読み込む。
  - Ollama ローカルAPI (http://127.0.0.1:11434/api/chat) に temperature=0, seed=42, think=false で順次推論を実行。
  - モデル切替時に keep_alive=0 で明示アンロードし、nvidia-smi で実測VRAM消費・温度・使用率を記録する。
  - 1問ごとにチェックポイント JSONL へ追記し、中断からのレジュームに対応。
  - V01 (560件), V02 (560件), V04 (1,120件) の Parquet および集計 CSV (utf-8-sig) を出力する。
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

BENCH_DIR = Path(__file__).resolve().parents[1]
REGISTRY_PATH = BENCH_DIR / "protocol" / "oss_model_registry.json"
V01_PATH = BENCH_DIR / "datasets" / "v01_jp_public_factuality" / "test_questions.jsonl"
V02_PATH = BENCH_DIR / "datasets" / "v02_jp_dirty_data_cleaning" / "test_tasks.jsonl"

RES_V01 = BENCH_DIR / "results" / "v01_factuality"
RES_V02 = BENCH_DIR / "results" / "v02_dirty_data_cleaning"
RES_V04 = BENCH_DIR / "results" / "v04_local_gpu_limits"
CHECKPOINT_DIR = BENCH_DIR / "results" / "_checkpoints"

OLLAMA_BASE = "http://127.0.0.1:11434"
OLLAMA_EXE = os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe")
APPROVED_SPDX = {"Apache-2.0", "MIT"}

SYSTEM_PROMPT = (
    "あなたは日本の公的統計およびデータクレンジングの検証アシスタントです。"
    "ユーザーから指定されたJSONスキーマ・型のJSONオブジェクト1つのみを厳格に出力してください。"
    "説明文や前置き、後書きは一切出力しないでください。"
)


def is_ollama_alive() -> bool:
    try:
        req = urllib.request.Request(f"{OLLAMA_BASE}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


def ensure_ollama_running(timeout_sec: int = 20) -> None:
    if is_ollama_alive():
        return
    if not os.path.exists(OLLAMA_EXE):
        raise RuntimeError(f"Ollama executable not found: {OLLAMA_EXE}")
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    subprocess.Popen(
        [OLLAMA_EXE, "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        if is_ollama_alive():
            return
        time.sleep(0.5)
    raise RuntimeError("Failed to start Ollama server within timeout.")


def get_installed_api_models() -> set[str]:
    with urllib.request.urlopen(f"{OLLAMA_BASE}/api/tags", timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return {m["name"] for m in data.get("models", [])}


def query_gpu_telemetry() -> Dict[str, Optional[float]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [float(p.strip()) for p in out.split(",")]
        return {
            "vram_used_mib": parts[0],
            "vram_total_mib": parts[1],
            "gpu_util_pct": parts[2],
            "gpu_temp_c": parts[3],
        }
    except Exception:
        return {
            "vram_used_mib": None,
            "vram_total_mib": None,
            "gpu_util_pct": None,
            "gpu_temp_c": None,
        }


def unload_model(model_name: str) -> None:
    """次のモデル測定前にVRAMから明示アンロードする。"""
    payload = json.dumps({"model": model_name, "messages": [], "keep_alive": 0}).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_BASE}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15):
            pass
    except Exception:
        pass
    time.sleep(0.8)


def call_ollama_chat(
    model_name: str,
    prompt: str,
    use_think_false: bool = True,
    timeout_sec: int = 90,
) -> Tuple[Dict[str, Any], bool]:
    """
    /api/chat へ推論リクエストを送る。think=false 非対応でHTTP 400が返った場合は自動フォールバックする。
    戻り値: (応答結果dict, 実際にthink=falseを送ったか)
    """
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
        raw = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{OLLAMA_BASE}/api/chat",
            data=raw,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    t0 = time.perf_counter()
    try:
        res = _post(payload)
        wall = time.perf_counter() - t0
        return {"ok": True, "wall_sec": wall, "resp": res, "error": ""}, use_think_false
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        if e.code == 400 and use_think_false and "think" in err_body.lower():
            payload.pop("think", None)
            t1 = time.perf_counter()
            try:
                res = _post(payload)
                wall = time.perf_counter() - t1
                return {"ok": True, "wall_sec": wall, "resp": res, "error": ""}, False
            except Exception as exc2:
                return {"ok": False, "wall_sec": time.perf_counter() - t1, "resp": {}, "error": str(exc2)}, False
        return {"ok": False, "wall_sec": time.perf_counter() - t0, "resp": {}, "error": f"HTTP {e.code}: {err_body[:200]}"}, use_think_false
    except Exception as exc:
        return {"ok": False, "wall_sec": time.perf_counter() - t0, "resp": {}, "error": str(exc)}, use_think_false


def parse_json_response(raw_text: str) -> Tuple[bool, bool, Optional[Dict[str, Any]]]:
    """
    生テキストからJSONをパースする。
    戻り値: (strict_raw_json, json_valid, parsed_dict)
    """
    txt = (raw_text or "").strip()
    if not txt:
        return False, False, None

    # 1. 生JSONそのままパース可能か
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return True, True, obj
    except Exception:
        pass

    # 2. <think>...</think> 除去・コードフェンス除去・最初の中括弧オブジェクト抽出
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
                        cand = cleaned[start : i + 1]
                        try:
                            obj = json.loads(cand)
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
    """V01 1問の採点と詳細エラー類型判定。"""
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
    """V02 1タスクの全フィールド一致（exact_match）および項目別正答率を採点する。"""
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local OSI OSS LLM evaluation (V01, V02, V04)")
    parser.add_argument("--smoke", action="store_true", help="Run 3-item smoke test across all eligible models")
    parser.add_argument("--models", default="", help="Comma-separated subset of model names")
    args = parser.parse_args()

    if not REGISTRY_PATH.exists():
        raise FileNotFoundError(f"Missing model registry: {REGISTRY_PATH}. Run 00_verify_oss_models.py first.")

    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    eligible_models = registry["eligible_models"]
    if args.models.strip():
        wanted = {m.strip() for m in args.models.split(",") if m.strip()}
        eligible_models = [m for m in eligible_models if m["ollama_name"] in wanted]

    for m in eligible_models:
        assert m["license_spdx"] in APPROVED_SPDX, f"Non-OSI model prohibited: {m['ollama_name']}"

    ensure_ollama_running()
    api_models = get_installed_api_models()
    for m in eligible_models:
        if m["ollama_name"] not in api_models:
            raise RuntimeError(f"Model missing in Ollama API tags: {m['ollama_name']}")

    v01_items = load_jsonl(V01_PATH)
    v02_items = load_jsonl(V02_PATH)
    if args.smoke:
        # 各系列の代表（Cat1, Cat3-null, V02-Cat1）の計3問で疎通・VRAM・think制御を確認
        v01_items = [v01_items[0], next(x for x in v01_items if x["category"] == "cat3_null_and_abstention_trap")]
        v02_items = [v02_items[0]]

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINT_DIR / ("smoke_checkpoint.jsonl" if args.smoke else "llm_eval_checkpoint.jsonl")
    ckpt_cache = load_checkpoints(ckpt_path)

    all_v01_rows: List[Dict[str, Any]] = []
    all_v02_rows: List[Dict[str, Any]] = []
    all_v04_rows: List[Dict[str, Any]] = []

    print(
        f"[START] Mode={'SMOKE' if args.smoke else 'FULL'} | Models={len(eligible_models)} | "
        f"Items=V01:{len(v01_items)}+V02:{len(v02_items)} | Cached={len(ckpt_cache)}"
    )

    for m_info in eligible_models:
        m_name = m_info["ollama_name"]
        m_lic = m_info["license_spdx"]
        m_size = m_info["model_size_gb"]
        m_sha = m_info["model_digest_sha256"]

        # 他モデルをアンロードしてから計測開始
        for other in eligible_models:
            if other["ollama_name"] != m_name:
                unload_model(other["ollama_name"])

        model_loaded_vram_mib: Optional[float] = None
        use_think_false = True
        t_model_start = time.perf_counter()

        combined_tasks = [("V01", it["question_id"], it) for it in v01_items] + [
            ("V02", it["task_id"], it) for it in v02_items
        ]

        done_new = 0
        for idx_item, (bench_id, item_id, item) in enumerate(combined_tasks, start=1):
            key = (bench_id, item_id, m_name)
            if key in ckpt_cache:
                rec = ckpt_cache[key]
            else:
                res, used_think = call_ollama_chat(m_name, item["prompt"], use_think_false=use_think_false)
                use_think_false = used_think

                if model_loaded_vram_mib is None and res["ok"]:
                    gpu_tel = query_gpu_telemetry()
                    model_loaded_vram_mib = gpu_tel["vram_used_mib"]
                else:
                    gpu_tel = query_gpu_telemetry() if idx_item % 20 == 0 else {
                        "vram_used_mib": model_loaded_vram_mib,
                        "vram_total_mib": 12288.0,
                        "gpu_util_pct": None,
                        "gpu_temp_c": None,
                    }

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
                    "model_name": m_name,
                    "license_spdx": m_lic,
                    "model_size_gb": m_size,
                    "model_digest_sha256": m_sha,
                    "think_param_mode": "think_false" if used_think else "omitted_unsupported",
                    "call_ok": res["ok"],
                    "api_error": res["error"],
                    "wall_sec": round(res["wall_sec"], 3),
                    "load_sec": load_dur_s,
                    "prompt_tokens": prompt_cnt,
                    "eval_tokens": eval_cnt,
                    "tokens_per_sec": tok_per_sec,
                    "vram_used_mib": gpu_tel["vram_used_mib"] if gpu_tel["vram_used_mib"] is not None else model_loaded_vram_mib,
                    "gpu_temp_c": gpu_tel["gpu_temp_c"],
                    "strict_raw_json": strict_raw,
                    "json_valid": json_valid,
                    "raw_response_excerpt": raw_text[:400],
                    **scored,
                }
                with ckpt_path.open("a", encoding="utf-8") as cf:
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ckpt_cache[key] = rec
                done_new += 1

            if bench_id == "V01":
                all_v01_rows.append(rec)
            else:
                all_v02_rows.append(rec)
            all_v04_rows.append(rec)

            if not args.smoke and idx_item % 40 == 0:
                print(f"  [{m_name}] progress {idx_item}/{len(combined_tasks)} (new={done_new})", flush=True)

        unload_model(m_name)
        m_elapsed = time.perf_counter() - t_model_start
        m_v01 = [r for r in all_v01_rows if r["model_name"] == m_name]
        m_v02 = [r for r in all_v02_rows if r["model_name"] == m_name]
        v01_acc = sum(1 for r in m_v01 if r["is_correct"]) / len(m_v01) * 100
        v02_acc = sum(1 for r in m_v02 if r["exact_match"]) / len(m_v02) * 100
        vram_max = max((r["vram_used_mib"] or 0) for r in (m_v01 + m_v02))
        print(
            f"[DONE] {m_name:20s} | V01={v01_acc:5.1f}% | V02={v02_acc:5.1f}% | "
            f"VRAM={vram_max:6.0f}MiB | think={use_think_false} | {m_elapsed:.1f}s",
            flush=True,
        )

    if args.smoke:
        print("[OK] Smoke test finished cleanly for all models.")
        return

    # 本計測出力 (V01, V02, V04)
    RES_V01.mkdir(parents=True, exist_ok=True)
    RES_V02.mkdir(parents=True, exist_ok=True)
    RES_V04.mkdir(parents=True, exist_ok=True)

    df_v01 = pd.DataFrame(all_v01_rows)
    df_v02 = pd.DataFrame(all_v02_rows)
    df_v04 = pd.DataFrame(all_v04_rows)

    df_v01.to_parquet(RES_V01 / "eval_records.parquet", index=False, compression="zstd")
    df_v02.to_parquet(RES_V02 / "eval_records.parquet", index=False, compression="zstd")
    df_v04.to_parquet(RES_V04 / "telemetry_records.parquet", index=False, compression="zstd")

    # V01 集計
    df_v01["is_zero_fill_halluc"] = df_v01["error_type"] == "zero_fill_hallucination"
    df_v01["is_cat3"] = df_v01["category"] == "cat3_null_and_abstention_trap"
    df_v01["cat3_pass"] = df_v01["is_cat3"] & df_v01["is_correct"]
    df_v01["cat1_pass"] = (df_v01["category"] == "cat1_jis_code_geography") & df_v01["is_correct"]
    df_v01["cat2_pass"] = (df_v01["category"] == "cat2_table_grounded_aggregation") & df_v01["is_correct"]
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
        df_v01.groupby(["model_name", "license_spdx", "model_size_gb"], as_index=False)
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
    v01_mod.to_csv(RES_V01 / "summary_by_model.csv", index=False, encoding="utf-8-sig")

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
    v01_cat.to_csv(RES_V01 / "summary_by_category.csv", index=False, encoding="utf-8-sig")

    # V02 集計
    v02_mod = (
        df_v02.groupby(["model_name", "license_spdx", "model_size_gb"], as_index=False)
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
    v02_mod.to_csv(RES_V02 / "summary_by_model.csv", index=False, encoding="utf-8-sig")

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
    v02_cat.to_csv(RES_V02 / "summary_by_category.csv", index=False, encoding="utf-8-sig")

    # V04 GPU/システムテレメトリ集計
    v04_mod = (
        df_v04.groupby(["model_name", "license_spdx", "model_size_gb", "think_param_mode"], as_index=False)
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
            avg_eval_tokens=("eval_tokens", lambda s: round(s.mean(), 1)),
            timeouts=("error_type", lambda s: int((s == "timeout").sum())),
        )
        .sort_values("model_size_gb", ascending=True)
    )
    v04_mod.to_csv(RES_V04 / "summary_by_model.csv", index=False, encoding="utf-8-sig")

    print("[OK] Saved V01/V02/V04 Parquets and summary CSVs successfully.")


if __name__ == "__main__":
    main()
