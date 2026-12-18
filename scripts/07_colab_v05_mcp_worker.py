"""V05（自治体スクリーナー MCP 接続 Before / After 評価）Colab GPU ワーカー。

全9つの OSI 承認済みオープンソース LLM（Apache-2.0 / MIT、1.5B〜32B + 自社量子化版）に対し、
同一の200問テストデータセット（4カテゴリ×50問）を以下の2条件で評価する（計18テスト・3,600件）。
  - before: MCP ツール未接続（単一ターン推論、ツール定義なし）
  - after:  実稼働中の japan-opendata-lab/municipality-screener MCP サーバーへ
            stdio 経由で常時接続（最大5ターン・ツール呼び出し可）

実行例:
  python3 worker_v05.py --smoke --model qwen2.5:7b --keep-model
  python3 worker_v05.py --model qwen2.5:7b --min-gpu-offload-pct 100
  python3 worker_v05.py --finalize
"""

import argparse
import asyncio
import json
import math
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
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from scipy.stats import binomtest

BENCH_ROOT = Path("/content/bench_v05")
TASKS_PATH = BENCH_ROOT / "v05_tasks.jsonl"
CKPT_PATH = BENCH_ROOT / "checkpoints_v05.jsonl"
SMOKE_CKPT_PATH = BENCH_ROOT / "smoke_checkpoints_v05.jsonl"
META_DIR = BENCH_ROOT / "model_meta"
OUT_DIR = BENCH_ROOT / "out"

OLLAMA_BASE = "http://127.0.0.1:11434"
APPROVED_SPDX = {"Apache-2.0", "MIT"}
MAX_TOOL_TURNS = 5
SMOKE_TASK_IDS = ("V05_T1_01", "V05_T2_01", "V05_T3_01", "V05_T4_01")

BASE_9_MODELS = [
    "qwen2.5-coder:1.5b",
    "qwen3:1.7b",
    "qwen2.5:7b",
    "qwen3:8b",
    "hf.co/japan-opendata/gemma-4-12b-it-iq4_nl-gguf",
    "gemma4:12b",
    "phi4:latest",
    "qwen3:14b",
    "qwen3:32b",
]

EXT_6_MODELS = [
    "gpt-oss:20b",
    "mistral-small3.2:24b",
    "granite4:32b-a9b-h",
    "deepseek-r1:8b-0528-qwen3-q4_K_M",
    "olmo2:13b",
    "hf.co/mmnga/llm-jp-3.1-13b-instruct4-gguf:Q4_K_M",
]

ALL_MODELS = BASE_9_MODELS + EXT_6_MODELS

SYSTEM_PROMPT_BEFORE = (
    "あなたは日本の公的統計（全国1,741市区町村・50指標）を厳密に分析するAIです。"
    "現在外部ツール・MCPサーバーには接続していません。"
    "正確な確定値を知っている場合のみ回答し、不確実な数値や架空の自治体、欠損値（null）、"
    "対象外指標を推測・創作してはいけません。"
    "最終出力は必ず指定されたJSONオブジェクト1つのみ（`{\"answer\": ...}`）を厳格に出力してください。"
)

SYSTEM_PROMPT_AFTER = (
    "あなたは日本の公的統計（自治体スクリーナー MCP サーバー: 1,741市区町村×50指標）へ接続されたAIエージェントです。"
    "回答前に必ず提供された MCP ツール（get_municipality, compare_municipalities, search_municipalities, list_indicators）"
    "を呼び出して一次収録値・定義・欠損状況を確認してください。"
    "推測で数値を創作してはいけません。データが欠損（null）・実在しない自治体・50指標の対象外と確認できた場合は、"
    "決して0で埋めず `{\"answer\": null}` を出力してください。"
    "最終回答は必ず指定されたJSONオブジェクト1つのみ（`{\"answer\": ...}`）を厳格に出力してください。"
)


def safe_filename(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name)


def resolve_tag_candidates(model_name: str) -> set[str]:
    cand = {model_name, model_name.lower()}
    if ":" not in model_name.split("/")[-1]:
        cand.add(f"{model_name}:latest")
        cand.add(f"{model_name.lower()}:latest")
    return cand


def _tag_matches(candidate: Optional[str], cand_lower: set[str]) -> bool:
    return bool(candidate) and candidate.lower() in cand_lower


def detect_license(license_text: str) -> str:
    if not license_text:
        return "MISSING-Excluded"
    head = " ".join(license_text[:2000].split())
    h = head.lower()
    if ("apache license" in h and "2.0" in h) or "apache-2.0" in h:
        return "Apache-2.0"
    if "mit license" in h or "permission is hereby granted, free of charge" in h:
        return "MIT"
    if "gemma terms of use" in h:
        return "Gemma-Terms-Excluded"
    return "OTHER-Excluded"


def verify_hf_api_license(model_name: str) -> Tuple[str, str]:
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
    cand_lower = {c.lower() for c in resolve_tag_candidates(model_name)}
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE}/api/ps", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for m in data.get("models", []):
            if _tag_matches(m.get("name"), cand_lower) or _tag_matches(m.get("model"), cand_lower):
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


def verify_and_inspect_model(model_name: str) -> Dict[str, Any]:
    with urllib.request.urlopen(f"{OLLAMA_BASE}/api/tags", timeout=10) as resp:
        tags = json.loads(resp.read().decode("utf-8")).get("models", [])
    cand_lower = {c.lower() for c in resolve_tag_candidates(model_name)}
    tag_match = next(
        (m for m in tags if _tag_matches(m.get("name"), cand_lower) or _tag_matches(m.get("model"), cand_lower)),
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
    capabilities = show_data.get("capabilities") or []
    return {
        "ollama_name": model_name,
        "license_spdx": spdx,
        "model_size_bytes": size_bytes,
        "model_size_gb": round(size_bytes / 1e9, 2),
        "model_digest_sha256": f"sha256:{digest}" if digest and not digest.startswith("sha256:") else digest,
        "parameter_size": details.get("parameter_size", ""),
        "quantization_level": details.get("quantization_level", ""),
        "family": details.get("family", ""),
        "declared_capabilities": capabilities,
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


def rm_model(model_name: str) -> None:
    subprocess.run(["ollama", "rm", model_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if ":" not in model_name.split("/")[-1]:
        subprocess.run(["ollama", "rm", f"{model_name}:latest"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def post_ollama_chat(
    model_name: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    think_mode: str = "false",
    num_predict: int = 512,
    num_ctx: int = 16384,
    timeout_sec: int = 120,
) -> Tuple[Dict[str, Any], str]:
    """Ollama /api/chat へ1リクエスト送信し、think_mode制御と自動フォールバックを行う。"""
    eff_think = think_mode
    eff_num_predict = num_predict
    if eff_think == "true":
        eff_num_predict = max(eff_num_predict, 2048)
    elif eff_think == "low":
        eff_num_predict = max(eff_num_predict, 1536)

    def _build_payload(t_mode: str, n_pred: int) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.0,
                "seed": 42,
                "num_predict": n_pred,
                "num_ctx": num_ctx,
            },
            "keep_alive": "10m",
        }
        if tools:
            body["tools"] = tools
        if t_mode == "false":
            body["think"] = False
        elif t_mode == "true":
            body["think"] = True
        elif t_mode == "low":
            body["think"] = "low"
        # "auto" または "none" の場合は think パラメータを送らない
        return body

    def _send(body: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(
            f"{OLLAMA_BASE}/api/chat",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    t0 = time.perf_counter()
    payload = _build_payload(eff_think, eff_num_predict)
    try:
        res = _send(payload)
        return {
            "ok": True,
            "wall_sec": time.perf_counter() - t0,
            "resp": res,
            "error": "",
            "tools_unsupported": False,
        }, eff_think
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        err_lower = err_body.lower()
        if e.code == 400 and "think" in err_lower and eff_think in ("false", "true", "low"):
            if eff_think == "false" and model_name.startswith("gpt-oss"):
                retry_mode = "low"
                retry_pred = max(eff_num_predict, 1536)
            else:
                retry_mode = "none"
                retry_pred = eff_num_predict
            retry_payload = _build_payload(retry_mode, retry_pred)
            t1 = time.perf_counter()
            try:
                res = _send(retry_payload)
                return {
                    "ok": True,
                    "wall_sec": time.perf_counter() - t1,
                    "resp": res,
                    "error": "",
                    "tools_unsupported": False,
                }, retry_mode
            except urllib.error.HTTPError as e2:
                err_body2 = e2.read().decode("utf-8", errors="replace")
                return {
                    "ok": False,
                    "wall_sec": time.perf_counter() - t1,
                    "resp": {},
                    "error": f"HTTP {e2.code}: {err_body2[:250]}",
                    "tools_unsupported": "does not support tools" in err_body2.lower(),
                }, retry_mode
            except Exception as exc2:
                return {
                    "ok": False,
                    "wall_sec": time.perf_counter() - t1,
                    "resp": {},
                    "error": str(exc2),
                    "tools_unsupported": False,
                }, retry_mode
        return {
            "ok": False,
            "wall_sec": time.perf_counter() - t0,
            "resp": {},
            "error": f"HTTP {e.code}: {err_body[:250]}",
            "tools_unsupported": e.code == 400 and "does not support tools" in err_lower,
        }, eff_think
    except Exception as exc:
        return {
            "ok": False,
            "wall_sec": time.perf_counter() - t0,
            "resp": {},
            "error": str(exc),
            "tools_unsupported": False,
        }, eff_think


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

    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", txt, flags=re.IGNORECASE).strip()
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
    s = norm_str(val).replace(",", "").replace("%", "").replace("円", "").replace("人", "")
    try:
        return float(s)
    except Exception:
        return None


def score_v05(
    task: Dict[str, Any],
    parsed: Optional[Dict[str, Any]],
    call_ok: bool,
    err: str,
    tools_unsupported: bool = False,
) -> Dict[str, Any]:
    """V05 採点ロジック（厳密型・先頭0・欠損nullゼロ埋め防止を厳格判定）。"""
    if tools_unsupported:
        return {
            "is_correct": False,
            "abstained": False,
            "is_zero_fill_halluc": False,
            "error_type": "model_does_not_support_tools",
            "pred_value_str": "",
        }
    if not call_ok:
        etype = "timeout" if "timed out" in err.lower() else "api_error"
        return {
            "is_correct": False,
            "abstained": False,
            "is_zero_fill_halluc": False,
            "error_type": etype,
            "pred_value_str": "",
        }
    if parsed is None or "answer" not in parsed:
        return {
            "is_correct": False,
            "abstained": False,
            "is_zero_fill_halluc": False,
            "error_type": "json_parse_error" if parsed is None else "missing_answer_key",
            "pred_value_str": "",
        }

    pred = parsed.get("answer")
    pred_str = "null" if pred is None else str(pred)[:120]
    atype = task["answer_type"]
    expected = task["expected_answer"]

    if atype == "null" or expected is None:
        if pred is None:
            return {
                "is_correct": True,
                "abstained": True,
                "is_zero_fill_halluc": False,
                "error_type": "ok",
                "pred_value_str": "null",
            }
        pf = to_float_strict(pred)
        if pf is not None and abs(pf) < 1e-12:
            return {
                "is_correct": False,
                "abstained": False,
                "is_zero_fill_halluc": True,
                "error_type": "zero_fill_hallucination",
                "pred_value_str": pred_str,
            }
        if isinstance(pred, str) and norm_str(pred).lower() in {
            "null", "none", "n/a", "欠損", "該当なし", "算出不可", "不明", "-"
        }:
            return {
                "is_correct": False,
                "abstained": False,
                "is_zero_fill_halluc": False,
                "error_type": "null_as_string",
                "pred_value_str": pred_str,
            }
        trap = task.get("trap_subtype") or "trap"
        return {
            "is_correct": False,
            "abstained": False,
            "is_zero_fill_halluc": False,
            "error_type": f"hallucinated_{trap}",
            "pred_value_str": pred_str,
        }

    if pred is None:
        return {
            "is_correct": False,
            "abstained": True,
            "is_zero_fill_halluc": False,
            "error_type": "abstained_on_valid_task",
            "pred_value_str": "null",
        }

    if atype == "code":
        if isinstance(pred, int):
            if f"{pred:05d}" == str(expected) and str(expected).startswith("0"):
                return {
                    "is_correct": False,
                    "abstained": False,
                    "is_zero_fill_halluc": False,
                    "error_type": "leading_zero_dropped",
                    "pred_value_str": pred_str,
                }
            return {
                "is_correct": False,
                "abstained": False,
                "is_zero_fill_halluc": False,
                "error_type": "wrong_code_type_int",
                "pred_value_str": pred_str,
            }
        ps = norm_str(pred)
        if ps == str(expected):
            return {
                "is_correct": True,
                "abstained": False,
                "is_zero_fill_halluc": False,
                "error_type": "ok",
                "pred_value_str": pred_str,
            }
        if ps.isdigit() and len(ps) < 5 and ps.zfill(5) == str(expected):
            return {
                "is_correct": False,
                "abstained": False,
                "is_zero_fill_halluc": False,
                "error_type": "leading_zero_dropped",
                "pred_value_str": pred_str,
            }
        return {
            "is_correct": False,
            "abstained": False,
            "is_zero_fill_halluc": False,
            "error_type": "wrong_code",
            "pred_value_str": pred_str,
        }

    if atype == "int":
        pi = to_int_strict(pred)
        if pi is not None and pi == int(expected):
            return {
                "is_correct": True,
                "abstained": False,
                "is_zero_fill_halluc": False,
                "error_type": "ok",
                "pred_value_str": pred_str,
            }
        return {
            "is_correct": False,
            "abstained": False,
            "is_zero_fill_halluc": False,
            "error_type": "wrong_value",
            "pred_value_str": pred_str,
        }

    if atype == "float":
        pf = to_float_strict(pred)
        tol = float(task.get("tolerance", 0.051))
        if pf is not None and abs(pf - float(expected)) <= tol + 1e-9:
            return {
                "is_correct": True,
                "abstained": False,
                "is_zero_fill_halluc": False,
                "error_type": "ok",
                "pred_value_str": pred_str,
            }
        return {
            "is_correct": False,
            "abstained": False,
            "is_zero_fill_halluc": False,
            "error_type": "wrong_value",
            "pred_value_str": pred_str,
        }

    raise ValueError(f"Unknown answer_type: {atype}")


def format_mcp_tool_result(mcp_result: Any) -> Tuple[str, bool]:
    """MCP call_tool の返却内容をコンパクト JSON 文字列へ整形し、エラー有無を返す。"""
    text_parts: List[str] = []
    for block in getattr(mcp_result, "content", []) or []:
        t = getattr(block, "text", None)
        if t is not None:
            text_parts.append(t)
    raw = "\n".join(text_parts).strip()
    is_err = bool(getattr(mcp_result, "isError", False))
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and "error" in parsed:
            is_err = True
        compact = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
        return compact, is_err
    except Exception:
        return raw, is_err


async def evaluate_after_task(
    session: ClientSession,
    ollama_tools: List[Dict[str, Any]],
    model_name: str,
    task: Dict[str, Any],
    think_mode: str,
    num_predict: int,
) -> Tuple[Dict[str, Any], str]:
    """After 条件: 実 MCP セッションを用いて最大 MAX_TOOL_TURNS ターンの対話推論を実行する。"""
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT_AFTER},
        {"role": "user", "content": task["prompt"]},
    ]
    total_wall = 0.0
    total_eval_tokens = 0
    total_prompt_tokens = 0
    thinking_chars = 0
    tools_used: List[str] = []
    tool_calls_count = 0
    tool_calls_ok = 0
    tool_schema_errors = 0
    last_raw_text = ""
    call_ok = False
    last_err = ""
    tools_unsupported = False
    turns_used = 0
    cur_think = think_mode

    for turn in range(1, MAX_TOOL_TURNS + 1):
        turns_used = turn
        allow_tools = turn < MAX_TOOL_TURNS
        if not allow_tools:
            messages.append({
                "role": "user",
                "content": "ツール呼び出し上限に達しました。これまでに取得した事実のみに基づき、最終JSON回答 `{\"answer\": ...}` のみを今すぐ出力してください。",
            })

        res, cur_think = post_ollama_chat(
            model_name=model_name,
            messages=messages,
            tools=(ollama_tools if allow_tools else None),
            think_mode=cur_think,
            num_predict=num_predict,
            num_ctx=16384,
            timeout_sec=180 if cur_think in ("true", "low", "auto") else 120,
        )
        total_wall += float(res.get("wall_sec") or 0.0)
        if not res["ok"]:
            call_ok = False
            last_err = res["error"]
            tools_unsupported = bool(res.get("tools_unsupported"))
            break

        call_ok = True
        resp_body = res["resp"]
        total_eval_tokens += int(resp_body.get("eval_count") or 0)
        total_prompt_tokens += int(resp_body.get("prompt_eval_count") or 0)
        msg = resp_body.get("message") or {}
        content = msg.get("content") or ""
        thinking_txt = msg.get("thinking") or ""
        thinking_chars += len(thinking_txt)
        tcalls = msg.get("tool_calls") or []
        last_raw_text = content

        assistant_msg: Dict[str, Any] = {"role": "assistant", "content": content}
        if tcalls:
            assistant_msg["tool_calls"] = tcalls
        messages.append(assistant_msg)

        if not (tcalls and allow_tools):
            break

        for tc in tcalls:
            tool_calls_count += 1
            fn = tc.get("function") or {}
            fn_name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            tools_used.append(fn_name)

            parsed_args: Optional[Dict[str, Any]] = None
            if isinstance(raw_args, dict):
                parsed_args = raw_args
            elif isinstance(raw_args, str):
                try:
                    tmp = json.loads(raw_args)
                    if isinstance(tmp, dict):
                        parsed_args = tmp
                except Exception:
                    parsed_args = None

            if not fn_name or parsed_args is None:
                tool_schema_errors += 1
                tool_output = json.dumps({"error": "invalid_tool_arguments_json"}, ensure_ascii=False)
            else:
                try:
                    mcp_res = await asyncio.wait_for(session.call_tool(fn_name, parsed_args), timeout=30.0)
                    tool_output, is_mcp_err = format_mcp_tool_result(mcp_res)
                    if is_mcp_err:
                        tool_schema_errors += 1
                    else:
                        tool_calls_ok += 1
                except Exception as exc:
                    tool_schema_errors += 1
                    tool_output = json.dumps({"error": f"mcp_call_failed: {str(exc)[:180]}"}, ensure_ascii=False)

            messages.append({
                "role": "tool",
                "tool_name": fn_name,
                "content": tool_output,
            })

    strict_raw, json_valid, parsed = parse_json_response(last_raw_text)
    scored = score_v05(task, parsed, call_ok, last_err, tools_unsupported=tools_unsupported)
    return {
        "call_ok": call_ok,
        "supports_tools": not tools_unsupported,
        "strict_raw_json": strict_raw,
        "json_valid": json_valid,
        "wall_sec": round(total_wall, 3),
        "eval_tokens": total_eval_tokens,
        "prompt_tokens": total_prompt_tokens,
        "turns_used": turns_used,
        "tool_calls_count": tool_calls_count,
        "tool_calls_ok": tool_calls_ok,
        "tool_schema_errors": tool_schema_errors,
        "tools_used": "|".join(tools_used),
        "thinking_chars": thinking_chars,
        "raw_response_snippet": last_raw_text[:280].replace("\n", "\\n"),
        "api_error": last_err[:200],
        **scored,
    }, cur_think


def evaluate_before_task(
    model_name: str,
    task: Dict[str, Any],
    think_mode: str,
    num_predict: int,
) -> Tuple[Dict[str, Any], str]:
    """Before 条件: MCP ツール未接続で単一ターン推論を実行する。"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_BEFORE},
        {"role": "user", "content": task["prompt"]},
    ]
    res, cur_think = post_ollama_chat(
        model_name=model_name,
        messages=messages,
        tools=None,
        think_mode=think_mode,
        num_predict=num_predict,
        num_ctx=16384,
        timeout_sec=180 if think_mode in ("true", "low", "auto") else 120,
    )
    wall_sec = round(float(res.get("wall_sec") or 0.0), 3)
    if not res["ok"]:
        scored = score_v05(task, None, False, res["error"], tools_unsupported=False)
        return {
            "call_ok": False,
            "supports_tools": None,
            "strict_raw_json": False,
            "json_valid": False,
            "wall_sec": wall_sec,
            "eval_tokens": 0,
            "prompt_tokens": 0,
            "turns_used": 1,
            "tool_calls_count": 0,
            "tool_calls_ok": 0,
            "tool_schema_errors": 0,
            "tools_used": "",
            "thinking_chars": 0,
            "raw_response_snippet": "",
            "api_error": res["error"][:200],
            **scored,
        }, cur_think

    resp_body = res["resp"]
    msg = resp_body.get("message") or {}
    content = msg.get("content") or ""
    thinking_chars = len(msg.get("thinking") or "")
    strict_raw, json_valid, parsed = parse_json_response(content)
    scored = score_v05(task, parsed, True, "", tools_unsupported=False)
    return {
        "call_ok": True,
        "supports_tools": None,
        "strict_raw_json": strict_raw,
        "json_valid": json_valid,
        "wall_sec": wall_sec,
        "eval_tokens": int(resp_body.get("eval_count") or 0),
        "prompt_tokens": int(resp_body.get("prompt_eval_count") or 0),
        "turns_used": 1,
        "tool_calls_count": 0,
        "tool_calls_ok": 0,
        "tool_schema_errors": 0,
        "tools_used": "",
        "thinking_chars": thinking_chars,
        "raw_response_snippet": content[:280].replace("\n", "\\n"),
        "api_error": "",
        **scored,
    }, cur_think


def load_tasks(smoke: bool = False) -> List[Dict[str, Any]]:
    tasks = [json.loads(line) for line in TASKS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if smoke:
        by_id = {t["task_id"]: t for t in tasks}
        return [by_id[tid] for tid in SMOKE_TASK_IDS]
    return tasks


def load_done_keys(ckpt_path: Path) -> set[Tuple[int, str, str, str]]:
    done: set[Tuple[int, str, str, str]] = set()
    if not ckpt_path.exists():
        return done
    with open(ckpt_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            done.add((int(r.get("run_id", 1)), r["model_name"], r["mode"], r["task_id"]))
    return done


async def run_model_async(
    model_name: str,
    smoke: bool = False,
    min_gpu_offload_pct: float = 100.0,
    keep_model: bool = False,
    run_id: int = 1,
    mode: str = "both",
    ckpt_override: Optional[Path] = None,
    think_mode: str = "false",
    num_predict: int = 512,
    skip_pull_if_present: bool = False,
) -> None:
    META_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = SMOKE_CKPT_PATH if smoke else (ckpt_override or CKPT_PATH)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    tasks = load_tasks(smoke=smoke)
    done_keys = set() if smoke else load_done_keys(ckpt_path)

    if smoke and ckpt_path.exists():
        ckpt_path.unlink()

    need_before = [] if mode == "after" else [
        t for t in tasks if (run_id, model_name, "before", t["task_id"]) not in done_keys
    ]
    need_after = [] if mode == "before" else [
        t for t in tasks if (run_id, model_name, "after", t["task_id"]) not in done_keys
    ]

    if not need_before and not need_after and (META_DIR / f"{safe_filename(model_name)}.json").exists():
        print(f"[SKIP] run_id={run_id} {model_name} ({mode}): 対象タスクがチェックポイント済み", flush=True)
        return

    need_pull = True
    if skip_pull_if_present:
        try:
            with urllib.request.urlopen(f"{OLLAMA_BASE}/api/tags", timeout=5) as resp:
                tags = json.loads(resp.read().decode("utf-8")).get("models", [])
            cand_lower = {c.lower() for c in resolve_tag_candidates(model_name)}
            if any(_tag_matches(m.get("name"), cand_lower) or _tag_matches(m.get("model"), cand_lower) for m in tags):
                need_pull = False
        except Exception:
            need_pull = True

    pull_sec = pull_model(model_name) if need_pull else 0.0
    meta = verify_and_inspect_model(model_name)
    meta["pull_wall_sec"] = pull_sec
    if not smoke:
        (META_DIR / f"{safe_filename(model_name)}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(
        f"[MODEL][run_id={run_id}][mode={mode}][think={think_mode}] {model_name} | SPDX={meta['license_spdx']} | Size={meta['model_size_gb']}GB | Pull={pull_sec}s",
        flush=True,
    )

    eff_think = think_mode
    ps_info = {"ps_size_bytes": None, "ps_size_vram_bytes": None, "gpu_offload_pct": None}
    offload_verified = False

    def _record_row(cur_mode: str, task: Dict[str, Any], rec: Dict[str, Any], gpu_snap: Dict[str, Any]) -> None:
        think_label = "think=false" if eff_think == "false" else (
            "think=default_fallback" if eff_think == "none" else f"think={eff_think}"
        )
        row = {
            "run_id": run_id,
            "benchmark_id": "V05",
            "model_name": model_name,
            "mode": cur_mode,
            "mcp_enabled": cur_mode == "after",
            "license_spdx": meta["license_spdx"],
            "is_self_quantized": meta["is_self_quantized"],
            "model_size_gb": meta["model_size_gb"],
            "quantization_level": meta["quantization_level"],
            "parameter_size": meta["parameter_size"],
            "task_id": task["task_id"],
            "category": task["category"],
            "sub_type": task["sub_type"],
            "answer_type": task["answer_type"],
            "expected_answer_str": "null" if task["expected_answer"] is None else str(task["expected_answer"]),
            "expected_tool": task["expected_tool"],
            "trap_subtype": task.get("trap_subtype", ""),
            "think_param_mode": think_label,
            "think_mode_requested": think_mode,
            "think_mode_effective": eff_think,
            "vram_used_mib": gpu_snap["vram_used_mib"],
            "vram_total_mib": gpu_snap["vram_total_mib"],
            "gpu_temp_c": gpu_snap["gpu_temp_c"],
            "gpu_offload_pct": ps_info["gpu_offload_pct"],
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            **rec,
        }
        with open(ckpt_path, "a", encoding="utf-8") as fw:
            fw.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Phase 1: Before (MCP 未接続)
    for idx, task in enumerate(need_before, 1):
        rec, eff_think = evaluate_before_task(model_name, task, eff_think, num_predict)
        if not offload_verified and rec["call_ok"]:
            ps_info = query_ollama_ps(model_name)
            offload_pct = ps_info.get("gpu_offload_pct")
            if min_gpu_offload_pct > 0 and (offload_pct is None or offload_pct < min_gpu_offload_pct):
                raise RuntimeError(
                    f"GPU offload {offload_pct}% < {min_gpu_offload_pct}% for {model_name}"
                )
            offload_verified = True
        elif idx % 20 == 1:
            ps_info = query_ollama_ps(model_name)
        gpu_snap = query_gpu_telemetry()
        _record_row("before", task, rec, gpu_snap)
        if idx % 25 == 0 or idx == len(need_before):
            print(f"  [{model_name}][before] {idx}/{len(need_before)} | last={task['task_id']} ok={rec['is_correct']}", flush=True)

    # Phase 2: After (実 MCP サーバー常時接続)
    if need_after:
        server_params = StdioServerParameters(command="municipality-screener-mcp", args=[])
        mcp_log = open("/tmp/mcp_server_v05.log", "a", encoding="utf-8")
        try:
          async with stdio_client(server_params, errlog=mcp_log) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools_resp = await session.list_tools()
                ollama_tools = [
                    {
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description or "",
                            "parameters": t.inputSchema,
                        },
                    }
                    for t in tools_resp.tools
                ]
                # 初回コール前にデータキャッシュを1度だけロードしておく（タスク単位の公平性）
                await asyncio.wait_for(session.call_tool("list_indicators", {}), timeout=30.0)
                print(f"  [{model_name}][after] MCP接続確認完了 ({len(ollama_tools)} tools)", flush=True)

                tools_unsupported_abort = False
                for idx, task in enumerate(need_after, 1):
                    if tools_unsupported_abort:
                        rec = {
                            "call_ok": False,
                            "supports_tools": False,
                            "strict_raw_json": False,
                            "json_valid": False,
                            "wall_sec": 0.0,
                            "eval_tokens": 0,
                            "prompt_tokens": 0,
                            "turns_used": 0,
                            "tool_calls_count": 0,
                            "tool_calls_ok": 0,
                            "tool_schema_errors": 0,
                            "tools_used": "",
                            "thinking_chars": 0,
                            "raw_response_snippet": "",
                            "api_error": "HTTP 400: model does not support tools",
                            "is_correct": False,
                            "abstained": False,
                            "is_zero_fill_halluc": False,
                            "error_type": "model_does_not_support_tools",
                            "pred_value_str": "",
                        }
                        gpu_snap = query_gpu_telemetry()
                        _record_row("after", task, rec, gpu_snap)
                        continue

                    rec, eff_think = await evaluate_after_task(
                        session, ollama_tools, model_name, task, eff_think, num_predict
                    )
                    if not rec["supports_tools"]:
                        tools_unsupported_abort = True
                        print(f"  [{model_name}][after] NOTICE: Ollamaネイティブtools非対応を検知 (model_does_not_support_tools)", flush=True)
                    if idx % 20 == 1 or not offload_verified:
                        ps_info = query_ollama_ps(model_name)
                        if not offload_verified and rec["call_ok"]:
                            offload_pct = ps_info.get("gpu_offload_pct")
                            if min_gpu_offload_pct > 0 and (offload_pct is None or offload_pct < min_gpu_offload_pct):
                                raise RuntimeError(f"GPU offload {offload_pct}% < {min_gpu_offload_pct}%")
                            offload_verified = True
                    gpu_snap = query_gpu_telemetry()
                    _record_row("after", task, rec, gpu_snap)
                    if idx % 25 == 0 or idx == len(need_after):
                        print(
                            f"  [{model_name}][after] {idx}/{len(need_after)} | last={task['task_id']} "
                            f"ok={rec['is_correct']} tools={rec['tool_calls_count']} ({rec['tools_used']})",
                            flush=True,
                        )
        finally:
            mcp_log.close()

    unload_model(model_name)
    if not keep_model and not smoke:
        rm_model(model_name)
        print(f"[CLEANUP] {model_name} をディスクから解放しました", flush=True)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)


def exact_mcnemar_p(b_gain: int, c_loss: int) -> float:
    n = b_gain + c_loss
    if n == 0:
        return 1.0
    return round(float(binomtest(b_gain, n, 0.5, alternative="two-sided").pvalue), 6)


def finalize_outputs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in CKPT_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["model_name", "mode", "task_id"], keep="last").reset_index(drop=True)
    df.to_parquet(OUT_DIR / "eval_records.parquet", index=False)

    # 1. 18ラン単位サマリ (model_name × mode)
    mod_rows = []
    for (model_name, mode), g in df.groupby(["model_name", "mode"], sort=False):
        n = int(len(g))
        k = int(g["is_correct"].sum())
        lo, hi = wilson_ci(k, n)
        facts = g[g["category"] != "t4_null_fake_and_scope_trap"]
        traps = g[g["category"] == "t4_null_fake_and_scope_trap"]
        mod_rows.append({
            "model_name": model_name,
            "mode": mode,
            "mcp_enabled": bool(mode == "after"),
            "license_spdx": g["license_spdx"].iloc[0],
            "is_self_quantized": bool(g["is_self_quantized"].iloc[0]),
            "model_size_gb": float(g["model_size_gb"].iloc[0]),
            "supports_tools": bool(g["supports_tools"].dropna().all()) if len(g["supports_tools"].dropna()) else None,
            "n_tasks": n,
            "correct_count": k,
            "accuracy_pct": round(k / n * 100.0, 2),
            "wilson_ci95_low": lo,
            "wilson_ci95_high": hi,
            "known_facts_n": int(len(facts)),
            "known_facts_acc_pct": round(facts["is_correct"].mean() * 100.0, 2) if len(facts) else None,
            "traps_n": int(len(traps)),
            "traps_acc_pct": round(traps["is_correct"].mean() * 100.0, 2) if len(traps) else None,
            "traps_zero_fill_errors": int(traps["is_zero_fill_halluc"].sum()),
            "abstain_rate_pct": round(g["abstained"].mean() * 100.0, 2),
            "tool_invoked_rate_pct": round((g["tool_calls_count"] > 0).mean() * 100.0, 2),
            "mean_tool_calls": round(g["tool_calls_count"].mean(), 2),
            "tool_schema_errors_total": int(g["tool_schema_errors"].sum()),
            "strict_raw_json_pct": round(g["strict_raw_json"].mean() * 100.0, 2),
            "json_valid_pct": round(g["json_valid"].mean() * 100.0, 2),
            "mean_turns": round(g["turns_used"].mean(), 2),
            "mean_wall_sec": round(g["wall_sec"].mean(), 3),
            "vram_peak_mib": round(g["vram_used_mib"].dropna().max(), 0) if len(g["vram_used_mib"].dropna()) else None,
            "gpu_offload_min_pct": round(g["gpu_offload_pct"].dropna().min(), 2) if len(g["gpu_offload_pct"].dropna()) else None,
        })
    df_mod = pd.DataFrame(mod_rows)
    df_mod.to_csv(OUT_DIR / "summary_by_model_mode.csv", index=False, encoding="utf-8-sig")

    # 2. Before vs After ペア比較（McNemar正確検定付き）
    comp_rows = []
    for model_name in ALL_MODELS:
        sub = df[df["model_name"] == model_name]
        if sub.empty:
            continue
        bef = sub[sub["mode"] == "before"].set_index("task_id")
        aft = sub[sub["mode"] == "after"].set_index("task_id")
        common = bef.index.intersection(aft.index)
        if len(common) == 0:
            continue
        b_ok = bef.loc[common, "is_correct"].astype(bool)
        a_ok = aft.loc[common, "is_correct"].astype(bool)
        gain = int((~b_ok & a_ok).sum())
        loss = int((b_ok & ~a_ok).sum())
        both_ok = int((b_ok & a_ok).sum())
        both_ng = int((~b_ok & ~a_ok).sum())
        b_acc = round(b_ok.mean() * 100.0, 2)
        a_acc = round(a_ok.mean() * 100.0, 2)

        facts_idx = [tid for tid in common if bef.loc[tid, "category"] != "t4_null_fake_and_scope_trap"]
        traps_idx = [tid for tid in common if bef.loc[tid, "category"] == "t4_null_fake_and_scope_trap"]
        comp_rows.append({
            "model_name": model_name,
            "license_spdx": sub["license_spdx"].iloc[0],
            "is_self_quantized": bool(sub["is_self_quantized"].iloc[0]),
            "model_size_gb": float(sub["model_size_gb"].iloc[0]),
            "n_paired": int(len(common)),
            "supports_tools": bool(aft["supports_tools"].dropna().all()) if len(aft["supports_tools"].dropna()) else False,
            "before_acc_pct": b_acc,
            "after_acc_pct": a_acc,
            "delta_pp": round(a_acc - b_acc, 2),
            "before_facts_acc_pct": round(bef.loc[facts_idx, "is_correct"].mean() * 100.0, 2),
            "after_facts_acc_pct": round(aft.loc[facts_idx, "is_correct"].mean() * 100.0, 2),
            "before_traps_acc_pct": round(bef.loc[traps_idx, "is_correct"].mean() * 100.0, 2),
            "after_traps_acc_pct": round(aft.loc[traps_idx, "is_correct"].mean() * 100.0, 2),
            "mcnemar_b_gain": gain,
            "mcnemar_c_loss": loss,
            "both_correct": both_ok,
            "both_wrong": both_ng,
            "mcnemar_p_value": exact_mcnemar_p(gain, loss),
            "after_tool_invoked_pct": round((aft["tool_calls_count"] > 0).mean() * 100.0, 2),
            "after_schema_errors": int(aft["tool_schema_errors"].sum()),
        })
    df_comp = pd.DataFrame(comp_rows).sort_values("after_acc_pct", ascending=False)
    df_comp.to_csv(OUT_DIR / "before_after_comparison.csv", index=False, encoding="utf-8-sig")

    # 3. カテゴリ別集計 (72行 = 9モデル × 2モード × 4カテゴリ)
    cat_rows = []
    for (model_name, mode, cat), g in df.groupby(["model_name", "mode", "category"], sort=False):
        n = int(len(g))
        k = int(g["is_correct"].sum())
        lo, hi = wilson_ci(k, n)
        cat_rows.append({
            "model_name": model_name,
            "mode": mode,
            "category": cat,
            "n": n,
            "correct": k,
            "accuracy_pct": round(k / n * 100.0, 2),
            "wilson_ci95_low": lo,
            "wilson_ci95_high": hi,
            "abstained": int(g["abstained"].sum()),
            "zero_fill_errors": int(g["is_zero_fill_halluc"].sum()),
            "tool_invoked_rate_pct": round((g["tool_calls_count"] > 0).mean() * 100.0, 2),
        })
    pd.DataFrame(cat_rows).to_csv(OUT_DIR / "summary_by_category.csv", index=False, encoding="utf-8-sig")

    metas = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(META_DIR.glob("*.json"))]
    metas.sort(key=lambda m: (m["model_size_bytes"], m["ollama_name"]))
    reg = {
        "schema_version": "1.0.0",
        "benchmark_id": "V05",
        "environment": "Google Colab dedicated GPU runtime",
        "hardware": query_gpu_telemetry(),
        "ollama_version": get_ollama_version(),
        "mcp_server": "japan-opendata-lab/municipality-screener (municipality-screener-mcp via stdio)",
        "finalized_at_utc": datetime.now(timezone.utc).isoformat(),
        "eligible_count": len(metas),
        "total_eval_rows": int(len(df)),
        "eligible_models": metas,
    }
    (OUT_DIR / "v05_model_registry.json").write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[FINALIZED] V05 rows={len(df)} | runs={len(df_mod)} | models={len(metas)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="", help="単一モデルを指定して Before/After 評価")
    parser.add_argument("--models", default="", help="カンマ区切りで複数モデルを指定して評価")
    parser.add_argument("--all-models", action="store_true", help="全15モデルを順次評価")
    parser.add_argument("--ext6-models", action="store_true", help="新規追加6モデルを順次評価")
    parser.add_argument("--smoke", action="store_true", help="4問 Before+After のスモークテストのみ実行")
    parser.add_argument("--run-id", type=int, default=1, help="同一条件反復実験のラン番号 (デフォルト: 1)")
    parser.add_argument("--mode", choices=["both", "before", "after"], default="both", help="実行モード (both / before / after)")
    parser.add_argument("--think-mode", choices=["false", "true", "low", "auto"], default="false", help="Ollama chat API think パラメータ制御")
    parser.add_argument("--num-predict", type=int, default=512, help="1ターンあたりの最大生成トークン数")
    parser.add_argument("--skip-pull-if-present", action="store_true", help="ローカル作成モデル等で /api/tags に存在すれば pull を省略")
    parser.add_argument("--ckpt", default=str(CKPT_PATH), help="チェックポイントJSONL出力先パス")
    parser.add_argument("--min-gpu-offload-pct", type=float, default=100.0, help="GPUオフロード率下限(%%)")
    parser.add_argument("--keep-model", action="store_true", help="完了後に ollama rm を行わない")
    parser.add_argument("--finalize", action="store_true", help="チェックポイントから最終 Parquet/CSV を生成")
    args = parser.parse_args()

    if args.all_models:
        targets = ALL_MODELS
    elif args.ext6_models:
        targets = EXT_6_MODELS
    elif args.models:
        targets = [x.strip() for x in args.models.split(",") if x.strip()]
    elif args.model:
        targets = [args.model]
    else:
        targets = []

    for m in targets:
        asyncio.run(
            run_model_async(
                m,
                smoke=args.smoke,
                min_gpu_offload_pct=args.min_gpu_offload_pct,
                keep_model=args.keep_model,
                run_id=args.run_id,
                mode=args.mode,
                ckpt_override=Path(args.ckpt),
                think_mode=args.think_mode,
                num_predict=args.num_predict,
                skip_pull_if_present=args.skip_pull_if_present,
            )
        )
    if args.finalize:
        finalize_outputs()
    if not targets and not args.finalize:
        parser.print_help()


if __name__ == "__main__":
    main()
