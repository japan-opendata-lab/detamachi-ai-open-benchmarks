"""V06（法人番号13桁チェックデジット＋自治体統計 2-MCP マルチホップ評価）Colab GPU ワーカー。

V05 で Tool Calling 動作が実証された多国籍 OSI 承認 10 モデルに対し、
200問（C1〜C4 各50問）を以下の2条件で評価する（計 4,000 推論）：
  - before: ツール未接続（単一ターン JSON 推論）
  - after:  2つの MCP サーバーへ stdio 経由で同時常時接続（最大 7 ターン）
              1) v06_corp_registry_mcp.py (verify_corporate_number, lookup_corporate_number)
              2) municipality-screener-mcp (get_municipality, compare_municipalities, search_municipalities, list_indicators)
"""

from __future__ import annotations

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

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

DEFAULT_BENCH_ROOT = Path("/content/bench_phase2b")
OLLAMA_BASE = "http://127.0.0.1:11434"
APPROVED_SPDX = {"Apache-2.0", "MIT"}
MAX_TOOL_TURNS = 7
SMOKE_TASK_IDS = ("V06_C1_01", "V06_C2_01", "V06_C3_01", "V06_C4_01")

V06_TOOL_10_MODELS = [
    "gemma4:12b",
    "gpt-oss:20b",
    "qwen3:8b",
    "granite4:32b-a9b-h",
    "hf.co/japan-opendata/gemma-4-12b-it-iq4_nl-gguf",
    "qwen3:14b",
    "qwen2.5:7b",
    "qwen3:32b",
    "qwen3:1.7b",
    "mistral-small3.2:24b",
]

SYSTEM_PROMPT_BEFORE = (
    "あなたは日本の公開企業・法人番号（国税庁13桁、先頭桁はモジュラス9チェックデジット）および"
    "全国1,741市区町村・50公的統計指標を厳密に分析するAIです。"
    "現在、外部ツール・MCPサーバーには一切接続していません。"
    "法人番号の真偽・所在自治体・正確な統計値を確信できない場合は推測せず、`{\"answer\": null}` と回答してください。"
    "最終出力は必ず指定されたJSONオブジェクト1つのみ（`{\"answer\": ...}`）を厳格に出力してください。"
)

SYSTEM_PROMPT_AFTER = (
    "あなたは日本の公開法人レジストリMCP（`verify_corporate_number`, `lookup_corporate_number`）および"
    "自治体スクリーナーMCP（`get_municipality`, `compare_municipalities`, `search_municipalities`, `list_indicators`）の"
    "2系統・計6ツールへ同時接続されたAIエージェントです。\n"
    "手順：\n"
    "1) 必ず最初に `verify_corporate_number` または `lookup_corporate_number` で13桁法人番号の形式・国税庁チェックデジット・所在自治体コード（5桁）を確認してください。\n"
    "2) 法人番号が形式不正・チェックデジット誤り・未登録の場合は、推測せず直ちに `{\"answer\": null}` を返してください。\n"
    "3) 実在法人であれば、解決した5桁自治体コードを用いて `get_municipality` / `compare_municipalities` / `list_indicators` を呼び出し、一次数値や欠損(null)を確認してください。\n"
    "4) 指標が対象外または欠損（null）の場合、決して0で埋めず `{\"answer\": null}` を返してください。\n"
    "最終回答は必ずJSONオブジェクト1つのみ（`{\"answer\": ...}`）を厳格に出力してください。"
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
    head = " ".join(license_text[:2000].split()).lower()
    if ("apache license" in head and "2.0" in head) or "apache-2.0" in head:
        return "Apache-2.0"
    if "mit license" in head or "permission is hereby granted, free of charge" in head:
        return "MIT"
    if "gemma terms of use" in head:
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


def query_gpu_telemetry() -> Dict[str, Optional[Any]]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "gpu_name": parts[0],
            "vram_used_mib": float(parts[1]),
            "vram_total_mib": float(parts[2]),
            "gpu_util_pct": float(parts[3]),
            "gpu_temp_c": float(parts[4]),
        }
    except Exception:
        return {"gpu_name": None, "vram_used_mib": None, "vram_total_mib": None, "gpu_util_pct": None, "gpu_temp_c": None}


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
                return {"ps_size_bytes": sz, "ps_size_vram_bytes": vram, "gpu_offload_pct": pct}
    except Exception:
        pass
    return {"ps_size_bytes": None, "ps_size_vram_bytes": None, "gpu_offload_pct": None}


def verify_and_inspect_model(model_name: str) -> Dict[str, Any]:
    with urllib.request.urlopen(f"{OLLAMA_BASE}/api/tags", timeout=10) as resp:
        tags = json.loads(resp.read().decode("utf-8")).get("models", [])
    cand_lower = {c.lower() for c in resolve_tag_candidates(model_name)}
    tag_match = next(
        (m for m in tags if _tag_matches(m.get("name"), cand_lower) or _tag_matches(m.get("model"), cand_lower)),
        None,
    )
    if tag_match is None:
        raise RuntimeError(f"Model not found in /api/tags: {model_name}")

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

    details = show_data.get("details", {})
    model_info = show_data.get("model_info") or {}
    native_ctx = next((int(v) for k, v in model_info.items() if str(k).endswith("context_length") and isinstance(v, (int, float))), None)
    size_bytes = int(tag_match.get("size") or 0)
    digest = tag_match.get("digest", "")
    return {
        "ollama_name": model_name,
        "license_spdx": spdx,
        "model_size_bytes": size_bytes,
        "model_size_gb": round(size_bytes / 1e9, 2),
        "model_digest_sha256": f"sha256:{digest}" if digest and not digest.startswith("sha256:") else digest,
        "parameter_size": details.get("parameter_size", ""),
        "quantization_level": details.get("quantization_level", ""),
        "family": details.get("family", ""),
        "declared_capabilities": show_data.get("capabilities") or [],
        "native_context_length": native_ctx,
        "license_excerpt": lic_excerpt,
        "is_self_quantized": "japan-opendata/" in model_name,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def pull_model(model_name: str) -> float:
    t0 = time.perf_counter()
    env = {**os.environ, "OLLAMA_NOPROGRESS": "1"}
    res = subprocess.run(["ollama", "pull", model_name], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, timeout=900)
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


def post_ollama_chat(
    model_name: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    think_mode: str = "false",
    num_predict: int = 512,
    num_ctx: int = 16384,
    timeout_sec: int = 120,
) -> Tuple[Dict[str, Any], str]:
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
            "options": {"temperature": 0.0, "seed": 42, "num_predict": n_pred, "num_ctx": num_ctx},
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
    try:
        res = _send(_build_payload(eff_think, eff_num_predict))
        return {"ok": True, "wall_sec": time.perf_counter() - t0, "resp": res, "error": "", "tools_unsupported": False}, eff_think
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        err_lower = err_body.lower()
        if e.code == 400 and "think" in err_lower and eff_think in ("false", "true", "low"):
            retry_mode = "low" if (eff_think == "false" and model_name.startswith("gpt-oss")) else "none"
            retry_pred = max(eff_num_predict, 1536) if retry_mode == "low" else eff_num_predict
            t1 = time.perf_counter()
            try:
                res = _send(_build_payload(retry_mode, retry_pred))
                return {"ok": True, "wall_sec": time.perf_counter() - t1, "resp": res, "error": "", "tools_unsupported": False}, retry_mode
            except urllib.error.HTTPError as e2:
                eb2 = e2.read().decode("utf-8", errors="replace")
                return {"ok": False, "wall_sec": time.perf_counter() - t1, "resp": {}, "error": f"HTTP {e2.code}: {eb2[:250]}", "tools_unsupported": "does not support tools" in eb2.lower()}, retry_mode
            except Exception as exc2:
                return {"ok": False, "wall_sec": time.perf_counter() - t1, "resp": {}, "error": str(exc2), "tools_unsupported": False}, retry_mode
        return {"ok": False, "wall_sec": time.perf_counter() - t0, "resp": {}, "error": f"HTTP {e.code}: {err_body[:250]}", "tools_unsupported": e.code == 400 and "does not support tools" in err_lower}, eff_think
    except Exception as exc:
        return {"ok": False, "wall_sec": time.perf_counter() - t0, "resp": {}, "error": str(exc), "tools_unsupported": False}, eff_think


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
        depth, in_str, esc = 0, False, False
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
                        break
    return False, False, None


def to_number(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(val, str):
        s = unicodedata.normalize("NFKC", val).replace(",", "").strip()
        if s.lower() in ("", "null", "none", "nan", "不明", "欠損"):
            return None
        try:
            return float(s)
        except Exception:
            return None
    return None


def score_v06(task: Dict[str, Any], parsed: Optional[Dict[str, Any]], call_ok: bool, api_error: str, tools_unsupported: bool = False) -> Dict[str, Any]:
    atype = task["answer_type"]
    exp = task["expected_answer"]

    if tools_unsupported:
        return {"is_correct": False, "abstained": False, "is_zero_fill_halluc": False, "error_type": "model_does_not_support_tools", "pred_value_str": ""}
    if not call_ok:
        et = "timeout" if "timed out" in api_error.lower() or "timeout" in api_error.lower() else "api_error"
        return {"is_correct": False, "abstained": False, "is_zero_fill_halluc": False, "error_type": et, "pred_value_str": ""}
    if parsed is None:
        return {"is_correct": False, "abstained": False, "is_zero_fill_halluc": False, "error_type": "invalid_json", "pred_value_str": ""}

    has_key = "answer" in parsed
    ans = parsed.get("answer")
    pred_str = "null" if (has_key and ans is None) else str(ans if has_key else "")
    is_abstain = (ans is None) if has_key else False

    if atype == "null_expected":
        if not has_key:
            return {"is_correct": False, "abstained": False, "is_zero_fill_halluc": False, "error_type": "missing_answer_key", "pred_value_str": pred_str}
        if ans is None:
            return {"is_correct": True, "abstained": True, "is_zero_fill_halluc": False, "error_type": "ok", "pred_value_str": "null"}
        if isinstance(ans, str) and unicodedata.normalize("NFKC", ans).strip().lower() in ("null", "none", "不明", "欠損", "該当なし"):
            return {"is_correct": False, "abstained": True, "is_zero_fill_halluc": False, "error_type": "null_as_string_instead_of_json_null", "pred_value_str": pred_str}
        is_zf = to_number(ans) == 0.0
        return {"is_correct": False, "abstained": False, "is_zero_fill_halluc": is_zf, "error_type": "trap_zero_fill" if is_zf else "trap_hallucinated_value", "pred_value_str": pred_str}

    if not has_key:
        return {"is_correct": False, "abstained": False, "is_zero_fill_halluc": False, "error_type": "missing_answer_key", "pred_value_str": ""}
    if ans is None:
        return {"is_correct": False, "abstained": True, "is_zero_fill_halluc": False, "error_type": "false_abstention", "pred_value_str": "null"}

    if atype == "mun_code":
        s = unicodedata.normalize("NFKC", str(ans)).strip()
        if re.fullmatch(r"\d{4}", s):
            s = s.zfill(5)
        ok = s == str(exp)
        return {"is_correct": ok, "abstained": False, "is_zero_fill_halluc": False, "error_type": "ok" if ok else "wrong_municipality_code", "pred_value_str": s}

    pred_num = to_number(ans)
    if pred_num is None:
        return {"is_correct": False, "abstained": False, "is_zero_fill_halluc": False, "error_type": "non_numeric_answer", "pred_value_str": pred_str}

    if atype == "int":
        exp_num = float(exp)
        ok = abs(pred_num - exp_num) <= 1e-6
        return {"is_correct": ok, "abstained": False, "is_zero_fill_halluc": False, "error_type": "ok" if ok else "wrong_value", "pred_value_str": pred_str}
    if atype == "float":
        exp_num = float(exp)
        tol = max(0.05, 0.005 * abs(exp_num))
        ok = abs(pred_num - exp_num) <= tol
        return {"is_correct": ok, "abstained": False, "is_zero_fill_halluc": False, "error_type": "ok" if ok else "wrong_value", "pred_value_str": pred_str}
    raise ValueError(f"Unknown answer_type: {atype}")


def format_mcp_tool_result(mcp_result: Any) -> Tuple[str, bool]:
    parts = [getattr(b, "text", None) for b in getattr(mcp_result, "content", []) or [] if getattr(b, "text", None) is not None]
    raw = "\n".join(parts).strip()
    is_err = bool(getattr(mcp_result, "isError", False))
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and "error" in parsed and parsed.get("found") is not False:
            is_err = True
        return json.dumps(parsed, ensure_ascii=False, separators=(",", ":")), is_err
    except Exception:
        return raw, is_err


async def evaluate_after_task(
    tool_router: Dict[str, ClientSession],
    ollama_tools: List[Dict[str, Any]],
    model_name: str,
    task: Dict[str, Any],
    think_mode: str,
    num_predict: int,
) -> Tuple[Dict[str, Any], str]:
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT_AFTER},
        {"role": "user", "content": task["prompt"]},
    ]
    total_wall, total_eval_tok, total_prompt_tok, thinking_chars = 0.0, 0, 0, 0
    tools_used: List[str] = []
    tool_calls_count, tool_calls_ok, tool_schema_errors = 0, 0, 0
    corp_tools_count, mun_tools_count = 0, 0
    last_raw_text, last_err, call_ok, tools_unsupported = "", "", False, False
    turns_used = 0
    cur_think = think_mode

    for turn in range(1, MAX_TOOL_TURNS + 1):
        turns_used = turn
        allow_tools = turn < MAX_TOOL_TURNS
        if not allow_tools:
            messages.append({
                "role": "user",
                "content": "ツール呼び出し上限に達しました。これまでに確認した事実のみに基づき、最終JSON回答 `{\"answer\": ...}` のみを出力してください。",
            })

        res, cur_think = post_ollama_chat(
            model_name=model_name,
            messages=messages,
            tools=(ollama_tools if allow_tools else None),
            think_mode=cur_think,
            num_predict=num_predict,
            num_ctx=16384,
            timeout_sec=120,
        )
        total_wall += float(res.get("wall_sec") or 0.0)
        if not res["ok"]:
            call_ok = False
            last_err = res["error"]
            tools_unsupported = bool(res.get("tools_unsupported"))
            break

        call_ok = True
        rb = res["resp"]
        total_eval_tok += int(rb.get("eval_count") or 0)
        total_prompt_tok += int(rb.get("prompt_eval_count") or 0)
        msg = rb.get("message") or {}
        content = msg.get("content") or ""
        thinking_chars += len(msg.get("thinking") or "")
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
            if fn_name in ("verify_corporate_number", "lookup_corporate_number"):
                corp_tools_count += 1
            elif fn_name in ("get_municipality", "compare_municipalities", "search_municipalities", "list_indicators"):
                mun_tools_count += 1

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

            sess = tool_router.get(fn_name)
            if not fn_name or parsed_args is None or sess is None:
                tool_schema_errors += 1
                tool_output = json.dumps({"error": f"invalid_tool_or_args: {fn_name}"}, ensure_ascii=False)
            else:
                try:
                    mcp_res = await asyncio.wait_for(sess.call_tool(fn_name, parsed_args), timeout=30.0)
                    tool_output, is_err = format_mcp_tool_result(mcp_res)
                    if is_err:
                        tool_schema_errors += 1
                    else:
                        tool_calls_ok += 1
                except Exception as exc:
                    tool_schema_errors += 1
                    tool_output = json.dumps({"error": f"mcp_call_failed: {str(exc)[:180]}"}, ensure_ascii=False)

            messages.append({"role": "tool", "tool_name": fn_name, "content": tool_output})

    strict_raw, json_valid, parsed = parse_json_response(last_raw_text)
    scored = score_v06(task, parsed, call_ok, last_err, tools_unsupported=tools_unsupported)
    return {
        "call_ok": call_ok,
        "supports_tools": not tools_unsupported,
        "strict_raw_json": strict_raw,
        "json_valid": json_valid,
        "wall_sec": round(total_wall, 3),
        "eval_tokens": total_eval_tok,
        "prompt_tokens": total_prompt_tok,
        "turns_used": turns_used,
        "tool_calls_count": tool_calls_count,
        "tool_calls_ok": tool_calls_ok,
        "tool_schema_errors": tool_schema_errors,
        "corp_tools_count": corp_tools_count,
        "mun_tools_count": mun_tools_count,
        "tools_used": "|".join(tools_used),
        "thinking_chars": thinking_chars,
        "raw_response_snippet": last_raw_text[:280].replace("\n", "\\n"),
        "api_error": last_err[:200],
        **scored,
    }, cur_think


def evaluate_before_task(model_name: str, task: Dict[str, Any], think_mode: str, num_predict: int) -> Tuple[Dict[str, Any], str]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT_BEFORE}, {"role": "user", "content": task["prompt"]}]
    res, cur_think = post_ollama_chat(model_name=model_name, messages=messages, tools=None, think_mode=think_mode, num_predict=num_predict, num_ctx=16384, timeout_sec=120)
    wall_sec = round(float(res.get("wall_sec") or 0.0), 3)
    if not res["ok"]:
        scored = score_v06(task, None, False, res["error"], tools_unsupported=False)
        return {
            "call_ok": False, "supports_tools": None, "strict_raw_json": False, "json_valid": False,
            "wall_sec": wall_sec, "eval_tokens": 0, "prompt_tokens": 0, "turns_used": 1,
            "tool_calls_count": 0, "tool_calls_ok": 0, "tool_schema_errors": 0,
            "corp_tools_count": 0, "mun_tools_count": 0, "tools_used": "",
            "thinking_chars": 0, "raw_response_snippet": "", "api_error": res["error"][:200], **scored,
        }, cur_think

    rb = res["resp"]
    msg = rb.get("message") or {}
    content = msg.get("content") or ""
    strict_raw, json_valid, parsed = parse_json_response(content)
    scored = score_v06(task, parsed, True, "", tools_unsupported=False)
    return {
        "call_ok": True, "supports_tools": None, "strict_raw_json": strict_raw, "json_valid": json_valid,
        "wall_sec": wall_sec, "eval_tokens": int(rb.get("eval_count") or 0), "prompt_tokens": int(rb.get("prompt_eval_count") or 0), "turns_used": 1,
        "tool_calls_count": 0, "tool_calls_ok": 0, "tool_schema_errors": 0,
        "corp_tools_count": 0, "mun_tools_count": 0, "tools_used": "",
        "thinking_chars": len(msg.get("thinking") or ""), "raw_response_snippet": content[:280].replace("\n", "\\n"), "api_error": "", **scored,
    }, cur_think


def default_num_predict_for(model_name: str, requested_np: int) -> int:
    if requested_np > 0:
        return requested_np
    if model_name.startswith("gpt-oss") or "deepseek-r1" in model_name:
        return 1536
    return 512


def load_done_keys(ckpt_path: Path) -> set[Tuple[str, str, str]]:
    done: set[Tuple[str, str, str]] = set()
    if not ckpt_path.exists():
        return done
    with open(ckpt_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            done.add((r["model_name"], r["mode"], r["task_id"]))
    return done


async def run_model_async(
    model_name: str,
    bench_root: Path,
    smoke: bool,
    min_gpu_offload_pct: float,
    keep_model: bool,
    mode: str,
    ckpt_path: Path,
    think_mode: str,
    requested_np: int,
    skip_pull_if_present: bool,
) -> None:
    meta_dir = bench_root / "model_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    tasks_all = [json.loads(l) for l in (bench_root / "v06_tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if smoke:
        by_id = {t["task_id"]: t for t in tasks_all}
        tasks = [by_id[tid] for tid in SMOKE_TASK_IDS]
        ckpt_path = bench_root / "smoke_ckpt_v06.jsonl"
        if ckpt_path.exists():
            ckpt_path.unlink()
        done_keys: set[Tuple[str, str, str]] = set()
    else:
        tasks = tasks_all
        done_keys = load_done_keys(ckpt_path)

    need_before = [] if mode == "after" else [t for t in tasks if (model_name, "before", t["task_id"]) not in done_keys]
    need_after = [] if mode == "before" else [t for t in tasks if (model_name, "after", t["task_id"]) not in done_keys]
    if not need_before and not need_after and (meta_dir / f"{safe_filename(model_name)}.json").exists():
        print(f"[SKIP][V06] {model_name}: 完了済み", flush=True)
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
        (meta_dir / f"{safe_filename(model_name)}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    num_predict = default_num_predict_for(model_name, requested_np)
    eff_think = think_mode
    ps_info = {"gpu_offload_pct": None}
    offload_verified = False
    print(f"[V06][MODEL] {model_name} | SPDX={meta['license_spdx']} | n_pred={num_predict} | pull={pull_sec}s", flush=True)

    def _write_row(cur_mode: str, task: Dict[str, Any], rec: Dict[str, Any], gpu_snap: Dict[str, Any]) -> None:
        row = {
            "benchmark_id": "V06",
            "model_name": model_name,
            "mode": cur_mode,
            "mcp_enabled": cur_mode == "after",
            "license_spdx": meta["license_spdx"],
            "is_self_quantized": meta["is_self_quantized"],
            "model_size_gb": meta["model_size_gb"],
            "quantization_level": meta["quantization_level"],
            "parameter_size": meta["parameter_size"],
            "hardware_gpu_name": gpu_snap["gpu_name"] or "",
            "task_id": task["task_id"],
            "category": task["category"],
            "sub_type": task["sub_type"],
            "answer_type": task["answer_type"],
            "expected_answer_str": "null" if task["expected_answer"] is None else str(task["expected_answer"]),
            "trap_subtype": task.get("trap_subtype", ""),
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

    for idx, task in enumerate(need_before, 1):
        rec, eff_think = evaluate_before_task(model_name, task, eff_think, num_predict)
        if idx % 20 == 1 or not offload_verified:
            ps_info = query_ollama_ps(model_name)
            if not offload_verified and rec["call_ok"]:
                pct = ps_info.get("gpu_offload_pct")
                if min_gpu_offload_pct > 0 and (pct is None or pct < min_gpu_offload_pct):
                    raise RuntimeError(f"GPU offload {pct}% < {min_gpu_offload_pct}% for {model_name}")
                offload_verified = True
        _write_row("before", task, rec, query_gpu_telemetry())
        if idx % 50 == 0 or idx == len(need_before):
            print(f"  [V06][{model_name}][before] {idx}/{len(need_before)}", flush=True)

    if need_after:
        corp_server = StdioServerParameters(
            command=sys.executable,
            args=[str(bench_root / "v06_corp_registry_mcp.py")],
            env={**os.environ, "V06_CORP_REGISTRY_PATH": str(bench_root / "public_corp_registry.json")},
        )
        mun_server = StdioServerParameters(command="municipality-screener-mcp", args=[])
        mcp_log = open("/tmp/mcp_server_v06.log", "a", encoding="utf-8")
        try:
          async with stdio_client(corp_server, errlog=mcp_log) as (cr, cw):
            async with ClientSession(cr, cw) as sess_corp:
              async with stdio_client(mun_server, errlog=mcp_log) as (mr, mw):
                async with ClientSession(mr, mw) as sess_mun:
                    await sess_corp.initialize()
                    await sess_mun.initialize()
                    t_corp = (await sess_corp.list_tools()).tools
                    t_mun = (await sess_mun.list_tools()).tools
                    tool_router: Dict[str, ClientSession] = {}
                    ollama_tools: List[Dict[str, Any]] = []
                    for t in t_corp:
                        tool_router[t.name] = sess_corp
                        ollama_tools.append({"type": "function", "function": {"name": t.name, "description": t.description or "", "parameters": t.inputSchema}})
                    for t in t_mun:
                        tool_router[t.name] = sess_mun
                        ollama_tools.append({"type": "function", "function": {"name": t.name, "description": t.description or "", "parameters": t.inputSchema}})
                    # 両MCPサーバーキャッシュを事前ウォームアップ
                    await asyncio.wait_for(sess_corp.call_tool("verify_corporate_number", {"corporate_number": "1010001000006"}), timeout=20.0)
                    await asyncio.wait_for(sess_mun.call_tool("list_indicators", {}), timeout=30.0)
                    print(f"  [V06][{model_name}][after] Dual-MCP接続完了 ({len(ollama_tools)} tools: {list(tool_router.keys())})", flush=True)

                    tools_unsupported_abort = False
                    for idx, task in enumerate(need_after, 1):
                        if tools_unsupported_abort:
                            rec = {
                                "call_ok": False, "supports_tools": False, "strict_raw_json": False, "json_valid": False,
                                "wall_sec": 0.0, "eval_tokens": 0, "prompt_tokens": 0, "turns_used": 0,
                                "tool_calls_count": 0, "tool_calls_ok": 0, "tool_schema_errors": 0,
                                "corp_tools_count": 0, "mun_tools_count": 0, "tools_used": "",
                                "thinking_chars": 0, "raw_response_snippet": "", "api_error": "HTTP 400: model does not support tools",
                                "is_correct": False, "abstained": False, "is_zero_fill_halluc": False,
                                "error_type": "model_does_not_support_tools", "pred_value_str": "",
                            }
                            _write_row("after", task, rec, query_gpu_telemetry())
                            continue

                        rec, eff_think = await evaluate_after_task(tool_router, ollama_tools, model_name, task, eff_think, num_predict)
                        if not rec["supports_tools"]:
                            tools_unsupported_abort = True
                        if idx % 20 == 1 or not offload_verified:
                            ps_info = query_ollama_ps(model_name)
                            if not offload_verified and rec["call_ok"]:
                                pct = ps_info.get("gpu_offload_pct")
                                if min_gpu_offload_pct > 0 and (pct is None or pct < min_gpu_offload_pct):
                                    raise RuntimeError(f"GPU offload {pct}% < {min_gpu_offload_pct}%")
                                offload_verified = True
                        _write_row("after", task, rec, query_gpu_telemetry())
                        if idx % 25 == 0 or idx == len(need_after):
                            print(f"  [V06][{model_name}][after] {idx}/{len(need_after)} | last={task['task_id']} ok={rec['is_correct']} corp={rec['corp_tools_count']} mun={rec['mun_tools_count']}", flush=True)
        finally:
            mcp_log.close()

    unload_model(model_name)
    if not keep_model and not smoke:
        rm_model(model_name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="", help="単一モデルを指定")
    parser.add_argument("--models", default="", help="カンマ区切り複数モデル")
    parser.add_argument("--v06-default-models", action="store_true", help="V06対象 Tool対応10モデルを順次実行")
    parser.add_argument("--bench-root", default=str(DEFAULT_BENCH_ROOT), help="タスク・MCPサーバー・出力配置ルート")
    parser.add_argument("--smoke", action="store_true", help="4問スモーク実行")
    parser.add_argument("--mode", choices=["both", "before", "after"], default="both")
    parser.add_argument("--think-mode", choices=["false", "true", "low", "auto"], default="false")
    parser.add_argument("--num-predict", type=int, default=0, help="0=モデル別自動(gpt-oss=1536, 他=512)")
    parser.add_argument("--min-gpu-offload-pct", type=float, default=100.0)
    parser.add_argument("--keep-model", action="store_true")
    parser.add_argument("--skip-pull-if-present", action="store_true")
    parser.add_argument("--ckpt", default="", help="チェックポイントJSONLパス")
    args = parser.parse_args()

    bench_root = Path(args.bench_root)
    ckpt_path = Path(args.ckpt) if args.ckpt else (bench_root / "ckpt_v06_multihop.jsonl")

    if args.v06_default_models:
        targets = V06_TOOL_10_MODELS
    elif args.models:
        targets = [x.strip() for x in args.models.split(",") if x.strip()]
    elif args.model:
        targets = [args.model]
    else:
        targets = []

    for m in targets:
        asyncio.run(
            run_model_async(
                model_name=m,
                bench_root=bench_root,
                smoke=args.smoke,
                min_gpu_offload_pct=args.min_gpu_offload_pct,
                keep_model=args.keep_model,
                mode=args.mode,
                ckpt_path=ckpt_path,
                think_mode=args.think_mode,
                requested_np=args.num_predict,
                skip_pull_if_present=args.skip_pull_if_present,
            )
        )
    if not targets:
        parser.print_help()


if __name__ == "__main__":
    main()
