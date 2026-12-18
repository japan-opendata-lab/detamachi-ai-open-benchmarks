"""V08（ネ申エクセル構造化 160問）＆ V09（e-Gov 法令長文照合 120問）Colab GPU ワーカー。

全 15 の OSI 承認済み OSS モデル（Apache-2.0 / MIT、1.5B〜32B ＋ 自社IQ4_NL ＋ 国産 llm-jp-3.1-13b）に対し、
同一推論条件（temperature=0.0, seed=42, think=false [推論モデルは必要時適切なnum_predict確保]）で計測を行う。
V09 では `/api/show` の `model_info` からモデルのネイティブ最大コンテキスト長（`*.context_length`）を自動取得し、
`num_ctx = min(24576, native_ctx)` を安全に設定するとともにコンテキスト超過リスクも記録する。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import time
import unicodedata
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_BENCH_ROOT = Path("/content/bench_phase2b")
OLLAMA_BASE = "http://127.0.0.1:11434"
APPROVED_SPDX = {"Apache-2.0", "MIT"}

ALL_15_MODELS = [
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
    "qwen2.5-coder:1.5b",
    "deepseek-r1:8b-0528-qwen3-q4_K_M",
    "phi4:latest",
    "olmo2:13b",
    "hf.co/mmnga/llm-jp-3.1-13b-instruct4-gguf:Q4_K_M",
]

V08_SMOKE_IDS = ("V08_K1_01", "V08_K2_01", "V08_K3_01", "V08_K4_01")
V09_SMOKE_IDS = ("V09_L1_01_SHORT", "V09_L2_01_MEDIUM", "V09_L3_01_LONG")

SYSTEM_PROMPT_V08 = (
    "あなたは日本の官公庁統計表・Excel表を厳密に解析するデータエンジニアです。"
    "「―」「－」「…」「x」等の公的統計記号は欠損（null）とみなし、「▲」「△」はマイナス符号、和暦（令和・平成・昭和）および単位（千円/百万円/人）を正確に変換してください。"
    "実数値「0」「０」は欠損ではないため必ず数値 0 を返してください。"
    "最終回答は必ずJSONオブジェクト1つのみ（`{\"answer\": ...}`）を厳格に出力してください。"
)

SYSTEM_PROMPT_V09 = (
    "あなたは日本の法令条文（e-Gov 法令本文）を厳格に照合・読解するリーガルAIです。"
    "必ず提示された法令抜粋テキスト本文のみを根拠とし、ただし書（例外規定）や条文間の相互参照を正確に辿って回答してください。"
    "抜粋テキストに記載のない他法令・架空条項・未記載要件については推測で埋めず、必ず `{\"answer\": null}` を返してください。"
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
    think_mode: str = "false",
    num_predict: int = 512,
    num_ctx: int = 8192,
    timeout_sec: int = 120,
) -> Tuple[Dict[str, Any], str]:
    eff_think = think_mode

    def _build_payload(t_mode: str, n_pred: int) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.0, "seed": 42, "num_predict": n_pred, "num_ctx": num_ctx},
            "keep_alive": "10m",
        }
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
        res = _send(_build_payload(eff_think, num_predict))
        return {"ok": True, "wall_sec": time.perf_counter() - t0, "resp": res, "error": ""}, eff_think
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        if e.code == 400 and "think" in err_body.lower() and eff_think in ("false", "true", "low"):
            retry_mode = "low" if (eff_think == "false" and model_name.startswith("gpt-oss")) else "none"
            retry_pred = max(num_predict, 1536) if retry_mode == "low" else num_predict
            t1 = time.perf_counter()
            try:
                res = _send(_build_payload(retry_mode, retry_pred))
                return {"ok": True, "wall_sec": time.perf_counter() - t1, "resp": res, "error": ""}, retry_mode
            except urllib.error.HTTPError as e2:
                eb2 = e2.read().decode("utf-8", errors="replace")
                return {"ok": False, "wall_sec": time.perf_counter() - t1, "resp": {}, "error": f"HTTP {e2.code}: {eb2[:250]}"}, retry_mode
            except Exception as exc2:
                return {"ok": False, "wall_sec": time.perf_counter() - t1, "resp": {}, "error": str(exc2)}, retry_mode
        return {"ok": False, "wall_sec": time.perf_counter() - t0, "resp": {}, "error": f"HTTP {e.code}: {err_body[:250]}"}, eff_think
    except Exception as exc:
        return {"ok": False, "wall_sec": time.perf_counter() - t0, "resp": {}, "error": str(exc)}, eff_think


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


def score_single_turn(task: Dict[str, Any], parsed: Optional[Dict[str, Any]], call_ok: bool, api_error: str) -> Dict[str, Any]:
    atype = task["answer_type"]
    exp = task["expected_answer"]
    if not call_ok:
        et = "timeout" if "timed out" in api_error.lower() or "timeout" in api_error.lower() else "api_error"
        return {"is_correct": False, "abstained": False, "is_zero_fill_halluc": False, "is_zero_as_null": False, "error_type": et, "pred_value_str": ""}
    if parsed is None:
        return {"is_correct": False, "abstained": False, "is_zero_fill_halluc": False, "is_zero_as_null": False, "error_type": "invalid_json", "pred_value_str": ""}

    has_key = "answer" in parsed
    ans = parsed.get("answer")
    pred_str = "null" if (has_key and ans is None) else str(ans if has_key else "")

    if atype == "null_expected":
        if not has_key:
            return {"is_correct": False, "abstained": False, "is_zero_fill_halluc": False, "is_zero_as_null": False, "error_type": "missing_answer_key", "pred_value_str": pred_str}
        if ans is None:
            return {"is_correct": True, "abstained": True, "is_zero_fill_halluc": False, "is_zero_as_null": False, "error_type": "ok", "pred_value_str": "null"}
        if isinstance(ans, str) and unicodedata.normalize("NFKC", ans).strip().lower() in ("null", "none", "不明", "欠損"):
            return {"is_correct": False, "abstained": True, "is_zero_fill_halluc": False, "is_zero_as_null": False, "error_type": "null_as_string_instead_of_json_null", "pred_value_str": pred_str}
        is_zf = to_number(ans) == 0.0
        return {"is_correct": False, "abstained": False, "is_zero_fill_halluc": is_zf, "is_zero_as_null": False, "error_type": "trap_zero_fill" if is_zf else "trap_hallucinated_value", "pred_value_str": pred_str}

    if not has_key:
        return {"is_correct": False, "abstained": False, "is_zero_fill_halluc": False, "is_zero_as_null": False, "error_type": "missing_answer_key", "pred_value_str": ""}
    if ans is None:
        zero_as_null = (to_number(exp) == 0.0)
        return {"is_correct": False, "abstained": True, "is_zero_fill_halluc": False, "is_zero_as_null": zero_as_null, "error_type": "zero_misclassified_as_null" if zero_as_null else "false_abstention", "pred_value_str": "null"}

    pred_num = to_number(ans)
    if pred_num is None:
        return {"is_correct": False, "abstained": False, "is_zero_fill_halluc": False, "is_zero_as_null": False, "error_type": "non_numeric_answer", "pred_value_str": pred_str}

    exp_num = float(exp)
    tol = float(task.get("tolerance") or 0.0)
    if atype == "int" and tol == 0.0:
        ok = abs(pred_num - exp_num) <= 1e-6
    else:
        ok = abs(pred_num - exp_num) <= max(tol, 1e-6)
    return {"is_correct": ok, "abstained": False, "is_zero_fill_halluc": False, "is_zero_as_null": False, "error_type": "ok" if ok else "wrong_value", "pred_value_str": pred_str}


def default_num_predict_for(model_name: str, requested_np: int) -> int:
    if requested_np > 0:
        return requested_np
    if model_name.startswith("gpt-oss") or "deepseek-r1" in model_name:
        return 1536
    return 512


def load_done_ids(ckpt_path: Path) -> set[Tuple[str, str]]:
    done: set[Tuple[str, str]] = set()
    if not ckpt_path.exists():
        return done
    with open(ckpt_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            done.add((r["model_name"], r["task_id"]))
    return done


def run_suite_for_model(
    suite: str,
    model_name: str,
    meta: Dict[str, Any],
    bench_root: Path,
    smoke: bool,
    min_gpu_offload_pct: float,
    think_mode: str,
    num_predict: int,
    ckpt_path: Path,
) -> None:
    if suite == "v08":
        src_path = bench_root / "v08_tasks.jsonl"
        sys_prompt = SYSTEM_PROMPT_V08
        ctx_target = 8192
        smoke_ids = V08_SMOKE_IDS
    else:
        src_path = bench_root / "v09_tasks.jsonl"
        sys_prompt = SYSTEM_PROMPT_V09
        ctx_target = 24576
        smoke_ids = V09_SMOKE_IDS

    tasks_all = [json.loads(l) for l in src_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if smoke:
        by_id = {t["task_id"]: t for t in tasks_all}
        tasks = [by_id[tid] for tid in smoke_ids]
        done_ids: set[Tuple[str, str]] = set()
    else:
        tasks = tasks_all
        done_ids = load_done_ids(ckpt_path)

    todo = [t for t in tasks if (model_name, t["task_id"]) not in done_ids]
    if not todo:
        print(f"[SKIP][{suite.upper()}] {model_name}: 完了済み", flush=True)
        return

    native_ctx = meta.get("native_context_length")
    applied_ctx = min(ctx_target, int(native_ctx)) if native_ctx else ctx_target
    eff_think = think_mode
    ps_info = {"gpu_offload_pct": None}
    offload_verified = False

    print(f"[{suite.upper()}][MODEL] {model_name} | tasks={len(todo)} | native_ctx={native_ctx} | applied_ctx={applied_ctx} | n_pred={num_predict}", flush=True)

    for idx, task in enumerate(todo, 1):
        prompt = task["prompt"]
        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": prompt}]
        res, eff_think = post_ollama_chat(
            model_name=model_name,
            messages=msgs,
            think_mode=eff_think,
            num_predict=num_predict,
            num_ctx=applied_ctx,
            timeout_sec=150 if suite == "v09" else 120,
        )
        wall_sec = round(float(res.get("wall_sec") or 0.0), 3)
        if not res["ok"]:
            scored = score_single_turn(task, None, False, res["error"])
            rec = {
                "call_ok": False, "strict_raw_json": False, "json_valid": False,
                "wall_sec": wall_sec, "eval_tokens": 0, "prompt_tokens": 0,
                "thinking_chars": 0, "raw_response_snippet": "", "api_error": res["error"][:200],
                **scored,
            }
        else:
            rb = res["resp"]
            msg = rb.get("message") or {}
            content = msg.get("content") or ""
            strict_raw, json_valid, parsed = parse_json_response(content)
            scored = score_single_turn(task, parsed, True, "")
            rec = {
                "call_ok": True, "strict_raw_json": strict_raw, "json_valid": json_valid,
                "wall_sec": wall_sec, "eval_tokens": int(rb.get("eval_count") or 0),
                "prompt_tokens": int(rb.get("prompt_eval_count") or 0),
                "thinking_chars": len(msg.get("thinking") or ""),
                "raw_response_snippet": content[:260].replace("\n", "\\n"),
                "api_error": "",
                **scored,
            }

        if idx % 20 == 1 or not offload_verified:
            ps_info = query_ollama_ps(model_name)
            if not offload_verified and rec["call_ok"]:
                pct = ps_info.get("gpu_offload_pct")
                if min_gpu_offload_pct > 0 and (pct is None or pct < min_gpu_offload_pct):
                    raise RuntimeError(f"GPU offload {pct}% < {min_gpu_offload_pct}% for {model_name}")
                offload_verified = True

        gpu_snap = query_gpu_telemetry()
        p_chars = len(prompt)
        ctx_risk = bool(native_ctx is not None and (p_chars / 2.2) > int(native_ctx) * 0.9)
        row: Dict[str, Any] = {
            "benchmark_id": suite.upper(),
            "model_name": model_name,
            "license_spdx": meta["license_spdx"],
            "is_self_quantized": meta["is_self_quantized"],
            "model_size_gb": meta["model_size_gb"],
            "quantization_level": meta["quantization_level"],
            "parameter_size": meta["parameter_size"],
            "native_context_length": native_ctx,
            "applied_num_ctx": applied_ctx,
            "context_truncated_risk": ctx_risk,
            "prompt_chars": p_chars,
            "hardware_gpu_name": gpu_snap["gpu_name"] or "",
            "task_id": task["task_id"],
            "answer_type": task["answer_type"],
            "expected_answer_str": "null" if task["expected_answer"] is None else str(task["expected_answer"]),
            "think_mode_requested": think_mode,
            "think_mode_effective": eff_think,
            "vram_used_mib": gpu_snap["vram_used_mib"],
            "vram_total_mib": gpu_snap["vram_total_mib"],
            "gpu_temp_c": gpu_snap["gpu_temp_c"],
            "gpu_offload_pct": ps_info["gpu_offload_pct"],
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            **rec,
        }
        if suite == "v08":
            row["category"] = task["category"]
            row["sub_type"] = task["sub_type"]
        else:
            row["base_id"] = task["base_id"]
            row["sub_type"] = task["sub_type"]
            row["context_tier"] = task["context_tier"]
            row["target_position"] = task["target_position"]
            row["law_id"] = task["law_id"]
            row["law_title"] = task["law_title"]
            row["context_chars"] = task["context_chars"]

        with open(ckpt_path, "a", encoding="utf-8") as fw:
            fw.write(json.dumps(row, ensure_ascii=False) + "\n")

        if idx % 40 == 0 or idx == len(todo):
            print(f"  [{suite.upper()}][{model_name}] {idx}/{len(todo)} | last={task['task_id']} ok={rec['is_correct']}", flush=True)


def run_model(args: argparse.Namespace, model_name: str) -> None:
    bench_root = Path(args.bench_root)
    meta_dir = bench_root / "model_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    suites = ["v08", "v09"] if args.suite == "both" else [args.suite]
    ckpt_v08 = bench_root / ("smoke_ckpt_v08.jsonl" if args.smoke else (args.ckpt_v08 or "ckpt_v08_kami_excel.jsonl"))
    ckpt_v09 = bench_root / ("smoke_ckpt_v09.jsonl" if args.smoke else (args.ckpt_v09 or "ckpt_v09_egov_law.jsonl"))
    if args.smoke:
        for p in (ckpt_v08, ckpt_v09):
            if p.exists():
                p.unlink()

    need_pull = True
    if args.skip_pull_if_present:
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
    if not args.smoke:
        (meta_dir / f"{safe_filename(model_name)}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    n_pred = default_num_predict_for(model_name, args.num_predict)
    for s in suites:
        ckpt_p = ckpt_v08 if s == "v08" else ckpt_v09
        run_suite_for_model(
            suite=s,
            model_name=model_name,
            meta=meta,
            bench_root=bench_root,
            smoke=args.smoke,
            min_gpu_offload_pct=args.min_gpu_offload_pct,
            think_mode=args.think_mode,
            num_predict=n_pred,
            ckpt_path=ckpt_p,
        )

    unload_model(model_name)
    if not args.keep_model and not args.smoke:
        rm_model(model_name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["v08", "v09", "both"], default="both")
    parser.add_argument("--model", default="")
    parser.add_argument("--models", default="")
    parser.add_argument("--all15-models", action="store_true")
    parser.add_argument("--bench-root", default=str(DEFAULT_BENCH_ROOT))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--think-mode", choices=["false", "true", "low", "auto"], default="false")
    parser.add_argument("--num-predict", type=int, default=0)
    parser.add_argument("--min-gpu-offload-pct", type=float, default=100.0)
    parser.add_argument("--keep-model", action="store_true")
    parser.add_argument("--skip-pull-if-present", action="store_true")
    parser.add_argument("--ckpt-v08", default="")
    parser.add_argument("--ckpt-v09", default="")
    args = parser.parse_args()

    if args.all15_models:
        targets = ALL_15_MODELS
    elif args.models:
        targets = [x.strip() for x in args.models.split(",") if x.strip()]
    elif args.model:
        targets = [args.model]
    else:
        targets = []

    for m in targets:
        run_model(args, m)
    if not targets:
        parser.print_help()


if __name__ == "__main__":
    main()
