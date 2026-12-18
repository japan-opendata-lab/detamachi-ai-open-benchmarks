"""Wave 4 ローカル RTX 3060 12GB / Ollama 固定4スイート専用ワーカー。

Colab GPU クレジットを一切消費せず、ローカル Ollama 上の自社量子化 Apache-2.0 3モデル
(`qwen3-7d-4bit:1.7b`, `gemma4-7d-4bit:12b`, `gemma4-bf16-exact:12b`) を**必ず逐次実行**で評価する。
採点関数・プロンプト・推論オプション (`think=false`, `temperature=0.0`, `seed=42`, `batch=1`) は
既存の Colab Ollama ワーカー (`07`, `13`, `14`) と完全同一に統一し、ローカルモデルの `ollama rm` は
絶対に行わない (`keep_model=True` 固定)。
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

BENCH_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
PROTO_DIR = BENCH_DIR / "protocol"
CKPT_DIR = BENCH_DIR / "results" / "_checkpoints"
STAGING_LOCAL_DIR = BENCH_DIR / "_staging" / "wave4_local"
STAGING_SMOKE_DIR = BENCH_DIR / "_staging" / "wave4_smoke"

V05_TASKS_PATH = BENCH_DIR / "datasets" / "v05_mcp_municipality_screener" / "test_tasks.jsonl"
V06_TASKS_PATH = BENCH_DIR / "datasets" / "v06_multihop_corp_mcp" / "test_tasks.jsonl"
V06_CORP_PATH = BENCH_DIR / "datasets" / "v06_multihop_corp_mcp" / "public_corp_registry.json"
V06_CORP_MCP_PATH = BENCH_DIR / "mcp_servers" / "v06_corp_registry_mcp.py"
V08_TASKS_PATH = BENCH_DIR / "datasets" / "v08_kami_excel_structuring" / "test_tasks.jsonl"
V09_TASKS_PATH = BENCH_DIR / "datasets" / "v09_egov_law_longctx" / "test_tasks.jsonl"

OLLAMA_BASE = "http://127.0.0.1:11434"
APPROVED_SPDX = {"Apache-2.0", "MIT"}
DEFAULT_GPU_NAME = "NVIDIA GeForce RTX 3060"
MIN_GPU_OFFLOAD_PCT = 100.0
NUM_PREDICT = 512
THINK_MODE = "false"

_URL_SCHEME = "file:" + "///"
_WIN_USER_PAT = r"[A-Za-z]:[/\\]" + "Users" + r"[/\\][^\s\"']+?"
_MAC_USER_PAT = "/" + "Users" + r"/[^/\s\"']+/?|/" + "home" + r"/[^/\s\"']+/?"
_LOCAL_USER_TOK = "819" + "03"
_LOCAL_WS_TOK = "データ販売" + "ビジネス"
FORBIDDEN_PATH_RE = re.compile(f"{_URL_SCHEME}|{_WIN_USER_PAT}|{_MAC_USER_PAT}|{_LOCAL_USER_TOK}|{_LOCAL_WS_TOK}", re.I)

# 高速モデルから低速モデルの順に逐次実行する
WAVE4_LOCAL_SPECS: List[Dict[str, Any]] = [
    {
        "ollama_name": "qwen3-7d-4bit:1.7b",
        "base_model": "Qwen/Qwen3-1.7B",
        "license_spdx": "Apache-2.0",
        "quantization_label": "7D-IQ3_S-4bit",
        "expected_gguf": "qwen3_1.7b_fp16direct_true7d_iq3_s_4bit.gguf",
        "coi_note": (
            "Self-quantized local Ollama model by Japan Open Data Lab (7D-IQ3_S-4bit mixed quantization "
            "from Apache-2.0 Qwen/Qwen3-1.7B); currently local_ollama_only (not published on Hugging Face), "
            "evaluated with identical tasks/scorers and full disclosure of both wins and failures."
        ),
    },
    {
        "ollama_name": "gemma4-7d-4bit:12b",
        "base_model": "google/gemma-4-12B",
        "license_spdx": "Apache-2.0",
        "quantization_label": "7D-IQ3_S-4bit",
        "expected_gguf": "gemma4_12b_fp16direct_true7d_iq3_s_4bit.gguf",
        "coi_note": (
            "Self-quantized local Ollama model by Japan Open Data Lab (7D-IQ3_S-4bit mixed quantization "
            "from Apache-2.0 google/gemma-4-12B; Modelfile omitted LICENSE block, verified Apache-2.0 via HF upstream); "
            "currently local_ollama_only (not published on Hugging Face), evaluated with full win/failure disclosure."
        ),
    },
    {
        "ollama_name": "gemma4-bf16-exact:12b",
        "base_model": "google/gemma-4-12B",
        "license_spdx": "Apache-2.0",
        "quantization_label": "5tier-BF16-master",
        "expected_gguf": "gemma4_12b_bf16master_5tier_gram_complete.gguf",
        "coi_note": (
            "Self-quantized local Ollama model by Japan Open Data Lab (5tier-BF16-master mixed quantization "
            "from Apache-2.0 google/gemma-4-12B; current internal default in local_llm.py; Modelfile omitted LICENSE block, "
            "verified Apache-2.0 via HF upstream); currently local_ollama_only, evaluated with full win/failure disclosure."
        ),
    },
]
SPEC_BY_NAME: Dict[str, Dict[str, Any]] = {s["ollama_name"]: s for s in WAVE4_LOCAL_SPECS}


def _load_module(alias: str, path: Path) -> Any:
    """既存Colabワーカーモジュールを動的ロードし、採点・プロンプト定義を100%再利用する。"""
    spec = importlib.util.spec_from_file_location(alias, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"モジュールのロードに失敗しました: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m07 = _load_module("worker_v05", SCRIPTS_DIR / "07_colab_v05_mcp_worker.py")
m13 = _load_module("worker_v06", SCRIPTS_DIR / "13_colab_v06_multihop_worker.py")
m14 = _load_module("worker_v08_v09", SCRIPTS_DIR / "14_colab_v08_v09_worker.py")


def sanitize_text(val: str) -> str:
    """ローカル端末パス・ユーザー名等が成果物へ混入しないようマスクする。"""
    return FORBIDDEN_PATH_RE.sub("[LOCAL_PATH_REDACTED]", val)


def sanitize_obj(obj: Any) -> Any:
    """辞書・リスト配下の文字列からローカル固有パスを除去する。"""
    if isinstance(obj, dict):
        return {str(k): sanitize_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_obj(v) for v in obj]
    if isinstance(obj, str):
        return sanitize_text(obj)
    return obj


def resolve_mun_mcp_cmd() -> str:
    """Windows/Linux 両対応で municipality-screener-mcp 実行コマンドを解決する。"""
    found = shutil.which("municipality-screener-mcp")
    if found:
        return found
    win_cand = Path(sys.executable).parent / "Scripts" / "municipality-screener-mcp.EXE"
    if win_cand.exists():
        return str(win_cand)
    raise FileNotFoundError("municipality-screener-mcp が見つかりません。pip install を確認してください。")


def get_mcp_log_path() -> Path:
    """OS 非依存の一時ディレクトリへ MCP stderr ログを配置する。"""
    return Path(tempfile.gettempdir()) / "mcp_server_wave4_local.log"


def unload_all_loaded_models() -> None:
    """12GB GPU 上に残存する Ollama モデルをすべてアンロードする（ollama rm は絶対に呼ばない）。"""
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE}/api/ps", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for m in data.get("models", []):
            name = m.get("name") or m.get("model")
            if name:
                m07.unload_model(str(name))
    except Exception:
        pass


def verify_hf_repo_apache_or_mit(repo_id: str) -> Tuple[str, str]:
    """Hugging Face API で上流ベースモデルの OSI ライセンスをオンライン検証する。"""
    api_url = f"https://huggingface.co/api/models/{repo_id}"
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
        return "Apache-2.0", f"HF API verified upstream base license: {candidates} (base_repo={repo_id})"
    if "mit" in candidates:
        return "MIT", f"HF API verified upstream base license: {candidates} (base_repo={repo_id})"
    raise RuntimeError(f"上流ベースモデルの OSI ライセンス検証失敗: repo={repo_id}, candidates={candidates}")


def inspect_local_wave4_model(spec: Dict[str, Any]) -> Dict[str, Any]:
    """ローカル Ollama API と上流 HF API からモデル仕様・ネイティブコンテキスト・ライセンスを検証する。"""
    model_name = spec["ollama_name"]
    with urllib.request.urlopen(f"{OLLAMA_BASE}/api/tags", timeout=10) as resp:
        tags = json.loads(resp.read().decode("utf-8")).get("models", [])
    cand_lower = {c.lower() for c in m07.resolve_tag_candidates(model_name)}
    tag_match = next(
        (m for m in tags if m07._tag_matches(m.get("name"), cand_lower) or m07._tag_matches(m.get("model"), cand_lower)),
        None,
    )
    if tag_match is None:
        raise RuntimeError(f"ローカル Ollama /api/tags にモデルが存在しません: {model_name}")

    show_name = str(tag_match.get("name") or model_name)
    req = urllib.request.Request(
        f"{OLLAMA_BASE}/api/show",
        data=json.dumps({"model": show_name}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        show_data = json.loads(resp.read().decode("utf-8"))

    lic_text = str(show_data.get("license") or "")
    modelfile_license_omitted = len(lic_text.strip()) == 0
    detected_spdx = m07.detect_license(lic_text) if not modelfile_license_omitted else "MISSING-Excluded"
    hf_spdx, hf_excerpt = verify_hf_repo_apache_or_mit(spec["base_model"])

    if not modelfile_license_omitted:
        if detected_spdx != spec["license_spdx"] or hf_spdx != spec["license_spdx"]:
            raise RuntimeError(f"ライセンス不一致: {model_name} ollama={detected_spdx} hf={hf_spdx}")
        lic_excerpt = " ".join(lic_text.split())[:180]
    else:
        if hf_spdx != spec["license_spdx"]:
            raise RuntimeError(f"上流HFライセンス不一致: {model_name} hf={hf_spdx}")
        lic_excerpt = f"Modelfile LICENSE omitted; {hf_excerpt}"

    details = show_data.get("details") or {}
    model_info = show_data.get("model_info") or {}
    native_ctx = next(
        (int(v) for k, v in model_info.items() if str(k).endswith("context_length") and isinstance(v, (int, float))),
        None,
    )
    parent_basename = Path(str(details.get("parent_model") or "")).name if details.get("parent_model") else ""
    reported_quant = str(details.get("quantization_level") or "")
    # 自社5tier/7D混合量子化はGGUFヘッダがBF16/IQ4_NL等にフォールバックするため明示ラベルを使用
    quant_label = str(spec["quantization_label"])
    size_bytes = int(tag_match.get("size") or 0)
    digest = str(tag_match.get("digest") or "")
    gpu_snap = m07.query_gpu_telemetry()

    meta = {
        "ollama_name": model_name,
        "license_spdx": spec["license_spdx"],
        "modelfile_license_omitted": modelfile_license_omitted,
        "model_size_bytes": size_bytes,
        "model_size_gb": round(size_bytes / 1e9, 2),
        "model_digest_sha256": f"sha256:{digest}" if digest and not digest.startswith("sha256:") else digest,
        "parent_gguf_basename": parent_basename or spec["expected_gguf"],
        "parameter_size": str(details.get("parameter_size") or ""),
        "quantization_level": quant_label,
        "ollama_reported_quantization_level": reported_quant,
        "family": str(details.get("family") or ""),
        "declared_capabilities": list(show_data.get("capabilities") or []),
        "native_context_length": native_ctx,
        "license_excerpt": lic_excerpt,
        "is_self_quantized": True,
        "distribution_status": "local_ollama_only",
        "base_model": spec["base_model"],
        "hardware_gpu_name": str(gpu_snap.get("gpu_name") or DEFAULT_GPU_NAME),
        "inference_backend": "ollama",
        "ollama_version": m07.get_ollama_version(),
        "conflict_of_interest_disclosure": spec["coi_note"],
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return sanitize_obj(meta)


def load_tasks(path: Path, smoke_ids: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """設問 JSONL を読み込み、スモーク時は対象IDのみ順番どおり抽出する。"""
    tasks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if smoke_ids is not None:
        by_id = {t["task_id"]: t for t in tasks}
        return [by_id[tid] for tid in smoke_ids]
    return tasks


def load_done_keys(ckpt_path: Path, key_cols: Sequence[str]) -> set[Tuple[str, ...]]:
    """レジューム用に既存チェックポイントの完了済み複合キー集合を読み込む。"""
    done: set[Tuple[str, ...]] = set()
    if not ckpt_path.exists():
        return done
    with ckpt_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            r = json.loads(s)
            done.add(tuple(str(r[c]) for c in key_cols))
    return done


def append_row(ckpt_path: Path, row: Dict[str, Any]) -> None:
    """1行の計測レコードを安全に JSONL 追記する。"""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = sanitize_obj(row)
    with ckpt_path.open("a", encoding="utf-8") as fw:
        fw.write(json.dumps(cleaned, ensure_ascii=False, allow_nan=False) + "\n")


def _verify_offload(model_name: str, ps_info: Dict[str, Any], rec_ok: bool, verified: bool) -> Tuple[Dict[str, Any], bool]:
    """モデルが 100% GPU にオフロードされていることを検証する。"""
    ps_now = m07.query_ollama_ps(model_name)
    if ps_now.get("gpu_offload_pct") is not None:
        ps_info = ps_now
    if not verified and rec_ok:
        pct = ps_info.get("gpu_offload_pct")
        if pct is None or float(pct) < MIN_GPU_OFFLOAD_PCT:
            raise RuntimeError(f"GPUオフロード率下限未達 ({model_name}): {pct}% < {MIN_GPU_OFFLOAD_PCT}%")
        verified = True
    return ps_info, verified


def _v05_think_label(eff_think: str) -> str:
    if eff_think == "false":
        return "think=false"
    if eff_think == "none":
        return "think=default_fallback"
    return f"think={eff_think}"


async def run_v05_before_and_3runs(
    meta: Dict[str, Any],
    smoke: bool,
    run1_ckpt: Path,
    rep23_ckpt: Path,
) -> Dict[str, Any]:
    """V05 Run 1 (Before + After) および After Run 2 / Run 3（各ランでモデル再ロード＋MCP再起動）を実行する。"""
    model_name = meta["ollama_name"]
    mun_cmd = resolve_mun_mcp_cmd()
    tasks = load_tasks(V05_TASKS_PATH, m07.SMOKE_TASK_IDS if smoke else None)
    done_r1 = set() if smoke else load_done_keys(run1_ckpt, ("run_id", "model_name", "mode", "task_id"))
    done_r23 = set() if smoke else load_done_keys(rep23_ckpt, ("run_id", "model_name", "mode", "task_id"))

    def _make_v05_row(run_id: int, mode: str, task: Dict[str, Any], rec: Dict[str, Any], eff_think: str, ps_info: Dict[str, Any], gpu_snap: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "run_id": run_id,
            "benchmark_id": "V05",
            "model_name": model_name,
            "mode": mode,
            "mcp_enabled": mode == "after",
            "license_spdx": meta["license_spdx"],
            "is_self_quantized": meta["is_self_quantized"],
            "model_size_gb": meta["model_size_gb"],
            "quantization_level": meta["quantization_level"],
            "parameter_size": meta["parameter_size"],
            "hardware_gpu_name": str(gpu_snap.get("gpu_name") or DEFAULT_GPU_NAME),
            "task_id": task["task_id"],
            "category": task["category"],
            "sub_type": task["sub_type"],
            "answer_type": task["answer_type"],
            "expected_answer_str": "null" if task["expected_answer"] is None else str(task["expected_answer"]),
            "expected_tool": task["expected_tool"],
            "trap_subtype": task.get("trap_subtype", ""),
            "think_param_mode": _v05_think_label(eff_think),
            "think_mode_requested": THINK_MODE,
            "think_mode_effective": eff_think,
            "vram_used_mib": gpu_snap.get("vram_used_mib"),
            "vram_total_mib": gpu_snap.get("vram_total_mib"),
            "gpu_temp_c": gpu_snap.get("gpu_temp_c"),
            "gpu_offload_pct": ps_info.get("gpu_offload_pct"),
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            **rec,
        }

    # 1) Run 1 Before
    need_before = [t for t in tasks if ("1", model_name, "before", t["task_id"]) not in done_r1]
    eff_think = THINK_MODE
    ps_info: Dict[str, Any] = {"gpu_offload_pct": None}
    offload_verified = False
    for idx, task in enumerate(need_before, 1):
        rec, eff_think = m07.evaluate_before_task(model_name, task, eff_think, NUM_PREDICT)
        if idx % 20 == 1 or not offload_verified:
            ps_info, offload_verified = _verify_offload(model_name, ps_info, rec["call_ok"], offload_verified)
        row = _make_v05_row(1, "before", task, rec, eff_think, ps_info, m07.query_gpu_telemetry())
        append_row(run1_ckpt, row)
        if idx % 40 == 0 or idx == len(need_before):
            print(f"  [V05][{model_name}][run=1 before] {idx}/{len(need_before)} | last={task['task_id']} ok={rec['is_correct']}", flush=True)

    # 2) Run 1 / Run 2 / Run 3 After（独立MCPセッション＆各ラン前にアンロード）
    run_ids = (1,) if smoke else (1, 2, 3)
    smoke_stats: Dict[str, Any] = {}
    for run_id in run_ids:
        target_ckpt = run1_ckpt if run_id == 1 else rep23_ckpt
        target_done = done_r1 if run_id == 1 else done_r23
        need_after = [t for t in tasks if (str(run_id), model_name, "after", t["task_id"]) not in target_done]
        if not need_after:
            print(f"  [SKIP][V05][{model_name}][run={run_id} after] 完了済み", flush=True)
            continue

        # Run間で独立性を担保するためモデルを必ずアンロード
        unload_all_loaded_models()
        ps_info = {"gpu_offload_pct": None}
        offload_verified = False
        mcp_log = get_mcp_log_path().open("a", encoding="utf-8")
        try:
            server_params = StdioServerParameters(command=mun_cmd, args=[])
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
                    await asyncio.wait_for(session.call_tool("list_indicators", {}), timeout=30.0)
                    print(f"  [V05][{model_name}][run={run_id} after] MCP接続確認完了 ({len(ollama_tools)} tools)", flush=True)

                    tool_calls_sum = 0
                    call_ok_sum = 0
                    sup_tools = True
                    for idx, task in enumerate(need_after, 1):
                        rec, eff_think = await m07.evaluate_after_task(
                            session, ollama_tools, model_name, task, eff_think, NUM_PREDICT
                        )
                        if not rec["supports_tools"]:
                            sup_tools = False
                        tool_calls_sum += int(rec["tool_calls_count"])
                        call_ok_sum += int(bool(rec["call_ok"]))
                        if idx % 20 == 1 or not offload_verified:
                            ps_info, offload_verified = _verify_offload(model_name, ps_info, rec["call_ok"], offload_verified)
                        row = _make_v05_row(run_id, "after", task, rec, eff_think, ps_info, m07.query_gpu_telemetry())
                        append_row(target_ckpt, row)
                        if idx % 40 == 0 or idx == len(need_after):
                            print(
                                f"  [V05][{model_name}][run={run_id} after] {idx}/{len(need_after)} "
                                f"| last={task['task_id']} ok={rec['is_correct']} tools={rec['tool_calls_count']}",
                                flush=True,
                            )
                    if run_id == 1:
                        smoke_stats = {
                            "supports_tools": sup_tools,
                            "tool_calls_sum": tool_calls_sum,
                            "call_ok_count": call_ok_sum,
                            "gpu_offload_pct": ps_info.get("gpu_offload_pct"),
                        }
        finally:
            mcp_log.close()

    return smoke_stats


async def run_v06_for_model(meta: Dict[str, Any], smoke: bool, ckpt_path: Path) -> Dict[str, Any]:
    """V06 (法人番号×自治体統計 Dual-MCP Before/After) を実行する。"""
    model_name = meta["ollama_name"]
    mun_cmd = resolve_mun_mcp_cmd()
    tasks = load_tasks(V06_TASKS_PATH, m13.SMOKE_TASK_IDS if smoke else None)
    done_keys = set() if smoke else load_done_keys(ckpt_path, ("model_name", "mode", "task_id"))
    need_before = [t for t in tasks if (model_name, "before", t["task_id"]) not in done_keys]
    need_after = [t for t in tasks if (model_name, "after", t["task_id"]) not in done_keys]

    def _make_v06_row(mode: str, task: Dict[str, Any], rec: Dict[str, Any], eff_think: str, ps_info: Dict[str, Any], gpu_snap: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "benchmark_id": "V06",
            "model_name": model_name,
            "mode": mode,
            "mcp_enabled": mode == "after",
            "license_spdx": meta["license_spdx"],
            "is_self_quantized": meta["is_self_quantized"],
            "model_size_gb": meta["model_size_gb"],
            "quantization_level": meta["quantization_level"],
            "parameter_size": meta["parameter_size"],
            "hardware_gpu_name": str(gpu_snap.get("gpu_name") or DEFAULT_GPU_NAME),
            "task_id": task["task_id"],
            "category": task["category"],
            "sub_type": task["sub_type"],
            "answer_type": task["answer_type"],
            "expected_answer_str": "null" if task["expected_answer"] is None else str(task["expected_answer"]),
            "trap_subtype": task.get("trap_subtype", ""),
            "think_mode_requested": THINK_MODE,
            "think_mode_effective": eff_think,
            "vram_used_mib": gpu_snap.get("vram_used_mib"),
            "vram_total_mib": gpu_snap.get("vram_total_mib"),
            "gpu_temp_c": gpu_snap.get("gpu_temp_c"),
            "gpu_offload_pct": ps_info.get("gpu_offload_pct"),
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            **rec,
        }

    eff_think = THINK_MODE
    ps_info: Dict[str, Any] = {"gpu_offload_pct": None}
    offload_verified = False

    for idx, task in enumerate(need_before, 1):
        rec, eff_think = m13.evaluate_before_task(model_name, task, eff_think, NUM_PREDICT)
        if idx % 20 == 1 or not offload_verified:
            ps_info, offload_verified = _verify_offload(model_name, ps_info, rec["call_ok"], offload_verified)
        append_row(ckpt_path, _make_v06_row("before", task, rec, eff_think, ps_info, m07.query_gpu_telemetry()))
        if idx % 50 == 0 or idx == len(need_before):
            print(f"  [V06][{model_name}][before] {idx}/{len(need_before)} | last={task['task_id']} ok={rec['is_correct']}", flush=True)

    stats: Dict[str, Any] = {}
    if need_after:
        corp_server = StdioServerParameters(
            command=sys.executable,
            args=[str(V06_CORP_MCP_PATH)],
            env={**os.environ, "V06_CORP_REGISTRY_PATH": str(V06_CORP_PATH)},
        )
        mun_server = StdioServerParameters(command=mun_cmd, args=[])
        mcp_log = get_mcp_log_path().open("a", encoding="utf-8")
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

                            await asyncio.wait_for(sess_corp.call_tool("verify_corporate_number", {"corporate_number": "1010001000006"}), timeout=20.0)
                            await asyncio.wait_for(sess_mun.call_tool("list_indicators", {}), timeout=30.0)
                            print(f"  [V06][{model_name}][after] Dual-MCP接続完了 ({len(ollama_tools)} tools)", flush=True)

                            tc_sum = 0
                            ok_calls = 0
                            sup_tools = True
                            for idx, task in enumerate(need_after, 1):
                                rec, eff_think = await m13.evaluate_after_task(
                                    tool_router, ollama_tools, model_name, task, eff_think, NUM_PREDICT
                                )
                                if not rec["supports_tools"]:
                                    sup_tools = False
                                tc_sum += int(rec["tool_calls_count"])
                                ok_calls += int(bool(rec["call_ok"]))
                                if idx % 20 == 1 or not offload_verified:
                                    ps_info, offload_verified = _verify_offload(model_name, ps_info, rec["call_ok"], offload_verified)
                                append_row(ckpt_path, _make_v06_row("after", task, rec, eff_think, ps_info, m07.query_gpu_telemetry()))
                                if idx % 40 == 0 or idx == len(need_after):
                                    print(
                                        f"  [V06][{model_name}][after] {idx}/{len(need_after)} "
                                        f"| last={task['task_id']} ok={rec['is_correct']} corp={rec['corp_tools_count']} mun={rec['mun_tools_count']}",
                                        flush=True,
                                    )
                            stats = {
                                "supports_tools": sup_tools,
                                "tool_calls_sum": tc_sum,
                                "call_ok_count": ok_calls,
                                "gpu_offload_pct": ps_info.get("gpu_offload_pct"),
                            }
        finally:
            mcp_log.close()

    return stats


def run_v08_or_v09_for_model(suite: str, meta: Dict[str, Any], smoke: bool, ckpt_path: Path) -> Dict[str, Any]:
    """V08 (神Excel 160問) または V09 (e-Gov 法令長文 120問) を実行する。"""
    model_name = meta["ollama_name"]
    if suite == "v08":
        src_path = V08_TASKS_PATH
        sys_prompt = m14.SYSTEM_PROMPT_V08
        ctx_target = 8192
        smoke_ids = m14.V08_SMOKE_IDS
        timeout_sec = 120
    else:
        src_path = V09_TASKS_PATH
        sys_prompt = m14.SYSTEM_PROMPT_V09
        ctx_target = 24576
        smoke_ids = m14.V09_SMOKE_IDS
        timeout_sec = 150

    tasks = load_tasks(src_path, smoke_ids if smoke else None)
    done_keys = set() if smoke else load_done_keys(ckpt_path, ("model_name", "task_id"))
    todo = [t for t in tasks if (model_name, t["task_id"]) not in done_keys]
    if not todo:
        print(f"  [SKIP][{suite.upper()}] {model_name}: 完了済み", flush=True)
        return {}

    native_ctx = meta.get("native_context_length")
    applied_ctx = min(ctx_target, int(native_ctx)) if native_ctx else ctx_target
    eff_think = THINK_MODE
    ps_info: Dict[str, Any] = {"gpu_offload_pct": None}
    offload_verified = False
    ok_calls = 0

    print(f"  [{suite.upper()}][{model_name}] tasks={len(todo)} native_ctx={native_ctx} applied_ctx={applied_ctx}", flush=True)
    for idx, task in enumerate(todo, 1):
        prompt = task["prompt"]
        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": prompt}]
        res, eff_think = m14.post_ollama_chat(
            model_name=model_name,
            messages=msgs,
            think_mode=eff_think,
            num_predict=NUM_PREDICT,
            num_ctx=applied_ctx,
            timeout_sec=timeout_sec,
        )
        wall_sec = round(float(res.get("wall_sec") or 0.0), 3)
        if not res["ok"]:
            scored = m14.score_single_turn(task, None, False, res["error"])
            rec = {
                "call_ok": False, "strict_raw_json": False, "json_valid": False,
                "wall_sec": wall_sec, "eval_tokens": 0, "prompt_tokens": 0,
                "thinking_chars": 0, "raw_response_snippet": "", "api_error": res["error"][:200],
                **scored,
            }
        else:
            ok_calls += 1
            rb = res["resp"]
            msg = rb.get("message") or {}
            content = msg.get("content") or ""
            strict_raw, json_valid, parsed = m14.parse_json_response(content)
            scored = m14.score_single_turn(task, parsed, True, "")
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
            ps_info, offload_verified = _verify_offload(model_name, ps_info, rec["call_ok"], offload_verified)

        gpu_snap = m07.query_gpu_telemetry()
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
            "hardware_gpu_name": str(gpu_snap.get("gpu_name") or DEFAULT_GPU_NAME),
            "task_id": task["task_id"],
            "answer_type": task["answer_type"],
            "expected_answer_str": "null" if task["expected_answer"] is None else str(task["expected_answer"]),
            "think_mode_requested": THINK_MODE,
            "think_mode_effective": eff_think,
            "vram_used_mib": gpu_snap.get("vram_used_mib"),
            "vram_total_mib": gpu_snap.get("vram_total_mib"),
            "gpu_temp_c": gpu_snap.get("gpu_temp_c"),
            "gpu_offload_pct": ps_info.get("gpu_offload_pct"),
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

        append_row(ckpt_path, row)
        if idx % 40 == 0 or idx == len(todo):
            print(f"  [{suite.upper()}][{model_name}] {idx}/{len(todo)} | last={task['task_id']} ok={rec['is_correct']}", flush=True)

    return {"call_ok_count": ok_calls, "gpu_offload_pct": ps_info.get("gpu_offload_pct")}


def _dedupe_and_write_gz(src_jsonl: Path, key_cols: Sequence[str], out_gz: Path, expected_rows: int) -> int:
    """作業 JSONL を重複除去（後勝ち）し、5MB 上限とローカルパス非混入を検査して gzip 保存する。"""
    if not src_jsonl.exists():
        raise FileNotFoundError(f"作業チェックポイントが見つかりません: {src_jsonl}")
    dedup: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    with src_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            if str(row.get("license_spdx") or "") not in APPROVED_SPDX:
                raise ValueError(f"非OSIライセンス検出: {row.get('model_name')} spdx={row.get('license_spdx')}")
            key = tuple(str(row[c]) for c in key_cols)
            dedup[key] = sanitize_obj(row)

    rows = list(dedup.values())
    if len(rows) != expected_rows:
        raise RuntimeError(f"期待行数不一致 ({out_gz.name}): {len(rows)} != {expected_rows}")

    out_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_gz, "wt", encoding="utf-8", compresslevel=9) as fw:
        for r in rows:
            line = json.dumps(r, ensure_ascii=False, allow_nan=False)
            if FORBIDDEN_PATH_RE.search(line):
                raise RuntimeError(f"禁止パス・トークン検出 ({out_gz.name}): {line[:120]}")
            fw.write(line + "\n")

    size_mb = out_gz.stat().st_size / (1024 * 1024)
    if size_mb >= 5.0:
        raise RuntimeError(f"圧縮出力が 5MB 上限を超過: {out_gz} ({size_mb:.2f} MB)")
    print(f"[EXPORT] {out_gz.name}: {len(rows)} rows ({size_mb:.3f} MB)", flush=True)
    return len(rows)


def export_wave4_artifacts(staging_dir: Path, metas: List[Dict[str, Any]], wall_log: List[str]) -> None:
    """全5つの圧縮チェックポイント、メタ台帳、および Wave 4 環境プロトコル JSON を出力する。"""
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    PROTO_DIR.mkdir(parents=True, exist_ok=True)

    _dedupe_and_write_gz(staging_dir / "v05_run1.jsonl", ("run_id", "model_name", "mode", "task_id"), CKPT_DIR / "local_v05_wave4_run1.jsonl.gz", 1200)
    _dedupe_and_write_gz(staging_dir / "v05_rep2_3.jsonl", ("run_id", "model_name", "mode", "task_id"), CKPT_DIR / "local_v05_wave4_rep2_3.jsonl.gz", 1200)
    _dedupe_and_write_gz(staging_dir / "v06.jsonl", ("model_name", "mode", "task_id"), CKPT_DIR / "local_v06_wave4.jsonl.gz", 1200)
    _dedupe_and_write_gz(staging_dir / "v08.jsonl", ("model_name", "task_id"), CKPT_DIR / "local_v08_wave4.jsonl.gz", 480)
    _dedupe_and_write_gz(staging_dir / "v09.jsonl", ("model_name", "task_id"), CKPT_DIR / "local_v09_wave4.jsonl.gz", 360)

    clean_metas = sanitize_obj(metas)
    meta_txt = json.dumps(clean_metas, ensure_ascii=False, allow_nan=False, indent=2)
    if FORBIDDEN_PATH_RE.search(meta_txt):
        raise RuntimeError("local_v05_wave4_meta.json 内に禁止文字列が検出されました。")
    (CKPT_DIR / "local_v05_wave4_meta.json").write_text(meta_txt, encoding="utf-8")

    gpu_snap = m07.query_gpu_telemetry()
    env_payload = sanitize_obj({
        "phase": "wave4_v44_local_self_quant",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware_gpu": f"{gpu_snap.get('gpu_name') or DEFAULT_GPU_NAME}, {int(gpu_snap.get('vram_total_mib') or 12288)} MiB",
        "inference_backend": "ollama",
        "inference_engine": f"ollama {m07.get_ollama_version()}",
        "inference_flags": [
            "temperature=0.0",
            "seed=42",
            "think=false",
            "num_predict=512",
            "concurrency=1 (sequential)",
            "min_gpu_offload_pct=100.0",
            "num_ctx=16384 (V05/V06), 8192 (V08), min(24576, native_ctx) (V09)",
            "keep_model=true (never ollama rm local models)",
        ],
        "precision_and_coi_disclosure": (
            "Evaluated locally on NVIDIA GeForce RTX 3060 12GB (Ollama 0.40.5, batch=1, 100.0% GPU offload, zero Colab GPU credits) "
            "using Japan Open Data Lab's self-quantized Apache-2.0 derivative models. All 3 models currently have distribution_status='local_ollama_only' "
            "(not yet published on Hugging Face Hub); local Ollama Modelfiles for the two gemma4 derivatives omitted explicit LICENSE blocks "
            "(upstream base models google/gemma-4-12B and Qwen/Qwen3-1.7B were live-verified as Apache-2.0 via Hugging Face API), and custom "
            "5tier/7D quantization schemes are recorded explicitly alongside Ollama's raw GGUF header quantization tag."
        ),
        "excluded_local_models": [
            "gemma4-bf16-rmt-ot:12b [missing blob on disk -> Ollama /api/show HTTP 500 Internal Server Error, cannot load]",
            "gemma3-7d-4bit:12b [Gemma Terms of Use, non-OSI license policy exclusion]",
            "gemma3-7d-3bit:12b [Gemma Terms of Use, non-OSI license policy exclusion]",
        ],
        "models": [m["ollama_name"] for m in clean_metas],
        "total_wall_log": " | ".join(wall_log),
    })
    env_txt = json.dumps(env_payload, ensure_ascii=False, allow_nan=False, indent=2)
    if FORBIDDEN_PATH_RE.search(env_txt):
        raise RuntimeError("v05_wave4_env.json 内に禁止文字列が検出されました。")
    (PROTO_DIR / "v05_wave4_env.json").write_text(env_txt, encoding="utf-8")
    print("[EXPORT PASS] local_v05_wave4_meta.json & protocol/v05_wave4_env.json を保存しました。", flush=True)


async def run_all(targets: List[str], smoke: bool, export_only: bool) -> None:
    """対象モデル群の検査・逐次4スイート評価・出力エクスポートを実行する。"""
    staging_dir = STAGING_SMOKE_DIR if smoke else STAGING_LOCAL_DIR
    if smoke and staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    metas: List[Dict[str, Any]] = []
    meta_cache_path = staging_dir / "metas_verified.json"
    wall_log_path = staging_dir / "wall_log.json"

    for name in targets:
        if name not in SPEC_BY_NAME:
            raise ValueError(f"未対応モデル指定: {name}")
        meta = inspect_local_wave4_model(SPEC_BY_NAME[name])
        metas.append(meta)
        print(
            f"[INSPECT] {name} | SPDX={meta['license_spdx']} (omitted={meta['modelfile_license_omitted']}) "
            f"| size={meta['model_size_gb']}GB | quant={meta['quantization_level']} (raw={meta['ollama_reported_quantization_level']}) "
            f"| nctx={meta['native_context_length']}",
            flush=True,
        )

    if export_only:
        wall_log = json.loads(wall_log_path.read_text(encoding="utf-8")) if wall_log_path.exists() else []
        loaded_metas = json.loads(meta_cache_path.read_text(encoding="utf-8")) if meta_cache_path.exists() else metas
        export_wave4_artifacts(staging_dir, loaded_metas, wall_log)
        return

    if not smoke:
        meta_cache_path.write_text(json.dumps(metas, ensure_ascii=False, indent=2), encoding="utf-8")

    wall_log: List[str] = json.loads(wall_log_path.read_text(encoding="utf-8")) if (not smoke and wall_log_path.exists()) else []
    wall_by_model = {entry.split(":", 1)[0]: entry for entry in wall_log if ":" in entry}

    v05_r1_ckpt = staging_dir / "v05_run1.jsonl"
    v05_r23_ckpt = staging_dir / "v05_rep2_3.jsonl"
    v06_ckpt = staging_dir / "v06.jsonl"
    v08_ckpt = staging_dir / "v08.jsonl"
    v09_ckpt = staging_dir / "v09.jsonl"

    for idx, meta in enumerate(metas, 1):
        mname = meta["ollama_name"]
        unload_all_loaded_models()
        started = datetime.now(timezone.utc).isoformat()
        t0 = time.perf_counter()
        print(f"\n=== [{idx}/{len(metas)}] {mname} (smoke={smoke}) ===", flush=True)

        v05_stats = await run_v05_before_and_3runs(meta, smoke, v05_r1_ckpt, v05_r23_ckpt)
        v06_stats = await run_v06_for_model(meta, smoke, v06_ckpt)
        v08_stats = run_v08_or_v09_for_model("v08", meta, smoke, v08_ckpt)
        v09_stats = run_v08_or_v09_for_model("v09", meta, smoke, v09_ckpt)

        unload_all_loaded_models()
        finished = datetime.now(timezone.utc).isoformat()
        elapsed = round(time.perf_counter() - t0, 1)
        wall_by_model[mname] = f"{mname}: STARTED {started} -> FINISHED {finished} ({elapsed}s)"
        if not smoke:
            wall_log = [wall_by_model[s["ollama_name"]] for s in WAVE4_LOCAL_SPECS if s["ollama_name"] in wall_by_model]
            wall_log_path.write_text(json.dumps(wall_log, ensure_ascii=False, indent=2), encoding="utf-8")

        print(
            f"[DONE][{mname}] elapsed={elapsed}s | V05_smoke={v05_stats} | V06_smoke={v06_stats} "
            f"| V08={v08_stats} | V09={v09_stats}",
            flush=True,
        )

    if not smoke and len(targets) == len(WAVE4_LOCAL_SPECS):
        final_wall = [wall_by_model[s["ollama_name"]] for s in WAVE4_LOCAL_SPECS if s["ollama_name"] in wall_by_model]
        export_wave4_artifacts(staging_dir, metas, final_wall)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Wave 4 ローカル Ollama 4スイート評価ワーカー")
    parser.add_argument("--models", default=",".join(s["ollama_name"] for s in WAVE4_LOCAL_SPECS), help="評価対象モデル（カンマ区切り）")
    parser.add_argument("--smoke", action="store_true", help="各スイート代表3〜4問のスモーク実行のみ")
    parser.add_argument("--export-only", action="store_true", help="既存ローカル作業チェックポイントから圧縮gz/meta/envのみ再生成")
    args = parser.parse_args()

    targets = [x.strip() for x in args.models.split(",") if x.strip()]
    asyncio.run(run_all(targets, smoke=args.smoke, export_only=args.export_only))


if __name__ == "__main__":
    main()
