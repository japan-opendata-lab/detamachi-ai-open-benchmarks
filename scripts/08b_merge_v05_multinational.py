"""V05（自治体スクリーナー MCP Before/After＋3回反復）多国籍30モデル統合集計スクリプト (v4.4)。

既存の OSI 承認9モデル実測（Colab G4 / RTX PRO 6000 Blackwell: 3,600行 + 反復7モデル 4,200行）、
追加の多国籍 OSI 承認6モデル実測（Colab A100-SXM4-40GB: 2,400行 + 反復3モデル 1,800行）、
NII LLM-jp-4.1 3モデル実測（Colab A100-SXM4-80GB / llama.cpp b13404: 1,200行 + 反復3モデル 1,200行）、
Tokyo Tech Swallow 3モデル実測（Colab A100-SXM4-80GB / vLLM 0.29.0 conc=8: 1,200行 + 反復3モデル 1,200行）、
ELYZA-Thinking-1.0 3モデル実測（Colab G4 / vLLM 0.30.0 BF16: 1,200行 + ツール対応2モデル反復 800行）、
Wave 3 軽量国産3モデル実測（Colab A100-SXM4-40GB / vLLM 0.29.0 BF16: CAT-Thinking-8B / CAT-Paws-8B / sarashina2.2-3b-instruct-v0.1: 1,200行 + CAT 2モデル反復 800行）、および
Wave 4 ローカル自社量子化3モデル実測（RTX 3060 12GB / Ollama 0.40.5: gemma4-bf16-exact:12b / gemma4-7d-4bit:12b / qwen3-7d-4bit:1.7b: 1,200行 + 3モデル反復 1,200行）を
重複ゼロ・ハードウェア環境（hardware_gpu_name）明記のもと厳密統合し、以下を更新出力する：
  - results/v05_mcp_before_after/eval_records.parquet (12,000行・30モデル)
  - results/v05_mcp_before_after/summary_by_model_mode.csv (60行)
  - results/v05_mcp_before_after/before_after_comparison.csv (30行・McNemar検定p値付き)
  - results/v05_mcp_before_after/summary_by_category.csv (240行)
  - results/v05_mcp_before_after/repeatability_3runs_records.parquet (13,800行・23モデル×3回)
  - results/v05_mcp_before_after/repeatability_3runs_summary.csv (23モデル)
  - results/v05_mcp_before_after/repeatability_3runs_flips.csv (全フリップ明細)
  - protocol/v05_model_registry.json (30モデル統合レジストリ v1.6.0)
"""

from __future__ import annotations

import gzip
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest

BENCH_DIR = Path(__file__).resolve().parents[1]
RES_V05 = BENCH_DIR / "results" / "v05_mcp_before_after"
CKPT_DIR = BENCH_DIR / "results" / "_checkpoints"
PROTO_DIR = BENCH_DIR / "protocol"

EXT6_RUN1_GZ = CKPT_DIR / "colab_v05_ext6_run1.jsonl.gz"
EXT6_REP23_GZ = CKPT_DIR / "colab_v05_ext6_rep2_3.jsonl.gz"
LLMJP41_RUN1_GZ = CKPT_DIR / "colab_v05_llmjp41_run1.jsonl.gz"
LLMJP41_REP23_GZ = CKPT_DIR / "colab_v05_llmjp41_rep2_3.jsonl.gz"
SWALLOW_RUN1_GZ = CKPT_DIR / "colab_v05_swallow_run1.jsonl.gz"
SWALLOW_REP23_GZ = CKPT_DIR / "colab_v05_swallow_rep2_3.jsonl.gz"
ELYZA_RUN1_GZ = CKPT_DIR / "colab_v05_elyza_run1.jsonl.gz"
ELYZA_REP23_GZ = CKPT_DIR / "colab_v05_elyza_rep2_3.jsonl.gz"
WAVE3_RUN1_GZ = CKPT_DIR / "colab_v05_wave3_run1.jsonl.gz"
WAVE3_REP23_GZ = CKPT_DIR / "colab_v05_wave3_rep2_3.jsonl.gz"
WAVE4_RUN1_GZ = CKPT_DIR / "local_v05_wave4_run1.jsonl.gz"
WAVE4_REP23_GZ = CKPT_DIR / "local_v05_wave4_rep2_3.jsonl.gz"
G4_REP23_GZ = CKPT_DIR / "colab_v05_rep_run2_3.jsonl.gz"
EXT6_ENV_JSON = PROTO_DIR / "v05_ext6_env.json"
EXT6_META_JSON = CKPT_DIR / "colab_v05_ext6_meta.json"
LLMJP41_ENV_JSON = PROTO_DIR / "v05_llmjp41_env.json"
LLMJP41_META_JSON = CKPT_DIR / "colab_v05_llmjp41_meta.json"
SWALLOW_ENV_JSON = PROTO_DIR / "v05_swallow_env.json"
SWALLOW_META_JSON = CKPT_DIR / "colab_v05_swallow_meta.json"
ELYZA_ENV_JSON = PROTO_DIR / "v05_elyza_env.json"
ELYZA_META_JSON = CKPT_DIR / "colab_v05_elyza_meta.json"
WAVE3_ENV_JSON = PROTO_DIR / "v05_wave3_env.json"
WAVE3_META_JSON = CKPT_DIR / "colab_v05_wave3_meta.json"
WAVE4_ENV_JSON = PROTO_DIR / "v05_wave4_env.json"
WAVE4_META_JSON = CKPT_DIR / "local_v05_wave4_meta.json"
V05_REG_PATH = PROTO_DIR / "v05_model_registry.json"

GPU_G4 = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
GPU_A100 = "NVIDIA A100-SXM4-40GB"
GPU_A100_80 = "NVIDIA A100-SXM4-80GB"
GPU_RTX3060 = "NVIDIA GeForce RTX 3060"
APPROVED_SPDX = {"Apache-2.0", "MIT"}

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
ORIG_7_REP_MODELS = [
    "gemma4:12b",
    "qwen3:8b",
    "hf.co/japan-opendata/gemma-4-12b-it-iq4_nl-gguf",
    "qwen3:14b",
    "qwen2.5:7b",
    "qwen3:32b",
    "qwen3:1.7b",
]
EXT_3_REP_MODELS = [
    "gpt-oss:20b",
    "granite4:32b-a9b-h",
    "mistral-small3.2:24b",
]
LLMJP41_3_MODELS = [
    "hf.co/llm-jp/llm-jp-4.1-8b-thinking-gguf:Q4_K_M",
    "hf.co/llm-jp/llm-jp-4.1-32b-a3b-thinking-gguf:Q4_K_M",
    "hf.co/llm-jp/llm-jp-4.1-33b-thinking-gguf:Q4_K_M",
]
SWALLOW_3_MODELS = [
    "hf.co/tokyotech-llm/GPT-OSS-Swallow-20B-RL-v0.1-MXFP4",
    "hf.co/tokyotech-llm/Qwen3-Swallow-32B-RL-v0.2-AWQ-INT4",
    "hf.co/tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2-AWQ-INT4",
]
ELYZA_3_MODELS = [
    "hf.co/elyza/ELYZA-Thinking-1.0-llm-jp-4-32b-a3b",
    "hf.co/elyza/ELYZA-Thinking-1.0-llm-jp-4-33b",
    "hf.co/elyza/ELYZA-Thinking-1.0-Qwen-32B",
]
ELYZA_2_REP_MODELS = [
    "hf.co/elyza/ELYZA-Thinking-1.0-llm-jp-4-32b-a3b",
    "hf.co/elyza/ELYZA-Thinking-1.0-llm-jp-4-33b",
]
WAVE3_3_MODELS = [
    "hf.co/cyberagent/CAT-Thinking-8B",
    "hf.co/cyberagent/CAT-Paws-8B",
    "hf.co/sbintuitions/sarashina2.2-3b-instruct-v0.1",
]
WAVE3_2_REP_MODELS = [
    "hf.co/cyberagent/CAT-Thinking-8B",
    "hf.co/cyberagent/CAT-Paws-8B",
]
WAVE4_3_MODELS = [
    "gemma4-bf16-exact:12b",
    "gemma4-7d-4bit:12b",
    "qwen3-7d-4bit:1.7b",
]

STR_COLS = (
    "pred_value_str",
    "tools_used",
    "error_type",
    "expected_answer_str",
    "api_error",
    "trap_subtype",
    "raw_response_snippet",
    "think_param_mode",
    "quantization_level",
    "parameter_size",
)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Wilson 95%信頼区間(%)を算出する。"""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)


def exact_mcnemar_p(b_gain: int, c_loss: int) -> float:
    """両側正確McNemar検定のp値を返す。"""
    n = b_gain + c_loss
    if n == 0:
        return 1.0
    return round(float(binomtest(b_gain, n, 0.5, alternative="two-sided").pvalue), 6)


def read_jsonl_gz(path: Path) -> pd.DataFrame:
    """gzip圧縮JSONLを読み込み DataFrame 化する。"""
    rows: List[Dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return pd.DataFrame(rows)


def normalize_str_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Parquet保存時のNaN混入を防ぐため文字列列を統一する。"""
    out = df.copy()
    for c in STR_COLS:
        if c in out.columns:
            out[c] = out[c].fillna("").astype(str)
    return out


def merge_eval_records() -> pd.DataFrame:
    """既存9モデル・拡張6モデル・LLM-jp-4.1 3モデル・Swallow 3モデル・ELYZA 3モデルのV05 Run 1レコードを統合し9,600行を返す。"""
    df_existing = pd.read_parquet(RES_V05 / "eval_records.parquet")
    df_base9 = df_existing[df_existing["model_name"].isin(BASE_9_MODELS)].copy()
    assert len(df_base9) == 3600, f"既存9モデル行数が3,600ではありません: {len(df_base9)}"
    df_base9["hardware_gpu_name"] = GPU_G4
    if "think_mode_requested" not in df_base9.columns:
        df_base9["think_mode_requested"] = "false"
    if "think_mode_effective" not in df_base9.columns:
        df_base9["think_mode_effective"] = "false"
    if "thinking_chars" not in df_base9.columns:
        df_base9["thinking_chars"] = 0

    df_ext6 = read_jsonl_gz(EXT6_RUN1_GZ)
    df_ext6 = df_ext6[df_ext6["model_name"].isin(EXT_6_MODELS)].copy()
    df_ext6["hardware_gpu_name"] = GPU_A100
    assert len(df_ext6) == 2400, f"新規6モデル行数が2,400ではありません: {len(df_ext6)}"

    df_llmjp41 = read_jsonl_gz(LLMJP41_RUN1_GZ)
    df_llmjp41 = df_llmjp41[df_llmjp41["model_name"].isin(LLMJP41_3_MODELS)].copy()
    if "hardware_gpu_name" not in df_llmjp41.columns:
        df_llmjp41["hardware_gpu_name"] = GPU_A100_80
    else:
        df_llmjp41["hardware_gpu_name"] = (
            df_llmjp41["hardware_gpu_name"].fillna(GPU_A100_80).replace("", GPU_A100_80)
        )
    assert len(df_llmjp41) == 1200, f"LLM-jp-4.1 3モデル行数が1,200ではありません: {len(df_llmjp41)}"

    df_swallow = read_jsonl_gz(SWALLOW_RUN1_GZ)
    df_swallow = df_swallow[df_swallow["model_name"].isin(SWALLOW_3_MODELS)].copy()
    df_swallow["hardware_gpu_name"] = (
        df_swallow["hardware_gpu_name"].fillna(GPU_A100_80).replace("", GPU_A100_80)
        if "hardware_gpu_name" in df_swallow.columns else GPU_A100_80
    )
    assert len(df_swallow) == 1200, f"Swallow 3モデル行数が1,200ではありません: {len(df_swallow)}"

    df_elyza = read_jsonl_gz(ELYZA_RUN1_GZ)
    df_elyza = df_elyza[df_elyza["model_name"].isin(ELYZA_3_MODELS)].copy()
    df_elyza["hardware_gpu_name"] = (
        df_elyza["hardware_gpu_name"].fillna(GPU_G4).replace("", GPU_G4)
        if "hardware_gpu_name" in df_elyza.columns else GPU_G4
    )
    assert len(df_elyza) == 1200, f"ELYZA 3モデル行数が1,200ではありません: {len(df_elyza)}"

    df_wave3 = read_jsonl_gz(WAVE3_RUN1_GZ)
    df_wave3 = df_wave3[df_wave3["model_name"].isin(WAVE3_3_MODELS)].copy()
    df_wave3["hardware_gpu_name"] = (
        df_wave3["hardware_gpu_name"].fillna(GPU_A100).replace("", GPU_A100)
        if "hardware_gpu_name" in df_wave3.columns else GPU_A100
    )
    assert len(df_wave3) == 1200, f"Wave 3 3モデル行数が1,200ではありません: {len(df_wave3)}"

    df_wave4 = read_jsonl_gz(WAVE4_RUN1_GZ)
    df_wave4 = df_wave4[df_wave4["model_name"].isin(WAVE4_3_MODELS)].copy()
    df_wave4["hardware_gpu_name"] = (
        df_wave4["hardware_gpu_name"].fillna(GPU_RTX3060).replace("", GPU_RTX3060)
        if "hardware_gpu_name" in df_wave4.columns else GPU_RTX3060
    )
    assert len(df_wave4) == 1200, f"Wave 4 3モデル行数が1,200ではありません: {len(df_wave4)}"

    # 既存41列＋新規列を保持した共通スキーマ順を作成
    base_cols = [
        c for c in df_base9.columns
        if c in df_ext6.columns and c in df_llmjp41.columns and c in df_swallow.columns and c in df_elyza.columns and c in df_wave3.columns and c in df_wave4.columns
    ]
    extra_cols = [
        c for c in ("hardware_gpu_name", "think_mode_requested", "think_mode_effective", "thinking_chars")
        if c not in base_cols
    ]
    cols = base_cols + extra_cols

    df_all = pd.concat([df_base9[cols], df_ext6[cols], df_llmjp41[cols], df_swallow[cols], df_elyza[cols], df_wave3[cols], df_wave4[cols]], ignore_index=True)
    df_all = normalize_str_cols(df_all)

    # 厳格整合性アサーション
    expected_models = BASE_9_MODELS + EXT_6_MODELS + LLMJP41_3_MODELS + SWALLOW_3_MODELS + ELYZA_3_MODELS + WAVE3_3_MODELS + WAVE4_3_MODELS
    assert len(df_all) == 12000, f"期待12,000行に対し {len(df_all)} 行"
    assert df_all["model_name"].nunique() == 30, f"モデル数={df_all['model_name'].nunique()}"
    assert set(df_all["model_name"].unique()) == set(expected_models)
    assert df_all.duplicated(subset=["model_name", "mode", "task_id"]).sum() == 0, "重複キー検出"
    assert set(df_all["license_spdx"]).issubset(APPROVED_SPDX), f"非OSIライセンス混入: {set(df_all['license_spdx'])}"
    assert set(df_all.loc[df_all["mode"] == "before", "mcp_enabled"]) == {False}
    assert set(df_all.loc[df_all["mode"] == "after", "mcp_enabled"]) == {True}
    return df_all


def compute_run1_summaries(df: pd.DataFrame) -> None:
    """18モデルの model_mode / before_after_comparison / category 集計CSVを書き出す。"""
    # 1. summary_by_model_mode.csv (36行)
    mod_rows: List[Dict[str, Any]] = []
    for (model_name, mode), g in df.groupby(["model_name", "mode"], sort=False):
        n = int(len(g))
        k = int(g["is_correct"].sum())
        lo, hi = wilson_ci(k, n)
        facts = g[g["category"] != "t4_null_fake_and_scope_trap"]
        traps = g[g["category"] == "t4_null_fake_and_scope_trap"]
        sup_vals = [v for v in g["supports_tools"].dropna().unique().tolist()]
        sup_scalar: Optional[bool] = bool(sup_vals[0]) if sup_vals else None
        mod_rows.append({
            "model_name": model_name,
            "mode": mode,
            "mcp_enabled": mode == "after",
            "license_spdx": str(g["license_spdx"].iloc[0]),
            "is_self_quantized": bool(g["is_self_quantized"].iloc[0]),
            "model_size_gb": float(g["model_size_gb"].iloc[0]),
            "hardware_gpu_name": str(g["hardware_gpu_name"].iloc[0]),
            "supports_tools": sup_scalar,
            "n_tasks": n,
            "correct_count": k,
            "accuracy_pct": round(k / n * 100.0, 2),
            "wilson_ci95_low": lo,
            "wilson_ci95_high": hi,
            "known_facts_n": int(len(facts)),
            "known_facts_acc_pct": round(float(facts["is_correct"].mean() * 100.0), 2),
            "traps_n": int(len(traps)),
            "traps_acc_pct": round(float(traps["is_correct"].mean() * 100.0), 2),
            "traps_zero_fill_errors": int(traps["is_zero_fill_halluc"].sum()),
            "abstain_rate_pct": round(float(g["abstained"].mean() * 100.0), 2),
            "tool_invoked_rate_pct": round(float((g["tool_calls_count"] > 0).mean() * 100.0), 2),
            "mean_tool_calls": round(float(g["tool_calls_count"].mean()), 2),
            "tool_schema_errors_total": int(g["tool_schema_errors"].sum()),
            "strict_raw_json_pct": round(float(g["strict_raw_json"].mean() * 100.0), 2),
            "json_valid_pct": round(float(g["json_valid"].mean() * 100.0), 2),
            "mean_turns": round(float(g["turns_used"].mean()), 2),
            "mean_wall_sec": round(float(g["wall_sec"].mean()), 3),
            "vram_peak_mib": round(float(g["vram_used_mib"].max()), 1),
            "gpu_offload_min_pct": round(float(g["gpu_offload_pct"].min()), 2),
        })
    df_mod = pd.DataFrame(mod_rows)
    df_mod.to_csv(RES_V05 / "summary_by_model_mode.csv", index=False, encoding="utf-8-sig")

    # 2. before_after_comparison.csv (18行)
    comp_rows: List[Dict[str, Any]] = []
    for model_name, gm in df.groupby("model_name", sort=False):
        bef = gm[gm["mode"] == "before"].set_index("task_id").sort_index()
        aft = gm[gm["mode"] == "after"].set_index("task_id").sort_index()
        assert len(bef) == 200 and len(aft) == 200 and (bef.index == aft.index).all()
        cb = bef["is_correct"].astype(bool)
        ca = aft["is_correct"].astype(bool)
        gain = int((~cb & ca).sum())
        loss = int((cb & ~ca).sum())
        both_ok = int((cb & ca).sum())
        both_ng = int((~cb & ~ca).sum())
        b_acc = round(float(cb.mean() * 100.0), 2)
        a_acc = round(float(ca.mean() * 100.0), 2)
        facts_idx = bef["category"] != "t4_null_fake_and_scope_trap"
        traps_idx = bef["category"] == "t4_null_fake_and_scope_trap"
        comp_rows.append({
            "model_name": model_name,
            "license_spdx": str(aft["license_spdx"].iloc[0]),
            "is_self_quantized": bool(aft["is_self_quantized"].iloc[0]),
            "model_size_gb": float(aft["model_size_gb"].iloc[0]),
            "hardware_gpu_name": str(aft["hardware_gpu_name"].iloc[0]),
            "n_paired": int(len(bef)),
            "supports_tools": bool(aft["supports_tools"].iloc[0]),
            "before_acc_pct": b_acc,
            "after_acc_pct": a_acc,
            "delta_pp": round(a_acc - b_acc, 2),
            "before_facts_acc_pct": round(float(bef.loc[facts_idx, "is_correct"].mean() * 100.0), 2),
            "after_facts_acc_pct": round(float(aft.loc[facts_idx, "is_correct"].mean() * 100.0), 2),
            "before_traps_acc_pct": round(float(bef.loc[traps_idx, "is_correct"].mean() * 100.0), 2),
            "after_traps_acc_pct": round(float(aft.loc[traps_idx, "is_correct"].mean() * 100.0), 2),
            "mcnemar_b_gain": gain,
            "mcnemar_c_loss": loss,
            "both_correct": both_ok,
            "both_wrong": both_ng,
            "mcnemar_p_value": exact_mcnemar_p(gain, loss),
            "after_tool_invoked_pct": round(float((aft["tool_calls_count"] > 0).mean() * 100.0), 2),
            "after_schema_errors": int(aft["tool_schema_errors"].sum()),
        })
    df_comp = pd.DataFrame(comp_rows).sort_values(["after_acc_pct", "delta_pp"], ascending=[False, False]).reset_index(drop=True)
    df_comp.to_csv(RES_V05 / "before_after_comparison.csv", index=False, encoding="utf-8-sig")

    # 3. summary_by_category.csv (144行 = 18モデル × 2モード × 4カテゴリ)
    cat_rows: List[Dict[str, Any]] = []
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
            "tool_invoked_rate_pct": round(float((g["tool_calls_count"] > 0).mean() * 100.0), 2),
        })
    pd.DataFrame(cat_rows).to_csv(RES_V05 / "summary_by_category.csv", index=False, encoding="utf-8-sig")


def merge_repeatability_3runs(df_run1_all: pd.DataFrame) -> pd.DataFrame:
    """既存7モデル＋追加3モデル＋LLM-jp-4.1 3モデル＋Swallow 3モデル＋ELYZA 2モデルの3回反復(計10,800行)を統合・集計する。"""
    # 既存7モデルのRun1-3は元の repeat_records (or eval_records + colab_v05_rep_run2_3) から取得
    df_g4_r1 = df_run1_all[(df_run1_all["mode"] == "after") & (df_run1_all["model_name"].isin(ORIG_7_REP_MODELS))].copy()
    df_g4_r1["run_id"] = 1
    df_g4_r23 = read_jsonl_gz(G4_REP23_GZ)
    df_g4_r23 = df_g4_r23[(df_g4_r23["mode"] == "after") & (df_g4_r23["model_name"].isin(ORIG_7_REP_MODELS))].copy()
    df_g4_r23["hardware_gpu_name"] = GPU_G4

    df_ext_r1 = df_run1_all[(df_run1_all["mode"] == "after") & (df_run1_all["model_name"].isin(EXT_3_REP_MODELS))].copy()
    df_ext_r1["run_id"] = 1
    df_ext_r23 = read_jsonl_gz(EXT6_REP23_GZ)
    df_ext_r23 = df_ext_r23[(df_ext_r23["mode"] == "after") & (df_ext_r23["model_name"].isin(EXT_3_REP_MODELS))].copy()
    df_ext_r23["hardware_gpu_name"] = GPU_A100

    df_jp_r1 = df_run1_all[(df_run1_all["mode"] == "after") & (df_run1_all["model_name"].isin(LLMJP41_3_MODELS))].copy()
    df_jp_r1["run_id"] = 1
    df_jp_r23 = read_jsonl_gz(LLMJP41_REP23_GZ)
    df_jp_r23 = df_jp_r23[(df_jp_r23["mode"] == "after") & (df_jp_r23["model_name"].isin(LLMJP41_3_MODELS))].copy()
    if "hardware_gpu_name" not in df_jp_r23.columns:
        df_jp_r23["hardware_gpu_name"] = GPU_A100_80
    else:
        df_jp_r23["hardware_gpu_name"] = (
            df_jp_r23["hardware_gpu_name"].fillna(GPU_A100_80).replace("", GPU_A100_80)
        )

    df_sw_r1 = df_run1_all[(df_run1_all["mode"] == "after") & (df_run1_all["model_name"].isin(SWALLOW_3_MODELS))].copy()
    df_sw_r1["run_id"] = 1
    df_sw_r23 = read_jsonl_gz(SWALLOW_REP23_GZ)
    df_sw_r23 = df_sw_r23[(df_sw_r23["mode"] == "after") & (df_sw_r23["model_name"].isin(SWALLOW_3_MODELS))].copy()
    df_sw_r23["hardware_gpu_name"] = (
        df_sw_r23["hardware_gpu_name"].fillna(GPU_A100_80).replace("", GPU_A100_80)
        if "hardware_gpu_name" in df_sw_r23.columns else GPU_A100_80
    )

    df_el_r1 = df_run1_all[(df_run1_all["mode"] == "after") & (df_run1_all["model_name"].isin(ELYZA_2_REP_MODELS))].copy()
    df_el_r1["run_id"] = 1
    df_el_r23 = read_jsonl_gz(ELYZA_REP23_GZ)
    df_el_r23 = df_el_r23[(df_el_r23["mode"] == "after") & (df_el_r23["model_name"].isin(ELYZA_2_REP_MODELS))].copy()
    df_el_r23["hardware_gpu_name"] = (
        df_el_r23["hardware_gpu_name"].fillna(GPU_G4).replace("", GPU_G4)
        if "hardware_gpu_name" in df_el_r23.columns else GPU_G4
    )

    df_w3_r1 = df_run1_all[(df_run1_all["mode"] == "after") & (df_run1_all["model_name"].isin(WAVE3_2_REP_MODELS))].copy()
    df_w3_r1["run_id"] = 1
    df_w3_r23 = read_jsonl_gz(WAVE3_REP23_GZ)
    df_w3_r23 = df_w3_r23[(df_w3_r23["mode"] == "after") & (df_w3_r23["model_name"].isin(WAVE3_2_REP_MODELS))].copy()
    df_w3_r23["hardware_gpu_name"] = (
        df_w3_r23["hardware_gpu_name"].fillna(GPU_A100).replace("", GPU_A100)
        if "hardware_gpu_name" in df_w3_r23.columns else GPU_A100
    )

    df_w4_r1 = df_run1_all[(df_run1_all["mode"] == "after") & (df_run1_all["model_name"].isin(WAVE4_3_MODELS))].copy()
    df_w4_r1["run_id"] = 1
    df_w4_r23 = read_jsonl_gz(WAVE4_REP23_GZ)
    df_w4_r23 = df_w4_r23[(df_w4_r23["mode"] == "after") & (df_w4_r23["model_name"].isin(WAVE4_3_MODELS))].copy()
    df_w4_r23["hardware_gpu_name"] = (
        df_w4_r23["hardware_gpu_name"].fillna(GPU_RTX3060).replace("", GPU_RTX3060)
        if "hardware_gpu_name" in df_w4_r23.columns else GPU_RTX3060
    )

    frames = [df_g4_r1, df_g4_r23, df_ext_r1, df_ext_r23, df_jp_r1, df_jp_r23, df_sw_r1, df_sw_r23, df_el_r1, df_el_r23, df_w3_r1, df_w3_r23, df_w4_r1, df_w4_r23]
    common_cols = list(df_g4_r1.columns)
    for f in frames[1:]:
        common_cols = [c for c in common_cols if c in f.columns]
    if "run_id" in common_cols:
        common_cols = ["run_id"] + [c for c in common_cols if c != "run_id"]

    df_rep = pd.concat([f[common_cols] for f in frames], ignore_index=True)
    df_rep = normalize_str_cols(df_rep)
    df_rep["run_id"] = df_rep["run_id"].astype(int)

    all_rep_models = ORIG_7_REP_MODELS + EXT_3_REP_MODELS + LLMJP41_3_MODELS + SWALLOW_3_MODELS + ELYZA_2_REP_MODELS + WAVE3_2_REP_MODELS + WAVE4_3_MODELS
    assert len(df_rep) == 13800, f"反復期待13,800行に対し {len(df_rep)} 行"
    assert df_rep["model_name"].nunique() == 23
    assert set(df_rep["run_id"]) == {1, 2, 3}
    assert df_rep.duplicated(subset=["run_id", "model_name", "task_id"]).sum() == 0

    df_rep.to_parquet(RES_V05 / "repeatability_3runs_records.parquet", index=False)

    summary_rows: List[Dict[str, Any]] = []
    flip_rows: List[Dict[str, Any]] = []
    for model_name in all_rep_models:
        sub = df_rep[df_rep["model_name"] == model_name]
        r1 = sub[sub["run_id"] == 1].set_index("task_id").sort_index()
        r2 = sub[sub["run_id"] == 2].set_index("task_id").sort_index()
        r3 = sub[sub["run_id"] == 3].set_index("task_id").sort_index()
        assert len(r1) == 200 and len(r2) == 200 and len(r3) == 200

        acc1 = round(float(r1["is_correct"].astype(bool).mean() * 100.0), 2)
        acc2 = round(float(r2["is_correct"].astype(bool).mean() * 100.0), 2)
        acc3 = round(float(r3["is_correct"].astype(bool).mean() * 100.0), 2)
        accs = [acc1, acc2, acc3]

        c1, c2, c3 = r1["is_correct"].astype(bool), r2["is_correct"].astype(bool), r3["is_correct"].astype(bool)
        p1, p2, p3 = r1["pred_value_str"], r2["pred_value_str"], r3["pred_value_str"]
        t1, t2, t3 = r1["tools_used"], r2["tools_used"], r3["tools_used"]

        same_correct = (c1 == c2) & (c2 == c3)
        same_pred = (p1 == p2) & (p2 == p3)
        same_tools = (t1 == t2) & (t2 == t3)
        majority_ok = (c1.astype(int) + c2.astype(int) + c3.astype(int)) >= 2
        gpu_name = str(r1["hardware_gpu_name"].iloc[0])

        summary_rows.append({
            "model_name": model_name,
            "license_spdx": str(r1["license_spdx"].iloc[0]),
            "is_self_quantized": bool(r1["is_self_quantized"].iloc[0]),
            "hardware_gpu_name": gpu_name,
            "run1_acc_pct": acc1,
            "run2_acc_pct": acc2,
            "run3_acc_pct": acc3,
            "mean_acc_pct": round(float(np.mean(accs)), 2),
            "sd_acc_pct": round(float(np.std(accs, ddof=1)), 3),
            "min_acc_pct": min(accs),
            "max_acc_pct": max(accs),
            "range_pp": round(max(accs) - min(accs), 2),
            "exact_3of3_correct_match_pct": round(float(same_correct.mean() * 100.0), 2),
            "exact_3of3_pred_match_pct": round(float(same_pred.mean() * 100.0), 2),
            "exact_3of3_tools_match_pct": round(float(same_tools.mean() * 100.0), 2),
            "flip_tasks_count": int((~same_correct).sum()),
            "majority_vote_acc_pct": round(float(majority_ok.mean() * 100.0), 2),
        })

        for tid in r1.index:
            diff_correct = not bool(same_correct.loc[tid])
            diff_pred = not bool(same_pred.loc[tid])
            if diff_correct or diff_pred:
                flip_rows.append({
                    "model_name": model_name,
                    "hardware_gpu_name": gpu_name,
                    "task_id": tid,
                    "category": str(r1.loc[tid, "category"]),
                    "sub_type": str(r1.loc[tid, "sub_type"]),
                    "expected_answer_str": str(r1.loc[tid, "expected_answer_str"]),
                    "correct_flipped": diff_correct,
                    "pred_flipped": diff_pred,
                    "r1_correct": bool(c1.loc[tid]),
                    "r2_correct": bool(c2.loc[tid]),
                    "r3_correct": bool(c3.loc[tid]),
                    "r1_pred": str(p1.loc[tid]),
                    "r2_pred": str(p2.loc[tid]),
                    "r3_pred": str(p3.loc[tid]),
                    "r1_err": str(r1.loc[tid, "error_type"]),
                    "r2_err": str(r2.loc[tid, "error_type"]),
                    "r3_err": str(r3.loc[tid, "error_type"]),
                    "r1_tools": str(t1.loc[tid]),
                    "r2_tools": str(t2.loc[tid]),
                    "r3_tools": str(t3.loc[tid]),
                })

    df_rep_sum = pd.DataFrame(summary_rows).sort_values("mean_acc_pct", ascending=False).reset_index(drop=True)
    df_rep_sum.to_csv(RES_V05 / "repeatability_3runs_summary.csv", index=False, encoding="utf-8-sig")

    flip_cols = [
        "model_name", "hardware_gpu_name", "task_id", "category", "sub_type", "expected_answer_str",
        "correct_flipped", "pred_flipped",
        "r1_correct", "r2_correct", "r3_correct",
        "r1_pred", "r2_pred", "r3_pred",
        "r1_err", "r2_err", "r3_err",
        "r1_tools", "r2_tools", "r3_tools",
    ]
    df_flips = pd.DataFrame(flip_rows, columns=flip_cols)
    df_flips.to_csv(RES_V05 / "repeatability_3runs_flips.csv", index=False, encoding="utf-8-sig")
    return df_rep_sum


def update_v05_model_registry(df_all: pd.DataFrame) -> None:
    """27モデル構成とGPU/推論エンジン混在環境を明記した protocol/v05_model_registry.json を更新する。"""
    old_reg = json.loads(V05_REG_PATH.read_text(encoding="utf-8"))
    by_name: Dict[str, Dict[str, Any]] = {}
    for item in old_reg.get("eligible_models", []):
        name = item["ollama_name"]
        if name in BASE_9_MODELS:
            entry = dict(item)
            entry["hardware_gpu_name"] = GPU_G4
            by_name[name] = entry

    if EXT6_META_JSON.exists():
        for meta in json.loads(EXT6_META_JSON.read_text(encoding="utf-8")):
            name = meta["ollama_name"]
            if name in EXT_6_MODELS:
                entry = dict(meta)
                entry["hardware_gpu_name"] = GPU_A100
                by_name[name] = entry

    if LLMJP41_META_JSON.exists():
        for meta in json.loads(LLMJP41_META_JSON.read_text(encoding="utf-8")):
            name = meta["ollama_name"]
            if name in LLMJP41_3_MODELS:
                entry = dict(meta)
                entry["hardware_gpu_name"] = entry.get("hardware_gpu_name") or GPU_A100_80
                entry["inference_backend"] = entry.get("inference_backend") or "llama.cpp"
                by_name[name] = entry

    if SWALLOW_META_JSON.exists():
        for meta in json.loads(SWALLOW_META_JSON.read_text(encoding="utf-8")):
            name = meta["ollama_name"]
            if name in SWALLOW_3_MODELS:
                entry = dict(meta)
                entry["hardware_gpu_name"] = entry.get("hardware_gpu_name") or GPU_A100_80
                entry["inference_backend"] = entry.get("inference_backend") or "vllm"
                by_name[name] = entry

    if ELYZA_META_JSON.exists():
        for meta in json.loads(ELYZA_META_JSON.read_text(encoding="utf-8")):
            name = meta["ollama_name"]
            if name in ELYZA_3_MODELS:
                entry = dict(meta)
                entry["hardware_gpu_name"] = entry.get("hardware_gpu_name") or GPU_G4
                entry["inference_backend"] = entry.get("inference_backend") or "vllm"
                by_name[name] = entry

    if WAVE3_META_JSON.exists():
        for meta in json.loads(WAVE3_META_JSON.read_text(encoding="utf-8")):
            name = meta["ollama_name"]
            if name in WAVE3_3_MODELS:
                entry = dict(meta)
                entry["hardware_gpu_name"] = entry.get("hardware_gpu_name") or GPU_A100
                entry["inference_backend"] = entry.get("inference_backend") or "vllm"
                by_name[name] = entry

    if WAVE4_META_JSON.exists():
        for meta in json.loads(WAVE4_META_JSON.read_text(encoding="utf-8")):
            name = meta["ollama_name"]
            if name in WAVE4_3_MODELS:
                entry = dict(meta)
                entry["hardware_gpu_name"] = entry.get("hardware_gpu_name") or GPU_RTX3060
                entry["inference_backend"] = entry.get("inference_backend") or "ollama"
                by_name[name] = entry

    expected_models = BASE_9_MODELS + EXT_6_MODELS + LLMJP41_3_MODELS + SWALLOW_3_MODELS + ELYZA_3_MODELS + WAVE3_3_MODELS + WAVE4_3_MODELS
    assert set(by_name.keys()) == set(expected_models), f"モデルメタ不足: {set(expected_models) - set(by_name.keys())}"
    base9_env = (old_reg.get("hardware_environments") or {}).get("base_9_models") or old_reg.get("hardware", {})
    ext_env = json.loads(EXT6_ENV_JSON.read_text(encoding="utf-8")) if EXT6_ENV_JSON.exists() else {}
    llmjp41_env = json.loads(LLMJP41_ENV_JSON.read_text(encoding="utf-8")) if LLMJP41_ENV_JSON.exists() else {}
    swallow_env = json.loads(SWALLOW_ENV_JSON.read_text(encoding="utf-8")) if SWALLOW_ENV_JSON.exists() else {}
    elyza_env = json.loads(ELYZA_ENV_JSON.read_text(encoding="utf-8")) if ELYZA_ENV_JSON.exists() else {}
    wave3_env = json.loads(WAVE3_ENV_JSON.read_text(encoding="utf-8")) if WAVE3_ENV_JSON.exists() else {}
    wave4_env = json.loads(WAVE4_ENV_JSON.read_text(encoding="utf-8")) if WAVE4_ENV_JSON.exists() else {}

    merged_models = [by_name[m] for m in expected_models]
    merged_models.sort(key=lambda m: (m["model_size_bytes"], m["ollama_name"]))

    new_reg = {
        "schema_version": "1.6.0",
        "benchmark_id": "V05",
        "environment": (
            "Google Colab dedicated GPU runtimes + Local RTX 3060 12GB "
            "(9 base models on G4 + 6 multinational models on A100-SXM4-40GB + "
            "3 NII LLM-jp-4.1 models on A100-SXM4-80GB via llama.cpp b13404 + "
            "3 Tokyo Tech Swallow models on A100-SXM4-80GB via vLLM 0.29.0 conc=8 + "
            "3 ELYZA-Thinking-1.0 models on G4 via vLLM 0.30.0 BF16 + "
            "3 Wave 3 lightweight domestic models [CAT-Thinking-8B / CAT-Paws-8B / sarashina2.2-3b-instruct-v0.1] on A100-SXM4-40GB via vLLM 0.29.0 BF16 + "
            "3 Wave 4 local self-quantized models [gemma4-bf16-exact:12b / gemma4-7d-4bit:12b / qwen3-7d-4bit:1.7b] on local RTX 3060 12GB via Ollama 0.40.5)"
        ),
        "hardware_environments": {
            "base_9_models": base9_env,
            "ext_6_models": ext_env,
            "llmjp41_3_models": llmjp41_env,
            "swallow_3_models": swallow_env,
            "elyza_3_models": elyza_env,
            "wave3_3_models": wave3_env,
            "wave4_3_models": wave4_env,
        },
        "ollama_version": f"0.40.22 (Colab) / {wave4_env.get('inference_engine', 'ollama 0.40.5')} (Local RTX 3060 Wave 4)",
        "llama_cpp_version": llmjp41_env.get("llama_cpp_release", "b13404"),
        "vllm_version": f"{swallow_env.get('inference_engine', 'vllm 0.29.0')} (Swallow/Wave3) / {elyza_env.get('inference_engine', 'vllm 0.30.0')} (ELYZA)",
        "mcp_server": old_reg.get("mcp_server", "japan-opendata-lab/municipality-screener (municipality-screener-mcp via stdio)"),
        "finalized_at_utc": datetime.now(timezone.utc).isoformat(),
        "eligible_count": len(merged_models),
        "total_eval_rows": int(len(df_all)),
        "eligible_models": merged_models,
    }
    V05_REG_PATH.write_text(json.dumps(new_reg, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    df_all = merge_eval_records()
    df_all.to_parquet(RES_V05 / "eval_records.parquet", index=False)
    compute_run1_summaries(df_all)
    df_rep_sum = merge_repeatability_3runs(df_all)
    update_v05_model_registry(df_all)

    comp = pd.read_csv(RES_V05 / "before_after_comparison.csv", encoding="utf-8-sig")
    print(f"[OK] Integrated V05: {len(df_all)} rows across {df_all['model_name'].nunique()} models")
    print("=== V05 30-Model Before/After Ranking ===")
    print(comp[["model_name", "hardware_gpu_name", "license_spdx", "before_acc_pct", "after_acc_pct", "delta_pp", "after_tool_invoked_pct", "after_schema_errors"]].to_string(index=False))
    print("\n=== V05 23-Model 3-Run Repeatability Summary ===")
    print(df_rep_sum[["model_name", "hardware_gpu_name", "run1_acc_pct", "run2_acc_pct", "run3_acc_pct", "mean_acc_pct", "exact_3of3_pred_match_pct", "flip_tasks_count"]].to_string(index=False))


if __name__ == "__main__":
    main()
