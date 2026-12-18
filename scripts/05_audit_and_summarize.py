"""
V01〜V09 統合監査・統計検定（Wilson 95%CI / McNemar検定）・SHA256算出・デタマチ公開用統合JSON生成スクリプト (v4.4)
(V01 900件 + V02 900件 + V03 45行 + V04 1,800推論 + V05 30モデル12,000件 + 反復23モデル13,800件 + V07因果アブレーション1,800件
 + Phase 2B: V06 Dual-MCP 23モデル9,200件 + V08 神Excel構造化 30モデル4,800件 + V09 e-Gov法令長文 30モデル3,600件 = 計48,845監査行 / 41,400固有推論 [NII LLM-jp-4.1・Tokyo Tech Swallow・ELYZA-Thinking-1.0・CyberAgent CAT-8B・Sarashina2.2-3B・Wave 4 ローカル自社量子化3モデル含む全30モデル完全版])

監査項目:
  1. 基礎V01〜V04が9モデル、拡張V05が30モデル、Phase 2B (V06 23種 / V08 30種 / V09 30種) の全モデルが Apache-2.0 / MIT のみであること
  2. V01〜V07 および V06 (23モデル×400), V08 (30モデル×160), V09 (30モデル×120) の完全件数一致・重複0・GPU 100%オフロード
  3. タイムアウト・構文/コンテキスト超過・JSON破綻・ツール非対応を隠蔽・補完せず実測率を算出していること（件数も明示記録・0埋め禁止）
  4. 有料マスター本体・個人情報・非公開リポジトリURL・個人端末パスが混入していないこと
  5. Wilson 95%信頼区間および McNemar 精密検定 p値の算出と publish/detamachi_summary_v1.json (v4.4.0) 出力
"""

import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from scipy.stats import binomtest

BENCH_DIR = Path(__file__).resolve().parents[1]
REGISTRY_PATH = BENCH_DIR / "protocol" / "oss_model_registry.json"
V05_REG_PATH = BENCH_DIR / "protocol" / "v05_model_registry.json"
V05_REP_ENV = BENCH_DIR / "protocol" / "v05_repeatability_env.json"
V05_EXT6_ENV = BENCH_DIR / "protocol" / "v05_ext6_env.json"
V05_LLMJP41_ENV = BENCH_DIR / "protocol" / "v05_llmjp41_env.json"
V05_SWALLOW_ENV = BENCH_DIR / "protocol" / "v05_swallow_env.json"
V05_ELYZA_ENV = BENCH_DIR / "protocol" / "v05_elyza_env.json"
V05_WAVE3_ENV = BENCH_DIR / "protocol" / "v05_wave3_env.json"
V05_WAVE4_ENV = BENCH_DIR / "protocol" / "v05_wave4_env.json"
PHASE2B_ENV_PATH = BENCH_DIR / "protocol" / "phase2b_env.json"
PHASE2B_REG_PATH = BENCH_DIR / "protocol" / "v06_v08_v09_model_registry.json"
V01_TEST = BENCH_DIR / "datasets" / "v01_jp_public_factuality" / "test_questions.jsonl"
V02_TEST = BENCH_DIR / "datasets" / "v02_jp_dirty_data_cleaning" / "test_tasks.jsonl"
V03_SPEC = BENCH_DIR / "datasets" / "v03_data_quality_ml_impact" / "experiment_spec.json"
V05_TEST = BENCH_DIR / "datasets" / "v05_mcp_municipality_screener" / "test_tasks.jsonl"
V06_TEST = BENCH_DIR / "datasets" / "v06_multihop_corp_mcp" / "test_tasks.jsonl"
V06_CORP = BENCH_DIR / "datasets" / "v06_multihop_corp_mcp" / "public_corp_registry.json"
V08_TEST = BENCH_DIR / "datasets" / "v08_kami_excel_structuring" / "test_tasks.jsonl"
V09_TEST = BENCH_DIR / "datasets" / "v09_egov_law_longctx" / "test_tasks.jsonl"
V09_LAWS = BENCH_DIR / "datasets" / "v09_egov_law_longctx" / "law_sources_manifest.json"

RES_V01 = BENCH_DIR / "results" / "v01_factuality"
RES_V02 = BENCH_DIR / "results" / "v02_dirty_data_cleaning"
RES_V03 = BENCH_DIR / "results" / "v03_data_quality_ml"
RES_V04 = BENCH_DIR / "results" / "v04_local_gpu_limits"
RES_V05 = BENCH_DIR / "results" / "v05_mcp_before_after"
RES_V05_REP_REC = RES_V05 / "repeatability_3runs_records.parquet"
RES_V05_REP_SUM = RES_V05 / "repeatability_3runs_summary.csv"
RES_V05_REP_FLIPS = RES_V05 / "repeatability_3runs_flips.csv"
RES_V06 = BENCH_DIR / "results" / "v06_multihop_corp_mcp"
RES_V07 = BENCH_DIR / "results" / "v07_causal_ablation"
RES_V07_THINK_REC = RES_V07 / "v07_qwen3_think_ablation_records.parquet"
RES_V07_THINK_SUM = RES_V07 / "v07_qwen3_think_ablation_summary.csv"
RES_V07_IQ4_REC = RES_V07 / "v07_iq4nl_template_ablation_records.parquet"
RES_V07_IQ4_SUM = RES_V07 / "v07_iq4nl_template_ablation_summary.csv"
RES_V07_DIFF = RES_V07 / "v07_modelfile_diff.json"
RES_V08 = BENCH_DIR / "results" / "v08_kami_excel_structuring"
RES_V09 = BENCH_DIR / "results" / "v09_egov_law_longctx"
PUB_DIR = BENCH_DIR / "publish"

APPROVED_SPDX = {"Apache-2.0", "MIT"}
FORBIDDEN_LOCAL_RE = re.compile(
    r"file:///|[A-Za-z]:[/\\]Users[/\\]|/Users/[^/\s]+/|/home/[^/\s]+/",
    re.I,
)
EXPECTED_MODELS = 9
V01_PER_MODEL = 100
V02_PER_MODEL = 100
V05_PER_MODEL_MODE = 200
V05_EXPECTED_MODELS = 30
V05_EXPECTED_RUNS = 60
V05_EXPECTED_ROWS = 12000
V05_REP_EXPECTED_MODELS = 23
V05_REP_EXPECTED_RUNS = 69
V05_REP_EXPECTED_ROWS = 13800
V07_THINK_EXPECTED_ROWS = 1200
V07_IQ4NL_EXPECTED_ROWS = 600
V06_ALLOWED_MODEL_COUNTS = {23}
V06_PER_MODEL_MODE = 200
V08_ALLOWED_MODEL_COUNTS = {30}
V08_PER_MODEL = 160
V09_ALLOWED_MODEL_COUNTS = {30}
V09_PER_MODEL = 120


def sanitize_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """pandas 由来 DataFrame の NaN を厳格な JSON null（Python None）へ変換する。"""
    cleaned: List[Dict[str, Any]] = []
    for row in records:
        cleaned.append({
            k: (None if isinstance(v, float) and math.isnan(v) else v)
            for k, v in row.items()
        })
    return cleaned


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci_95(k: int, n: int, z: float = 1.96) -> Dict[str, float]:
    """二項比率の Wilson 95%信頼区間（%表記）を算出する。"""
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / denom
    return {
        "k": int(k),
        "n": int(n),
        "pct": round(p * 100.0, 2),
        "ci95_low_pct": round((center - half) * 100.0, 2),
        "ci95_high_pct": round((center + half) * 100.0, 2),
    }


def _classify_non_ok(df_sub: pd.DataFrame) -> Dict[str, int]:
    """モデル構文異常・コンテキスト超過・タイムアウトをインフラ障害と分離集計する。"""
    nok = df_sub[~df_sub["call_ok"].astype(bool)] if "call_ok" in df_sub.columns else df_sub.iloc[0:0]
    counts = {"timeout": 0, "model_syntax_500": 0, "model_ctx_400": 0, "infra_or_unknown": 0}
    for _, row in nok.iterrows():
        et = str(row.get("error_type") or "")
        err = str(row.get("api_error") or "").lower()
        if et == "timeout":
            counts["timeout"] += 1
        elif "peg-native format" in err or "failed to parse tool call arguments" in err:
            counts["model_syntax_500"] += 1
        elif (
            "exceeds the available context size" in err
            or "maximum context length" in err
            or "max_model_len" in err
        ):
            counts["model_ctx_400"] += 1
        else:
            counts["infra_or_unknown"] += 1
    return counts


def mcnemar_exact(s_a: pd.Series, s_b: pd.Series) -> Dict[str, Any]:
    """対応のある2値正誤系列に対する McNemar 精密検定（二項両側検定）を行う。"""
    a = s_a.astype(bool)
    b = s_b.astype(bool)
    both_ok = int((a & b).sum())
    a_only = int((a & ~b).sum())
    b_only = int((~a & b).sum())
    both_fail = int((~a & ~b).sum())
    discordant = a_only + b_only
    pval = float(binomtest(min(a_only, b_only), discordant, 0.5).pvalue) if discordant > 0 else 1.0
    return {
        "n": int(len(a)),
        "both_ok": both_ok,
        "model_a_only": a_only,
        "model_b_only": b_only,
        "both_fail": both_fail,
        "p_value_exact": round(pval, 6),
        "significant_alpha_0_05": bool(pval < 0.05),
    }


def run_security_and_cleanliness_scan() -> Dict[str, Any]:
    """ローカル端末パス・秘密鍵・非公開指定トークンや巨大マスター本体の混入がないか検査する。"""
    forbidden_hits: List[str] = []
    oversized_files: List[Dict[str, Any]] = []
    extra_tokens = [
        t.strip() for t in os.environ.get("DETAMACHI_FORBIDDEN_TOKENS", "").split(",") if t.strip()
    ]

    for p in BENCH_DIR.rglob("*"):
        if not p.is_file():
            continue
        if p.name == "05_audit_and_summarize.py":
            continue
        size_mb = p.stat().st_size / (1024 * 1024)
        if size_mb > 5.0:
            oversized_files.append({"path": str(p.relative_to(BENCH_DIR)), "size_mb": round(size_mb, 2)})
        if p.suffix.lower() in {".py", ".md", ".json", ".jsonl", ".csv", ".txt"} or p.name.startswith("LICENSE"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if FORBIDDEN_LOCAL_RE.search(txt) or any(tok in txt for tok in extra_tokens):
                forbidden_hits.append(str(p.relative_to(BENCH_DIR)))

    return {
        "forbidden_url_hits": forbidden_hits,
        "oversized_files_gt_5mb": oversized_files,
        "clean_pass": len(forbidden_hits) == 0 and len(oversized_files) == 0,
    }


def main() -> None:
    PUB_DIR.mkdir(parents=True, exist_ok=True)
    checks: Dict[str, Dict[str, Any]] = {}

    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    elig = registry["eligible_models"]
    v05_reg = json.loads(V05_REG_PATH.read_text(encoding="utf-8"))
    v05_elig = v05_reg["eligible_models"]
    phase2b_env = json.loads(PHASE2B_ENV_PATH.read_text(encoding="utf-8"))
    phase2b_reg = json.loads(PHASE2B_REG_PATH.read_text(encoding="utf-8"))
    phase2b_models = phase2b_reg["models"]
    phase2b_deferred = [
        str(x["model"]) if isinstance(x, dict) else str(x)
        for x in (phase2b_env.get("pending_or_skipped") or {}).get("deferred_models", [])
    ]

    df_v01 = pd.read_parquet(RES_V01 / "eval_records.parquet")
    df_v02 = pd.read_parquet(RES_V02 / "eval_records.parquet")
    df_v03 = pd.read_parquet(RES_V03 / "fold_metrics.parquet")
    df_v04 = pd.read_parquet(RES_V04 / "telemetry_records.parquet")
    df_v05 = pd.read_parquet(RES_V05 / "eval_records.parquet")
    df_v05_rep = pd.read_parquet(RES_V05_REP_REC)
    df_v07_think = pd.read_parquet(RES_V07_THINK_REC)
    df_v07_iq4nl = pd.read_parquet(RES_V07_IQ4_REC)
    df_v06 = pd.read_parquet(RES_V06 / "eval_records.parquet")
    df_v08 = pd.read_parquet(RES_V08 / "eval_records.parquet")
    df_v09 = pd.read_parquet(RES_V09 / "eval_records.parquet")

    all_osi = (
        all(m["license_spdx"] in APPROVED_SPDX for m in elig)
        and all(m["license_spdx"] in APPROVED_SPDX for m in v05_elig)
        and all(m["license_spdx"] in APPROVED_SPDX for m in phase2b_models)
        and set(df_v06["license_spdx"]).issubset(APPROVED_SPDX)
        and set(df_v08["license_spdx"]).issubset(APPROVED_SPDX)
        and set(df_v09["license_spdx"]).issubset(APPROVED_SPDX)
    )
    checks["oss_license_purity"] = {
        "pass": (
            len(elig) == EXPECTED_MODELS
            and len(v05_elig) == V05_EXPECTED_MODELS
            and len(phase2b_models) in V08_ALLOWED_MODEL_COUNTS
            and all_osi
        ),
        "eligible_count": len(elig),
        "v05_eligible_count": len(v05_elig),
        "phase2b_eligible_count": len(phase2b_models),
        "excluded_count": registry["excluded_count"],
        "spdx_set": sorted(
            {m["license_spdx"] for m in elig}
            | {m["license_spdx"] for m in v05_elig}
            | {m["license_spdx"] for m in phase2b_models}
        ),
    }

    v01_ok = (
        len(df_v01) == V01_PER_MODEL * EXPECTED_MODELS
        and df_v01["model_name"].nunique() == EXPECTED_MODELS
        and set(df_v01["license_spdx"]).issubset(APPROVED_SPDX)
    )
    v02_ok = (
        len(df_v02) == V02_PER_MODEL * EXPECTED_MODELS
        and df_v02["model_name"].nunique() == EXPECTED_MODELS
        and set(df_v02["license_spdx"]).issubset(APPROVED_SPDX)
    )
    v03_ok = len(df_v03) == 45 and df_v03["scenario_id"].nunique() == 9
    v04_ok = len(df_v04) == (V01_PER_MODEL + V02_PER_MODEL) * EXPECTED_MODELS and df_v04["model_name"].nunique() == EXPECTED_MODELS
    v05_run_sizes = df_v05.groupby(["model_name", "mode"]).size()
    v05_ok = (
        len(df_v05) == V05_EXPECTED_ROWS
        and df_v05["model_name"].nunique() == V05_EXPECTED_MODELS
        and len(v05_run_sizes) == V05_EXPECTED_RUNS
        and bool((v05_run_sizes == V05_PER_MODEL_MODE).all())
        and set(df_v05["license_spdx"]).issubset(APPROVED_SPDX)
    )
    v05_rep_run_sizes = df_v05_rep.groupby(["model_name", "run_id"]).size()
    v05_rep_ok = (
        len(df_v05_rep) == V05_REP_EXPECTED_ROWS
        and df_v05_rep["model_name"].nunique() == V05_REP_EXPECTED_MODELS
        and len(v05_rep_run_sizes) == V05_REP_EXPECTED_RUNS
        and bool((v05_rep_run_sizes == V05_PER_MODEL_MODE).all())
        and set(df_v05_rep["run_id"].astype(int)) == {1, 2, 3}
        and set(df_v05_rep["license_spdx"]).issubset(APPROVED_SPDX)
    )
    v07_think_ok = (
        len(df_v07_think) == V07_THINK_EXPECTED_ROWS
        and df_v07_think["model_name"].nunique() == 3
        and set(df_v07_think["think_arm"]) == {"think=false", "think=true"}
        and set(df_v07_think["license_spdx"]).issubset(APPROVED_SPDX)
    )
    v07_iq4nl_ok = (
        len(df_v07_iq4nl) == V07_IQ4NL_EXPECTED_ROWS
        and df_v07_iq4nl["ablation_arm"].nunique() == 3
        and set(df_v07_iq4nl["license_spdx"]).issubset(APPROVED_SPDX)
    )
    v05_non_ok_cls = _classify_non_ok(df_v05)
    v06_models_n = int(df_v06["model_name"].nunique())
    v06_run_sizes = df_v06.groupby(["model_name", "mode"]).size()
    v06_non_ok_cls = _classify_non_ok(df_v06)
    v06_non_ok_total = sum(v06_non_ok_cls.values())
    v06_non_ok_allowed = bool(
        v06_non_ok_cls["infra_or_unknown"] == 0 and v06_non_ok_total <= 20
    )
    v06_ok = (
        v06_models_n in V06_ALLOWED_MODEL_COUNTS
        and set(df_v06["mode"]) == {"before", "after"}
        and len(v06_run_sizes) == v06_models_n * 2
        and bool((v06_run_sizes == V06_PER_MODEL_MODE).all())
        and len(df_v06) == v06_models_n * V06_PER_MODEL_MODE * 2
        and int(df_v06.duplicated(subset=["model_name", "mode", "task_id"]).sum()) == 0
        and v06_non_ok_allowed
        and float(df_v06["gpu_offload_pct"].min()) == 100.0
        and set(df_v06["license_spdx"]).issubset(APPROVED_SPDX)
    )
    v08_models_n = int(df_v08["model_name"].nunique())
    v08_run_sizes = df_v08.groupby("model_name").size()
    v08_non_ok_cls = _classify_non_ok(df_v08)
    v08_non_ok_allowed = bool(
        v08_non_ok_cls["infra_or_unknown"] == 0 and sum(v08_non_ok_cls.values()) <= 5
    )
    v08_ok = (
        v08_models_n in V08_ALLOWED_MODEL_COUNTS
        and bool((v08_run_sizes == V08_PER_MODEL).all())
        and len(df_v08) == v08_models_n * V08_PER_MODEL
        and int(df_v08.duplicated(subset=["model_name", "task_id"]).sum()) == 0
        and v08_non_ok_allowed
        and float(df_v08["gpu_offload_pct"].min()) == 100.0
        and set(df_v08["license_spdx"]).issubset(APPROVED_SPDX)
    )
    v09_models_n = int(df_v09["model_name"].nunique())
    v09_run_sizes = df_v09.groupby("model_name").size()
    v09_non_ok_cls = _classify_non_ok(df_v09)
    v09_non_ok_allowed = bool(
        v09_non_ok_cls["infra_or_unknown"] == 0
        and (v09_non_ok_cls["timeout"] + v09_non_ok_cls["model_syntax_500"]) <= 5
    )
    v09_ok = (
        v09_models_n in V09_ALLOWED_MODEL_COUNTS
        and bool((v09_run_sizes == V09_PER_MODEL).all())
        and len(df_v09) == v09_models_n * V09_PER_MODEL
        and int(df_v09.duplicated(subset=["model_name", "task_id"]).sum()) == 0
        and v09_non_ok_allowed
        and float(df_v09["gpu_offload_pct"].min()) == 100.0
        and set(df_v09["license_spdx"]).issubset(APPROVED_SPDX)
    )

    total_audited_rows = (
        int(len(df_v01)) + int(len(df_v02)) + int(len(df_v03)) + int(len(df_v04))
        + int(len(df_v05)) + int(len(df_v05_rep))
        + int(len(df_v07_think)) + int(len(df_v07_iq4nl))
        + int(len(df_v06)) + int(len(df_v08)) + int(len(df_v09))
    )
    v05_rep_extra_runs = int(len(df_v05_rep[df_v05_rep["run_id"].astype(int).isin([2, 3])]))
    unique_llm_inferences = (
        int(len(df_v01)) + int(len(df_v02)) + int(len(df_v05)) + v05_rep_extra_runs
        + 800 + int(len(df_v06)) + int(len(df_v08)) + int(len(df_v09))
    )

    checks["record_completeness"] = {
        "pass": bool(
            v01_ok and v02_ok and v03_ok and v04_ok and v05_ok and v05_rep_ok
            and v07_think_ok and v07_iq4nl_ok and v06_ok and v08_ok and v09_ok
        ),
        "v01_rows": int(len(df_v01)),
        "v02_rows": int(len(df_v02)),
        "v03_rows": int(len(df_v03)),
        "v04_rows": int(len(df_v04)),
        "v05_rows": int(len(df_v05)),
        "v05_runs": int(len(v05_run_sizes)),
        "v05_model_ctx_error_count": v05_non_ok_cls["model_ctx_400"],
        "v05_model_syntax_error_count": v05_non_ok_cls["model_syntax_500"],
        "v05_rep_rows": int(len(df_v05_rep)),
        "v05_rep_runs": int(len(v05_rep_run_sizes)),
        "v07_think_rows": int(len(df_v07_think)),
        "v07_iq4nl_rows": int(len(df_v07_iq4nl)),
        "v06_rows": int(len(df_v06)),
        "v06_models": v06_models_n,
        "v06_timeout_count": v06_non_ok_cls["timeout"],
        "v06_model_syntax_error_count": v06_non_ok_cls["model_syntax_500"],
        "v06_model_ctx_error_count": v06_non_ok_cls["model_ctx_400"],
        "v08_rows": int(len(df_v08)),
        "v08_models": v08_models_n,
        "v08_model_syntax_error_count": v08_non_ok_cls["model_syntax_500"],
        "v09_rows": int(len(df_v09)),
        "v09_models": v09_models_n,
        "v09_model_syntax_error_count": v09_non_ok_cls["model_syntax_500"],
        "v09_model_ctx_error_count": v09_non_ok_cls["model_ctx_400"],
        "phase2b_rows": int(len(df_v06) + len(df_v08) + len(df_v09)),
        "phase2b_deferred_models": phase2b_deferred,
        "total_audited_rows": total_audited_rows,
        "unique_llm_inferences": unique_llm_inferences,
    }

    clean_scan = run_security_and_cleanliness_scan()
    checks["cleanliness_and_privacy"] = {
        "pass": clean_scan["clean_pass"],
        **clean_scan,
    }

    v01_sum = sanitize_records(pd.read_csv(RES_V01 / "summary_by_model.csv", encoding="utf-8-sig").to_dict(orient="records"))
    v01_cat = sanitize_records(pd.read_csv(RES_V01 / "summary_by_category.csv", encoding="utf-8-sig").to_dict(orient="records"))
    v02_sum = sanitize_records(pd.read_csv(RES_V02 / "summary_by_model.csv", encoding="utf-8-sig").to_dict(orient="records"))
    v02_cat = sanitize_records(pd.read_csv(RES_V02 / "summary_by_category.csv", encoding="utf-8-sig").to_dict(orient="records"))
    v03_sum = sanitize_records(pd.read_csv(RES_V03 / "summary_by_scenario.csv", encoding="utf-8-sig").to_dict(orient="records"))
    v03_reg = sanitize_records(pd.read_csv(RES_V03 / "regional_bias_summary.csv", encoding="utf-8-sig").to_dict(orient="records"))
    v04_sum = sanitize_records(pd.read_csv(RES_V04 / "summary_by_model.csv", encoding="utf-8-sig").to_dict(orient="records"))
    v05_mod = sanitize_records(pd.read_csv(RES_V05 / "summary_by_model_mode.csv", encoding="utf-8-sig").to_dict(orient="records"))
    v05_comp = sanitize_records(pd.read_csv(RES_V05 / "before_after_comparison.csv", encoding="utf-8-sig").to_dict(orient="records"))
    v05_cat = sanitize_records(pd.read_csv(RES_V05 / "summary_by_category.csv", encoding="utf-8-sig").to_dict(orient="records"))
    v05_rep_sum = sanitize_records(pd.read_csv(RES_V05_REP_SUM, encoding="utf-8-sig").to_dict(orient="records"))
    df_v05_flips = pd.read_csv(RES_V05_REP_FLIPS, encoding="utf-8-sig")
    v05_rep_env = json.loads(V05_REP_ENV.read_text(encoding="utf-8"))
    v05_ext6_env = json.loads(V05_EXT6_ENV.read_text(encoding="utf-8"))
    v05_llmjp41_env = json.loads(V05_LLMJP41_ENV.read_text(encoding="utf-8"))
    v05_swallow_env = json.loads(V05_SWALLOW_ENV.read_text(encoding="utf-8"))
    v05_elyza_env = json.loads(V05_ELYZA_ENV.read_text(encoding="utf-8"))
    v05_wave3_env = json.loads(V05_WAVE3_ENV.read_text(encoding="utf-8"))
    v05_wave4_env = json.loads(V05_WAVE4_ENV.read_text(encoding="utf-8"))
    v07_think_sum = sanitize_records(pd.read_csv(RES_V07_THINK_SUM, encoding="utf-8-sig").to_dict(orient="records"))
    v07_iq4nl_sum = sanitize_records(pd.read_csv(RES_V07_IQ4_SUM, encoding="utf-8-sig").to_dict(orient="records"))
    v07_diff_raw = json.loads(RES_V07_DIFF.read_text(encoding="utf-8"))
    v07_modelfile_diff_summary = {
        arm: {
            "renderer": str(v07_diff_raw[arm].get("renderer") or ""),
            "parser": str(v07_diff_raw[arm].get("parser") or ""),
            "capabilities": list(v07_diff_raw[arm].get("capabilities") or []),
            "parameters": str(v07_diff_raw[arm].get("parameters") or ""),
            "details": dict(v07_diff_raw[arm].get("details") or {}),
            "template_chars": len(str(v07_diff_raw[arm].get("template") or "")),
            "has_official_renderer_parser": bool(
                v07_diff_raw[arm].get("renderer") and v07_diff_raw[arm].get("parser")
            ),
        }
        for arm in ["official_gemma4_12b", "self_iq4_nl"]
        if arm in v07_diff_raw
    }
    v03_spec = json.loads(V03_SPEC.read_text(encoding="utf-8"))

    # Phase 2B (V06 / V08 / V09) 集計CSVおよびメタデータ読込
    v06_mod = sanitize_records(pd.read_csv(RES_V06 / "summary_by_model_mode.csv", encoding="utf-8-sig").to_dict(orient="records"))
    v06_comp = sanitize_records(pd.read_csv(RES_V06 / "before_after_comparison.csv", encoding="utf-8-sig").to_dict(orient="records"))
    v06_cat = sanitize_records(pd.read_csv(RES_V06 / "category_breakdown.csv", encoding="utf-8-sig").to_dict(orient="records"))
    v06_trap = sanitize_records(pd.read_csv(RES_V06 / "trap_subtype_breakdown.csv", encoding="utf-8-sig").to_dict(orient="records"))
    v08_sum = sanitize_records(pd.read_csv(RES_V08 / "model_summary.csv", encoding="utf-8-sig").to_dict(orient="records"))
    v08_cat = sanitize_records(pd.read_csv(RES_V08 / "category_breakdown.csv", encoding="utf-8-sig").to_dict(orient="records"))
    v08_sub = sanitize_records(pd.read_csv(RES_V08 / "subtype_breakdown.csv", encoding="utf-8-sig").to_dict(orient="records"))
    v09_sum = sanitize_records(pd.read_csv(RES_V09 / "model_summary.csv", encoding="utf-8-sig").to_dict(orient="records"))
    v09_ldm = sanitize_records(pd.read_csv(RES_V09 / "length_degradation_matrix.csv", encoding="utf-8-sig").to_dict(orient="records"))
    v09_cat = sanitize_records(pd.read_csv(RES_V09 / "category_breakdown.csv", encoding="utf-8-sig").to_dict(orient="records"))
    v09_laws_manifest = json.loads(V09_LAWS.read_text(encoding="utf-8"))

    # Wilson 95%CI を V01 / V02 / 合算200問 / V05 / V06 / V08 / V09 に対して算出
    wilson_stats: Dict[str, Any] = {
        "v01": {}, "v02": {}, "combined_200": {},
        "v05_before": {}, "v05_after": {},
        "v06_before": {}, "v06_after": {},
        "v08": {}, "v09": {},
    }
    for m_name in sorted(df_v01["model_name"].unique()):
        s1 = df_v01[df_v01["model_name"] == m_name].set_index("item_id")["is_correct"]
        s2 = df_v02[df_v02["model_name"] == m_name].set_index("item_id")["exact_match"]
        wilson_stats["v01"][m_name] = wilson_ci_95(int(s1.sum()), len(s1))
        wilson_stats["v02"][m_name] = wilson_ci_95(int(s2.sum()), len(s2))
        wilson_stats["combined_200"][m_name] = wilson_ci_95(int(s1.sum() + s2.sum()), len(s1) + len(s2))
    for m_name in sorted(df_v05["model_name"].unique()):
        s5b = df_v05[(df_v05["model_name"] == m_name) & (df_v05["mode"] == "before")].set_index("task_id")["is_correct"]
        s5a = df_v05[(df_v05["model_name"] == m_name) & (df_v05["mode"] == "after")].set_index("task_id")["is_correct"]
        wilson_stats["v05_before"][m_name] = wilson_ci_95(int(s5b.sum()), len(s5b))
        wilson_stats["v05_after"][m_name] = wilson_ci_95(int(s5a.sum()), len(s5a))
    for m_name in sorted(df_v06["model_name"].unique()):
        s6b = df_v06[(df_v06["model_name"] == m_name) & (df_v06["mode"] == "before")].set_index("task_id")["is_correct"]
        s6a = df_v06[(df_v06["model_name"] == m_name) & (df_v06["mode"] == "after")].set_index("task_id")["is_correct"]
        wilson_stats["v06_before"][m_name] = wilson_ci_95(int(s6b.sum()), len(s6b))
        wilson_stats["v06_after"][m_name] = wilson_ci_95(int(s6a.sum()), len(s6a))
    for m_name in sorted(df_v08["model_name"].unique()):
        s8 = df_v08[df_v08["model_name"] == m_name].set_index("task_id")["is_correct"]
        wilson_stats["v08"][m_name] = wilson_ci_95(int(s8.sum()), len(s8))
    for m_name in sorted(df_v09["model_name"].unique()):
        s9 = df_v09[df_v09["model_name"] == m_name].set_index("task_id")["is_correct"]
        wilson_stats["v09"][m_name] = wilson_ci_95(int(s9.sum()), len(s9))

    # summary_by_model 行にも 95%CI を追記
    for r in v01_sum:
        w = wilson_stats["v01"][r["model_name"]]
        r["ci95_low_pct"] = w["ci95_low_pct"]
        r["ci95_high_pct"] = w["ci95_high_pct"]
    for r in v02_sum:
        w = wilson_stats["v02"][r["model_name"]]
        r["ci95_low_pct"] = w["ci95_low_pct"]
        r["ci95_high_pct"] = w["ci95_high_pct"]

    # McNemar 精密検定（主要ペア）
    def pair_series(df: pd.DataFrame, col: str, m_a: str, m_b: str, id_col: str = "item_id") -> tuple[pd.Series, pd.Series]:
        sa = df[df["model_name"] == m_a].set_index(id_col)[col].sort_index()
        sb = df[df["model_name"] == m_b].set_index(id_col)[col].sort_index()
        return sa, sb

    df_v05_bef = df_v05[df_v05["mode"] == "before"]
    df_v05_aft = df_v05[df_v05["mode"] == "after"]
    df_v06_bef = df_v06[df_v06["mode"] == "before"]
    df_v06_aft = df_v06[df_v06["mode"] == "after"]

    def maybe_mcnemar(df: pd.DataFrame, col: str, m_a: str, m_b: str, id_col: str = "task_id") -> Any:
        models_here = set(df["model_name"].unique())
        if m_a not in models_here or m_b not in models_here:
            return None
        return mcnemar_exact(*pair_series(df, col, m_a, m_b, id_col=id_col))

    off_12b = "gemma4:12b"
    self_12b = "hf.co/japan-opendata/gemma-4-12b-it-iq4_nl-gguf"
    sa1, sb1 = pair_series(df_v01, "is_correct", off_12b, self_12b)
    sa2, sb2 = pair_series(df_v02, "exact_match", off_12b, self_12b)
    sa5_b, sb5_b = pair_series(df_v05_bef, "is_correct", off_12b, self_12b, id_col="task_id")
    sa5_a, sb5_a = pair_series(df_v05_aft, "is_correct", off_12b, self_12b, id_col="task_id")

    v05_before_vs_after_mcnemar = {
        m_name: mcnemar_exact(
            df_v05_bef[df_v05_bef["model_name"] == m_name].set_index("task_id")["is_correct"].sort_index(),
            df_v05_aft[df_v05_aft["model_name"] == m_name].set_index("task_id")["is_correct"].sort_index(),
        )
        for m_name in sorted(df_v05["model_name"].unique())
    }
    v06_before_vs_after_mcnemar = {
        m_name: mcnemar_exact(
            df_v06_bef[df_v06_bef["model_name"] == m_name].set_index("task_id")["is_correct"].sort_index(),
            df_v06_aft[df_v06_aft["model_name"] == m_name].set_index("task_id")["is_correct"].sort_index(),
        )
        for m_name in sorted(df_v06["model_name"].unique())
    }

    jp41_33b = "hf.co/llm-jp/llm-jp-4.1-33b-thinking-gguf:Q4_K_M"
    jp41_32b = "hf.co/llm-jp/llm-jp-4.1-32b-a3b-thinking-gguf:Q4_K_M"
    jp41_8b = "hf.co/llm-jp/llm-jp-4.1-8b-thinking-gguf:Q4_K_M"
    jp31_13b = "hf.co/mmnga/llm-jp-3.1-13b-instruct4-gguf:Q4_K_M"
    sw_q32 = "hf.co/tokyotech-llm/Qwen3-Swallow-32B-RL-v0.2-AWQ-INT4"
    sw_q8 = "hf.co/tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2-AWQ-INT4"
    sw_g20 = "hf.co/tokyotech-llm/GPT-OSS-Swallow-20B-RL-v0.1-MXFP4"
    el_33b = "hf.co/elyza/ELYZA-Thinking-1.0-llm-jp-4-33b"
    el_32b = "hf.co/elyza/ELYZA-Thinking-1.0-llm-jp-4-32b-a3b"
    el_q32 = "hf.co/elyza/ELYZA-Thinking-1.0-Qwen-32B"
    cat_think = "hf.co/cyberagent/CAT-Thinking-8B"
    cat_paws = "hf.co/cyberagent/CAT-Paws-8B"
    sar_3b = "hf.co/sbintuitions/sarashina2.2-3b-instruct-v0.1"
    gemma4_bf16 = "gemma4-bf16-exact:12b"
    gemma4_7d = "gemma4-7d-4bit:12b"
    qwen3_7d = "qwen3-7d-4bit:1.7b"

    def _pair_5suites(m_a: str, m_b: str) -> Dict[str, Any]:
        return {
            "model_a": m_a,
            "model_b": m_b,
            "v05_before": mcnemar_exact(*pair_series(df_v05_bef, "is_correct", m_a, m_b, id_col="task_id")),
            "v05_after": mcnemar_exact(*pair_series(df_v05_aft, "is_correct", m_a, m_b, id_col="task_id")),
            "v06_after": mcnemar_exact(*pair_series(df_v06_aft, "is_correct", m_a, m_b, id_col="task_id")),
            "v08": mcnemar_exact(*pair_series(df_v08, "is_correct", m_a, m_b, id_col="task_id")),
            "v09": mcnemar_exact(*pair_series(df_v09, "is_correct", m_a, m_b, id_col="task_id")),
        }

    def _pair_notool(m_a: str, m_b: str) -> Dict[str, Any]:
        return {
            "model_a": m_a,
            "model_b": m_b,
            "v05_before": mcnemar_exact(*pair_series(df_v05_bef, "is_correct", m_a, m_b, id_col="task_id")),
            "v08": mcnemar_exact(*pair_series(df_v08, "is_correct", m_a, m_b, id_col="task_id")),
            "v09": mcnemar_exact(*pair_series(df_v09, "is_correct", m_a, m_b, id_col="task_id")),
        }

    mcnemar_tests: Dict[str, Any] = {
        "gemma4_official_vs_self_iq4nl": {
            "model_a": off_12b,
            "model_b": self_12b,
            "v01": mcnemar_exact(sa1, sb1),
            "v02": mcnemar_exact(sa2, sb2),
            "combined_200": mcnemar_exact(pd.concat([sa1, sa2]), pd.concat([sb1, sb2])),
            "v05_before": mcnemar_exact(sa5_b, sb5_b),
            "v05_after": mcnemar_exact(sa5_a, sb5_a),
            "v06_after": mcnemar_exact(*pair_series(df_v06_aft, "is_correct", off_12b, self_12b, id_col="task_id")),
            "v08": mcnemar_exact(*pair_series(df_v08, "is_correct", off_12b, self_12b, id_col="task_id")),
            "v09": mcnemar_exact(*pair_series(df_v09, "is_correct", off_12b, self_12b, id_col="task_id")),
        },
        "gemma4_official_vs_qwen3_14b": {
            "model_a": off_12b,
            "model_b": "qwen3:14b",
            "v01": mcnemar_exact(*pair_series(df_v01, "is_correct", off_12b, "qwen3:14b")),
            "v02": mcnemar_exact(*pair_series(df_v02, "exact_match", off_12b, "qwen3:14b")),
            "v05_after": mcnemar_exact(*pair_series(df_v05_aft, "is_correct", off_12b, "qwen3:14b", id_col="task_id")),
            "v06_after": mcnemar_exact(*pair_series(df_v06_aft, "is_correct", off_12b, "qwen3:14b", id_col="task_id")),
            "v08": mcnemar_exact(*pair_series(df_v08, "is_correct", off_12b, "qwen3:14b", id_col="task_id")),
            "v09": mcnemar_exact(*pair_series(df_v09, "is_correct", off_12b, "qwen3:14b", id_col="task_id")),
        },
        "gemma4_official_vs_qwen3_32b": {
            "model_a": off_12b,
            "model_b": "qwen3:32b",
            "v01": mcnemar_exact(*pair_series(df_v01, "is_correct", off_12b, "qwen3:32b")),
            "v02": mcnemar_exact(*pair_series(df_v02, "exact_match", off_12b, "qwen3:32b")),
            "v05_after": mcnemar_exact(*pair_series(df_v05_aft, "is_correct", off_12b, "qwen3:32b", id_col="task_id")),
            **({k: v for k, v in [
                ("v06_after", maybe_mcnemar(df_v06_aft, "is_correct", off_12b, "qwen3:32b")),
                ("v08", maybe_mcnemar(df_v08, "is_correct", off_12b, "qwen3:32b")),
                ("v09", maybe_mcnemar(df_v09, "is_correct", off_12b, "qwen3:32b")),
            ] if v is not None}),
        },
        "gemma4_official_vs_gpt_oss_20b": {
            "model_a": off_12b,
            "model_b": "gpt-oss:20b",
            "v05_after": mcnemar_exact(*pair_series(df_v05_aft, "is_correct", off_12b, "gpt-oss:20b", id_col="task_id")),
            "v06_after": mcnemar_exact(*pair_series(df_v06_aft, "is_correct", off_12b, "gpt-oss:20b", id_col="task_id")),
            "v08": mcnemar_exact(*pair_series(df_v08, "is_correct", off_12b, "gpt-oss:20b", id_col="task_id")),
            "v09": mcnemar_exact(*pair_series(df_v09, "is_correct", off_12b, "gpt-oss:20b", id_col="task_id")),
        },
        "gemma4_official_vs_granite4_32b": {
            "model_a": off_12b,
            "model_b": "granite4:32b-a9b-h",
            "v05_after": mcnemar_exact(*pair_series(df_v05_aft, "is_correct", off_12b, "granite4:32b-a9b-h", id_col="task_id")),
            **({k: v for k, v in [
                ("v06_after", maybe_mcnemar(df_v06_aft, "is_correct", off_12b, "granite4:32b-a9b-h")),
                ("v08", maybe_mcnemar(df_v08, "is_correct", off_12b, "granite4:32b-a9b-h")),
                ("v09", maybe_mcnemar(df_v09, "is_correct", off_12b, "granite4:32b-a9b-h")),
            ] if v is not None}),
        },
        "gemma4_official_vs_mistral_v06_after": {
            "model_a": off_12b,
            "model_b": "mistral-small3.2:24b",
            "v06_after": mcnemar_exact(*pair_series(df_v06_aft, "is_correct", off_12b, "mistral-small3.2:24b", id_col="task_id")),
        },
        "iq4nl_vs_gpt_oss_v09": {
            "model_a": self_12b,
            "model_b": "gpt-oss:20b",
            "v09": mcnemar_exact(*pair_series(df_v09, "is_correct", self_12b, "gpt-oss:20b", id_col="task_id")),
        },
        "llmjp41_33b_vs_llmjp31_13b": {
            "model_a": jp41_33b,
            "model_b": jp31_13b,
            "v05_after": mcnemar_exact(*pair_series(df_v05_aft, "is_correct", jp41_33b, jp31_13b, id_col="task_id")),
            "v08": mcnemar_exact(*pair_series(df_v08, "is_correct", jp41_33b, jp31_13b, id_col="task_id")),
            "v09": mcnemar_exact(*pair_series(df_v09, "is_correct", jp41_33b, jp31_13b, id_col="task_id")),
        },
        "llmjp41_32b_a3b_vs_llmjp31_13b": {
            "model_a": jp41_32b,
            "model_b": jp31_13b,
            "v05_after": mcnemar_exact(*pair_series(df_v05_aft, "is_correct", jp41_32b, jp31_13b, id_col="task_id")),
            "v08": mcnemar_exact(*pair_series(df_v08, "is_correct", jp41_32b, jp31_13b, id_col="task_id")),
            "v09": mcnemar_exact(*pair_series(df_v09, "is_correct", jp41_32b, jp31_13b, id_col="task_id")),
        },
        "llmjp41_8b_vs_llmjp31_13b": {
            "model_a": jp41_8b,
            "model_b": jp31_13b,
            "v05_after": mcnemar_exact(*pair_series(df_v05_aft, "is_correct", jp41_8b, jp31_13b, id_col="task_id")),
            "v08": mcnemar_exact(*pair_series(df_v08, "is_correct", jp41_8b, jp31_13b, id_col="task_id")),
            "v09": mcnemar_exact(*pair_series(df_v09, "is_correct", jp41_8b, jp31_13b, id_col="task_id")),
        },
        "llmjp41_33b_vs_gemma4_12b": {
            "model_a": jp41_33b,
            "model_b": off_12b,
            "v05_after": mcnemar_exact(*pair_series(df_v05_aft, "is_correct", jp41_33b, off_12b, id_col="task_id")),
            "v06_after": mcnemar_exact(*pair_series(df_v06_aft, "is_correct", jp41_33b, off_12b, id_col="task_id")),
            "v08": mcnemar_exact(*pair_series(df_v08, "is_correct", jp41_33b, off_12b, id_col="task_id")),
            "v09": mcnemar_exact(*pair_series(df_v09, "is_correct", jp41_33b, off_12b, id_col="task_id")),
        },
        "llmjp41_32b_a3b_vs_gemma4_12b": {
            "model_a": jp41_32b,
            "model_b": off_12b,
            "v05_after": mcnemar_exact(*pair_series(df_v05_aft, "is_correct", jp41_32b, off_12b, id_col="task_id")),
            "v06_after": mcnemar_exact(*pair_series(df_v06_aft, "is_correct", jp41_32b, off_12b, id_col="task_id")),
            "v08": mcnemar_exact(*pair_series(df_v08, "is_correct", jp41_32b, off_12b, id_col="task_id")),
            "v09": mcnemar_exact(*pair_series(df_v09, "is_correct", jp41_32b, off_12b, id_col="task_id")),
        },
        "llmjp41_33b_vs_llmjp41_32b_a3b": {
            "model_a": jp41_33b,
            "model_b": jp41_32b,
            "v05_after": mcnemar_exact(*pair_series(df_v05_aft, "is_correct", jp41_33b, jp41_32b, id_col="task_id")),
            "v06_after": mcnemar_exact(*pair_series(df_v06_aft, "is_correct", jp41_33b, jp41_32b, id_col="task_id")),
            "v08": mcnemar_exact(*pair_series(df_v08, "is_correct", jp41_33b, jp41_32b, id_col="task_id")),
            "v09": mcnemar_exact(*pair_series(df_v09, "is_correct", jp41_33b, jp41_32b, id_col="task_id")),
        },
        "swallow_qwen3_32b_vs_base_qwen3_32b": {
            "model_a": sw_q32,
            "model_b": "qwen3:32b",
            "v05_before": mcnemar_exact(*pair_series(df_v05_bef, "is_correct", sw_q32, "qwen3:32b", id_col="task_id")),
            "v05_after": mcnemar_exact(*pair_series(df_v05_aft, "is_correct", sw_q32, "qwen3:32b", id_col="task_id")),
            "v06_after": mcnemar_exact(*pair_series(df_v06_aft, "is_correct", sw_q32, "qwen3:32b", id_col="task_id")),
            "v08": mcnemar_exact(*pair_series(df_v08, "is_correct", sw_q32, "qwen3:32b", id_col="task_id")),
            "v09": mcnemar_exact(*pair_series(df_v09, "is_correct", sw_q32, "qwen3:32b", id_col="task_id")),
        },
        "swallow_qwen3_8b_vs_base_qwen3_8b": {
            "model_a": sw_q8,
            "model_b": "qwen3:8b",
            "v05_before": mcnemar_exact(*pair_series(df_v05_bef, "is_correct", sw_q8, "qwen3:8b", id_col="task_id")),
            "v05_after": mcnemar_exact(*pair_series(df_v05_aft, "is_correct", sw_q8, "qwen3:8b", id_col="task_id")),
            "v06_after": mcnemar_exact(*pair_series(df_v06_aft, "is_correct", sw_q8, "qwen3:8b", id_col="task_id")),
            "v08": mcnemar_exact(*pair_series(df_v08, "is_correct", sw_q8, "qwen3:8b", id_col="task_id")),
            "v09": mcnemar_exact(*pair_series(df_v09, "is_correct", sw_q8, "qwen3:8b", id_col="task_id")),
        },
        "swallow_gptoss_20b_vs_base_gptoss_20b": {
            "model_a": sw_g20,
            "model_b": "gpt-oss:20b",
            "v05_before": mcnemar_exact(*pair_series(df_v05_bef, "is_correct", sw_g20, "gpt-oss:20b", id_col="task_id")),
            "v05_after": mcnemar_exact(*pair_series(df_v05_aft, "is_correct", sw_g20, "gpt-oss:20b", id_col="task_id")),
            "v06_after": mcnemar_exact(*pair_series(df_v06_aft, "is_correct", sw_g20, "gpt-oss:20b", id_col="task_id")),
            "v08": mcnemar_exact(*pair_series(df_v08, "is_correct", sw_g20, "gpt-oss:20b", id_col="task_id")),
            "v09": mcnemar_exact(*pair_series(df_v09, "is_correct", sw_g20, "gpt-oss:20b", id_col="task_id")),
        },
        "swallow_qwen3_32b_vs_llmjp41_33b": {
            "model_a": sw_q32,
            "model_b": jp41_33b,
            "v05_before": mcnemar_exact(*pair_series(df_v05_bef, "is_correct", sw_q32, jp41_33b, id_col="task_id")),
            "v05_after": mcnemar_exact(*pair_series(df_v05_aft, "is_correct", sw_q32, jp41_33b, id_col="task_id")),
            "v06_after": mcnemar_exact(*pair_series(df_v06_aft, "is_correct", sw_q32, jp41_33b, id_col="task_id")),
            "v08": mcnemar_exact(*pair_series(df_v08, "is_correct", sw_q32, jp41_33b, id_col="task_id")),
            "v09": mcnemar_exact(*pair_series(df_v09, "is_correct", sw_q32, jp41_33b, id_col="task_id")),
        },
        "elyza_llmjp4_33b_vs_llmjp41_33b": {
            "model_a": el_33b,
            "model_b": jp41_33b,
            "v05_before": mcnemar_exact(*pair_series(df_v05_bef, "is_correct", el_33b, jp41_33b, id_col="task_id")),
            "v05_after": mcnemar_exact(*pair_series(df_v05_aft, "is_correct", el_33b, jp41_33b, id_col="task_id")),
            "v06_after": mcnemar_exact(*pair_series(df_v06_aft, "is_correct", el_33b, jp41_33b, id_col="task_id")),
            "v08": mcnemar_exact(*pair_series(df_v08, "is_correct", el_33b, jp41_33b, id_col="task_id")),
            "v09": mcnemar_exact(*pair_series(df_v09, "is_correct", el_33b, jp41_33b, id_col="task_id")),
        },
        "elyza_llmjp4_32b_a3b_vs_llmjp41_32b_a3b": {
            "model_a": el_32b,
            "model_b": jp41_32b,
            "v05_before": mcnemar_exact(*pair_series(df_v05_bef, "is_correct", el_32b, jp41_32b, id_col="task_id")),
            "v05_after": mcnemar_exact(*pair_series(df_v05_aft, "is_correct", el_32b, jp41_32b, id_col="task_id")),
            "v06_after": mcnemar_exact(*pair_series(df_v06_aft, "is_correct", el_32b, jp41_32b, id_col="task_id")),
            "v08": mcnemar_exact(*pair_series(df_v08, "is_correct", el_32b, jp41_32b, id_col="task_id")),
            "v09": mcnemar_exact(*pair_series(df_v09, "is_correct", el_32b, jp41_32b, id_col="task_id")),
        },
        "elyza_llmjp4_33b_vs_swallow_qwen3_32b": {
            "model_a": el_33b,
            "model_b": sw_q32,
            "v05_before": mcnemar_exact(*pair_series(df_v05_bef, "is_correct", el_33b, sw_q32, id_col="task_id")),
            "v05_after": mcnemar_exact(*pair_series(df_v05_aft, "is_correct", el_33b, sw_q32, id_col="task_id")),
            "v06_after": mcnemar_exact(*pair_series(df_v06_aft, "is_correct", el_33b, sw_q32, id_col="task_id")),
            "v08": mcnemar_exact(*pair_series(df_v08, "is_correct", el_33b, sw_q32, id_col="task_id")),
            "v09": mcnemar_exact(*pair_series(df_v09, "is_correct", el_33b, sw_q32, id_col="task_id")),
        },
        "elyza_llmjp4_33b_vs_elyza_llmjp4_32b_a3b": {
            "model_a": el_33b,
            "model_b": el_32b,
            "v05_before": mcnemar_exact(*pair_series(df_v05_bef, "is_correct", el_33b, el_32b, id_col="task_id")),
            "v05_after": mcnemar_exact(*pair_series(df_v05_aft, "is_correct", el_33b, el_32b, id_col="task_id")),
            "v06_after": mcnemar_exact(*pair_series(df_v06_aft, "is_correct", el_33b, el_32b, id_col="task_id")),
            "v08": mcnemar_exact(*pair_series(df_v08, "is_correct", el_33b, el_32b, id_col="task_id")),
            "v09": mcnemar_exact(*pair_series(df_v09, "is_correct", el_33b, el_32b, id_col="task_id")),
        },
        "elyza_llmjp4_33b_vs_elyza_qwen_32b": {
            "model_a": el_33b,
            "model_b": el_q32,
            "v05_before": mcnemar_exact(*pair_series(df_v05_bef, "is_correct", el_33b, el_q32, id_col="task_id")),
            "v08": mcnemar_exact(*pair_series(df_v08, "is_correct", el_33b, el_q32, id_col="task_id")),
            "v09": mcnemar_exact(*pair_series(df_v09, "is_correct", el_33b, el_q32, id_col="task_id")),
        },
        "elyza_qwen_32b_vs_qwen3_32b": {
            "model_a": el_q32,
            "model_b": "qwen3:32b",
            "v05_before": mcnemar_exact(*pair_series(df_v05_bef, "is_correct", el_q32, "qwen3:32b", id_col="task_id")),
            "v08": mcnemar_exact(*pair_series(df_v08, "is_correct", el_q32, "qwen3:32b", id_col="task_id")),
            "v09": mcnemar_exact(*pair_series(df_v09, "is_correct", el_q32, "qwen3:32b", id_col="task_id")),
        },
        "cat_thinking_8b_vs_swallow_qwen3_8b": _pair_5suites(cat_think, sw_q8),
        "cat_paws_8b_vs_cat_thinking_8b": _pair_5suites(cat_paws, cat_think),
        "cat_paws_8b_vs_swallow_qwen3_8b": _pair_5suites(cat_paws, sw_q8),
        "cat_thinking_8b_vs_qwen3_8b": _pair_5suites(cat_think, "qwen3:8b"),
        "cat_paws_8b_vs_qwen3_8b": _pair_5suites(cat_paws, "qwen3:8b"),
        "cat_thinking_8b_vs_llmjp41_8b": _pair_5suites(cat_think, jp41_8b),
        "sarashina22_3b_vs_qwen3_1_7b": _pair_notool(sar_3b, "qwen3:1.7b"),
        "sarashina22_3b_vs_qwen25_coder_1_5b": _pair_notool(sar_3b, "qwen2.5-coder:1.5b"),
        "sarashina22_3b_vs_llmjp31_13b": _pair_notool(sar_3b, jp31_13b),
        "gemma4_bf16_exact_vs_official_gemma4": _pair_5suites(gemma4_bf16, off_12b),
        "gemma4_7d_4bit_vs_official_gemma4": _pair_5suites(gemma4_7d, off_12b),
        "gemma4_bf16_exact_vs_gemma4_7d_4bit": _pair_5suites(gemma4_bf16, gemma4_7d),
        "gemma4_bf16_exact_vs_self_iq4nl": _pair_5suites(gemma4_bf16, self_12b),
        "gemma4_7d_4bit_vs_self_iq4nl": _pair_5suites(gemma4_7d, self_12b),
        "qwen3_7d_4bit_vs_official_qwen3_1_7b": _pair_5suites(qwen3_7d, "qwen3:1.7b"),
        "v05_before_vs_after_by_model": v05_before_vs_after_mcnemar,
        "v06_before_vs_after_by_model": v06_before_vs_after_mcnemar,
    }

    v01_err_counts = df_v01["error_type"].value_counts().to_dict()
    v02_err_counts = df_v02["error_type"].value_counts().to_dict()
    v05_err_before = df_v05_bef["error_type"].value_counts().to_dict()
    v05_err_after = df_v05_aft["error_type"].value_counts().to_dict()
    v06_err_before = df_v06_bef["error_type"].value_counts().to_dict()
    v06_err_after = df_v06_aft["error_type"].value_counts().to_dict()
    v06_err_by_model_after = {
        m_name: {str(k): int(v) for k, v in g["error_type"].value_counts().items()}
        for m_name, g in df_v06_aft.groupby("model_name")
    }
    v08_err_counts = {str(k): int(v) for k, v in df_v08["error_type"].value_counts().items()}
    v08_err_by_model = {
        m_name: {str(k): int(v) for k, v in g["error_type"].value_counts().items()}
        for m_name, g in df_v08.groupby("model_name")
    }
    v09_err_counts = {str(k): int(v) for k, v in df_v09["error_type"].value_counts().items()}
    v09_err_by_model = {
        m_name: {str(k): int(v) for k, v in g["error_type"].value_counts().items()}
        for m_name, g in df_v09.groupby("model_name")
    }

    pair_names = [off_12b, self_12b]
    gemma_pair = {
        "v01": [r for r in v01_sum if r["model_name"] in pair_names],
        "v02": [r for r in v02_sum if r["model_name"] in pair_names],
        "v04": [r for r in v04_sum if r["model_name"] in pair_names],
        "v05_model_mode": [r for r in v05_mod if r["model_name"] in pair_names],
        "v05_comparison": [r for r in v05_comp if r["model_name"] in pair_names],
        "v06_comparison": [r for r in v06_comp if r["model_name"] in pair_names],
        "v08": [r for r in v08_sum if r["model_name"] in pair_names],
        "v09": [r for r in v09_sum if r["model_name"] in pair_names],
    }

    hash_targets = [
        REGISTRY_PATH,
        V05_REG_PATH,
        V05_REP_ENV,
        V05_EXT6_ENV,
        V05_LLMJP41_ENV,
        V05_SWALLOW_ENV,
        V05_ELYZA_ENV,
        V05_WAVE3_ENV,
        V05_WAVE4_ENV,
        PHASE2B_ENV_PATH,
        PHASE2B_REG_PATH,
        V01_TEST,
        V02_TEST,
        V03_SPEC,
        V05_TEST,
        V06_TEST,
        V06_CORP,
        V08_TEST,
        V09_TEST,
        V09_LAWS,
        RES_V01 / "eval_records.parquet",
        RES_V01 / "summary_by_model.csv",
        RES_V02 / "eval_records.parquet",
        RES_V02 / "summary_by_model.csv",
        RES_V03 / "fold_metrics.parquet",
        RES_V03 / "summary_by_scenario.csv",
        RES_V04 / "telemetry_records.parquet",
        RES_V04 / "summary_by_model.csv",
        RES_V05 / "eval_records.parquet",
        RES_V05 / "summary_by_model_mode.csv",
        RES_V05 / "before_after_comparison.csv",
        RES_V05 / "summary_by_category.csv",
        RES_V05_REP_REC,
        RES_V05_REP_SUM,
        RES_V05_REP_FLIPS,
        RES_V06 / "eval_records.parquet",
        RES_V06 / "summary_by_model_mode.csv",
        RES_V06 / "before_after_comparison.csv",
        RES_V06 / "category_breakdown.csv",
        RES_V06 / "trap_subtype_breakdown.csv",
        RES_V07_THINK_REC,
        RES_V07_THINK_SUM,
        RES_V07_IQ4_REC,
        RES_V07_IQ4_SUM,
        RES_V07_DIFF,
        RES_V08 / "eval_records.parquet",
        RES_V08 / "model_summary.csv",
        RES_V08 / "category_breakdown.csv",
        RES_V08 / "subtype_breakdown.csv",
        RES_V09 / "eval_records.parquet",
        RES_V09 / "model_summary.csv",
        RES_V09 / "length_degradation_matrix.csv",
        RES_V09 / "category_breakdown.csv",
    ]
    hashes = {
        str(p.relative_to(BENCH_DIR)).replace("\\", "/"): sha256_file(p)
        for p in hash_targets
        if p.exists()
    }

    overall_pass = all(c["pass"] for c in checks.values())

    summary_payload = {
        "schema_version": "4.4.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_name": "Japan Open Data Lab (detamachi) — AI Open Benchmarks Suite v4.4 (V01–V09: Static + Live MCP + Causal Ablation + Dual-MCP + Kami-Excel + e-Gov Law Long-Context / Full 30 Models incl. NII LLM-jp-4.1, Tokyo Tech Swallow, ELYZA-Thinking-1.0, CyberAgent CAT-8B, Sarashina 2.2-3B & Wave 4 Local Self-Quantized Apache-2.0 Models)",
        "independent_disclaimer": (
            "Japan Open Data Lab（デタマチ）は独立したオープンデータ研究プロジェクトであり、"
            "日本政府・各府省庁・地方自治体の公式サービスではありません。"
        ),
        "licenses": {
            "datasets_and_results": "CC BY 4.0 (Japan Open Data Lab); upstream Japanese public open data source terms take priority.",
            "code": "Apache License 2.0",
            "evaluated_llms_policy": "OSI-approved Apache-2.0 or MIT only; cloud LLMs and Gemma Terms of Use excluded.",
        },
        "primary_sources": [
            {
                "name": "総務省統計局・独立行政法人統計センター（NSTAC）「社会・人口統計体系（SSDSE-A）」",
                "survey_year": "2020年国勢調査等収録（SSDSE-A）",
                "used_in": ["V01", "V02", "V08"],
            },
            {
                "name": "総務省「市町村税課税状況等の調」",
                "survey_year": "2021年度・2022年度 / 令和6年度等",
                "used_in": ["V01", "V05"],
            },
            {
                "name": "デジタル庁「アドレス・ベース・レジストリ」",
                "survey_year": "町字マスター",
                "used_in": ["V02"],
            },
            {
                "name": "国税庁「法人番号公表サイト」・経済産業省「gBizINFO」（公開アクティブ224法人サンプル・個人情報除外）",
                "survey_year": "公開アクティブ法人マスター",
                "used_in": ["V02", "V06"],
            },
            {
                "name": "国土交通省 土地鑑定委員会「地価公示」",
                "survey_year": "令和8年（2026年1月1日時点）",
                "used_in": ["V03"],
            },
            {
                "name": "Japan Open Data Lab「自治体スクリーナー（screener-data.json v1.2 / municipality-screener-mcp）」原典統計群",
                "survey_year": "2026-12-11公開編集版（一次出典: 総務省「2025年国勢調査確定値」「住民基本台帳人口移動報告」「地方公共団体の主要財政指標一覧（令和6年度）」「ふるさと納税現況調査（2025年度）」「地方財政状況調査」、総務省統計局「統計でみる市区町村のすがた（SSDS）」、総務省・経済産業省「経済センサス‐活動調査（2021年）」、厚生労働省「人口動態調査」「医療施設調査」、文部科学省「学校基本調査」、国土交通省「不動産取引価格情報」「道の駅」、警察庁「交通事故統計（2023年）」、Project PLATEAU 建物属性ほか）",
                "used_in": ["V05", "V06", "V07"],
            },
            {
                "name": "総務省統計局「社会・人口統計体系（SSDSE-A）」「統計でみる市区町村のすがた」および官公庁公表統計表の表記規約（－・…・x・▲・和暦・結合見出し）",
                "survey_year": "公的統計表標準記号・令和/平成/昭和和暦規約",
                "used_in": ["V08"],
            },
            {
                "name": "デジタル庁「e-Gov 法令 API v2（https://laws.e-gov.go.jp/api/2/）」現行6法令本文（補助金適正化法・行政手続法・情報公開法・個人情報保護法・著作権法・地方自治法）",
                "survey_year": "2026年12月取得現行条文（著作権法第13条により権利の目的とならない著作物）",
                "used_in": ["V09"],
            },
        ],
        "audit": {
            "overall_status": "PASS" if overall_pass else "FAIL",
            "checks": checks,
        },
        "environment": {
            "hardware": registry["hardware"],
            "ollama_version": registry["ollama_version"],
            "v05_hardware": v05_reg.get("hardware") or v05_reg["hardware_environments"]["base_9_models"],
            "v05_hardware_environments": v05_reg.get("hardware_environments", {}),
            "v05_ollama_version": v05_reg["ollama_version"],
            "v05_llama_cpp_version": v05_reg.get("llama_cpp_version", ""),
            "v05_vllm_version": v05_reg.get("vllm_version", ""),
            "v05_mcp_server": v05_reg["mcp_server"],
            "v05_repeatability_env": v05_rep_env,
            "v05_ext6_env": v05_ext6_env,
            "v05_llmjp41_env": v05_llmjp41_env,
            "v05_swallow_env": v05_swallow_env,
            "v05_elyza_env": v05_elyza_env,
            "v05_wave3_env": v05_wave3_env,
            "v05_wave4_env": v05_wave4_env,
            "phase2b_env": phase2b_env,
            "phase2b_models": phase2b_models,
            "eligible_models": elig,
            "v05_eligible_models": v05_elig,
            "excluded_models": registry.get("excluded_models", []),
        },
        "statistical_tests": {
            "wilson_ci_95": wilson_stats,
            "mcnemar_exact": mcnemar_tests,
        },
        "results": {
            "v01_factuality": {
                "summary_by_model": v01_sum,
                "summary_by_category": v01_cat,
                "error_type_counts": v01_err_counts,
            },
            "v02_dirty_data_cleaning": {
                "summary_by_model": v02_sum,
                "summary_by_category": v02_cat,
                "error_type_counts": v02_err_counts,
            },
            "v03_data_quality_ml": {
                "spec": v03_spec,
                "summary_by_scenario": v03_sum,
                "regional_bias_summary": v03_reg,
            },
            "v04_local_gpu_limits": {
                "summary_by_model": v04_sum,
            },
            "v05_mcp_before_after": {
                "summary_by_model_mode": v05_mod,
                "before_after_comparison": v05_comp,
                "summary_by_category": v05_cat,
                "error_type_counts_before": v05_err_before,
                "error_type_counts_after": v05_err_after,
                "repeatability_3runs_summary": v05_rep_sum,
                "repeatability_3runs_flips_count": int(len(df_v05_flips)),
                "repeatability_3runs_breakdown": {
                    "correct_flipped_rows": int(df_v05_flips["correct_flipped"].sum()) if len(df_v05_flips) else 0,
                    "pred_flipped_rows": int(df_v05_flips["pred_flipped"].sum()) if len(df_v05_flips) else 0,
                    "r2_vs_r3_intra_node_pred_diffs": int((df_v05_flips["r2_pred"].fillna("") != df_v05_flips["r3_pred"].fillna("")).sum()) if len(df_v05_flips) else 0,
                },
            },
            "v06_multihop_corp_mcp": {
                "summary_by_model_mode": v06_mod,
                "before_after_comparison": v06_comp,
                "category_breakdown": v06_cat,
                "trap_subtype_breakdown": v06_trap,
                "error_type_counts_before": v06_err_before,
                "error_type_counts_after": v06_err_after,
                "error_type_by_model_after": v06_err_by_model_after,
                "deferred_models": phase2b_deferred,
            },
            "v07_causal_ablation": {
                "qwen3_think_summary": v07_think_sum,
                "iq4nl_template_summary": v07_iq4nl_sum,
                "modelfile_diff_summary": v07_modelfile_diff_summary,
                "qwen3_think_error_counts": {
                    arm: df_v07_think[df_v07_think["think_arm"] == arm]["error_type"].value_counts().to_dict()
                    for arm in ["think=false", "think=true"]
                },
                "iq4nl_error_counts": {
                    arm: df_v07_iq4nl[df_v07_iq4nl["ablation_arm"] == arm]["error_type"].value_counts().to_dict()
                    for arm in ["official_gemma4_12b", "self_iq4nl_hf_default", "self_iq4nl_official_modelfile"]
                },
            },
            "v08_kami_excel_structuring": {
                "model_summary": v08_sum,
                "category_breakdown": v08_cat,
                "subtype_breakdown": v08_sub,
                "error_type_counts": v08_err_counts,
                "error_type_by_model": v08_err_by_model,
                "deferred_models": phase2b_deferred,
            },
            "v09_egov_law_longctx": {
                "model_summary": v09_sum,
                "length_degradation_matrix": v09_ldm,
                "category_breakdown": v09_cat,
                "error_type_counts": v09_err_counts,
                "error_type_by_model": v09_err_by_model,
                "law_sources": v09_laws_manifest,
                "deferred_models": phase2b_deferred,
            },
            "gemma4_official_vs_self_iq4nl": gemma_pair,
        },
        "artifact_sha256": hashes,
    }

    out_path = PUB_DIR / "detamachi_summary_v1.json"
    out_path.write_text(json.dumps(summary_payload, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")

    print(f"[AUDIT] Status: {summary_payload['audit']['overall_status']} -> {out_path}")
    for k, v in checks.items():
        print(f"  - {k}: {'PASS' if v['pass'] else 'FAIL'} ({v})")

    if not overall_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
