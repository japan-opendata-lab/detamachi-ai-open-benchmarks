"""
V01〜V05 統合監査・統計検定（Wilson 95%CI / McNemar検定）・SHA256算出・デタマチ公開用統合JSON生成スクリプト
(V01 900件 + V02 900件 + V03 45行 + V04 1,800推論 + V05 MCP Before/After 18テスト3,600件 = 計7,245レコード)

監査項目:
  1. 採択モデルが厳密に9件かつ Apache-2.0 / MIT のみであること
  2. V01 (900件), V02 (900件), V03 (45行), V04 (1,800件), V05 (3,600件 / 18ラン) の完全件数一致
  3. タイムアウト・JSON破綻・ツール非対応を隠蔽・補完せず実測率を算出していること
  4. 有料マスター本体・個人情報・非公開リポジトリURLが混入していないこと
  5. Wilson 95%信頼区間および McNemar 精密検定 p値の算出と publish/detamachi_summary_v1.json 出力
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
V01_TEST = BENCH_DIR / "datasets" / "v01_jp_public_factuality" / "test_questions.jsonl"
V02_TEST = BENCH_DIR / "datasets" / "v02_jp_dirty_data_cleaning" / "test_tasks.jsonl"
V03_SPEC = BENCH_DIR / "datasets" / "v03_data_quality_ml_impact" / "experiment_spec.json"
V05_TEST = BENCH_DIR / "datasets" / "v05_mcp_municipality_screener" / "test_tasks.jsonl"

RES_V01 = BENCH_DIR / "results" / "v01_factuality"
RES_V02 = BENCH_DIR / "results" / "v02_dirty_data_cleaning"
RES_V03 = BENCH_DIR / "results" / "v03_data_quality_ml"
RES_V04 = BENCH_DIR / "results" / "v04_local_gpu_limits"
RES_V05 = BENCH_DIR / "results" / "v05_mcp_before_after"
RES_V05_REP_REC = RES_V05 / "repeatability_3runs_records.parquet"
RES_V05_REP_SUM = RES_V05 / "repeatability_3runs_summary.csv"
RES_V05_REP_FLIPS = RES_V05 / "repeatability_3runs_flips.csv"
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
V05_EXPECTED_RUNS = 18
V05_EXPECTED_ROWS = 3600
V05_REP_EXPECTED_MODELS = 7
V05_REP_EXPECTED_RUNS = 21
V05_REP_EXPECTED_ROWS = 4200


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
    all_osi = (
        all(m["license_spdx"] in APPROVED_SPDX for m in elig)
        and all(m["license_spdx"] in APPROVED_SPDX for m in v05_elig)
    )
    checks["oss_license_purity"] = {
        "pass": len(elig) == EXPECTED_MODELS and len(v05_elig) == EXPECTED_MODELS and all_osi,
        "eligible_count": len(elig),
        "v05_eligible_count": len(v05_elig),
        "excluded_count": registry["excluded_count"],
        "spdx_set": sorted({m["license_spdx"] for m in elig}),
    }

    df_v01 = pd.read_parquet(RES_V01 / "eval_records.parquet")
    df_v02 = pd.read_parquet(RES_V02 / "eval_records.parquet")
    df_v03 = pd.read_parquet(RES_V03 / "fold_metrics.parquet")
    df_v04 = pd.read_parquet(RES_V04 / "telemetry_records.parquet")
    df_v05 = pd.read_parquet(RES_V05 / "eval_records.parquet")
    df_v05_rep = pd.read_parquet(RES_V05_REP_REC)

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
        and df_v05["model_name"].nunique() == EXPECTED_MODELS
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

    checks["record_completeness"] = {
        "pass": bool(v01_ok and v02_ok and v03_ok and v04_ok and v05_ok and v05_rep_ok),
        "v01_rows": int(len(df_v01)),
        "v02_rows": int(len(df_v02)),
        "v03_rows": int(len(df_v03)),
        "v04_rows": int(len(df_v04)),
        "v05_rows": int(len(df_v05)),
        "v05_runs": int(len(v05_run_sizes)),
        "v05_rep_rows": int(len(df_v05_rep)),
        "v05_rep_runs": int(len(v05_rep_run_sizes)),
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
    v03_spec = json.loads(V03_SPEC.read_text(encoding="utf-8"))

    # Wilson 95%CI を V01 / V02 / 合算200問 / V05 Before & After に対して算出
    wilson_stats: Dict[str, Any] = {"v01": {}, "v02": {}, "combined_200": {}, "v05_before": {}, "v05_after": {}}
    for m_name in sorted(df_v01["model_name"].unique()):
        s1 = df_v01[df_v01["model_name"] == m_name].set_index("item_id")["is_correct"]
        s2 = df_v02[df_v02["model_name"] == m_name].set_index("item_id")["exact_match"]
        s5b = df_v05[(df_v05["model_name"] == m_name) & (df_v05["mode"] == "before")].set_index("task_id")["is_correct"]
        s5a = df_v05[(df_v05["model_name"] == m_name) & (df_v05["mode"] == "after")].set_index("task_id")["is_correct"]
        wilson_stats["v01"][m_name] = wilson_ci_95(int(s1.sum()), len(s1))
        wilson_stats["v02"][m_name] = wilson_ci_95(int(s2.sum()), len(s2))
        wilson_stats["combined_200"][m_name] = wilson_ci_95(int(s1.sum() + s2.sum()), len(s1) + len(s2))
        wilson_stats["v05_before"][m_name] = wilson_ci_95(int(s5b.sum()), len(s5b))
        wilson_stats["v05_after"][m_name] = wilson_ci_95(int(s5a.sum()), len(s5a))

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

    mcnemar_tests = {
        "gemma4_official_vs_self_iq4nl": {
            "model_a": off_12b,
            "model_b": self_12b,
            "v01": mcnemar_exact(sa1, sb1),
            "v02": mcnemar_exact(sa2, sb2),
            "combined_200": mcnemar_exact(pd.concat([sa1, sa2]), pd.concat([sb1, sb2])),
            "v05_before": mcnemar_exact(sa5_b, sb5_b),
            "v05_after": mcnemar_exact(sa5_a, sb5_a),
        },
        "gemma4_official_vs_qwen3_14b": {
            "model_a": off_12b,
            "model_b": "qwen3:14b",
            "v01": mcnemar_exact(*pair_series(df_v01, "is_correct", off_12b, "qwen3:14b")),
            "v02": mcnemar_exact(*pair_series(df_v02, "exact_match", off_12b, "qwen3:14b")),
            "v05_after": mcnemar_exact(*pair_series(df_v05_aft, "is_correct", off_12b, "qwen3:14b", id_col="task_id")),
        },
        "gemma4_official_vs_qwen3_32b": {
            "model_a": off_12b,
            "model_b": "qwen3:32b",
            "v01": mcnemar_exact(*pair_series(df_v01, "is_correct", off_12b, "qwen3:32b")),
            "v02": mcnemar_exact(*pair_series(df_v02, "exact_match", off_12b, "qwen3:32b")),
            "v05_after": mcnemar_exact(*pair_series(df_v05_aft, "is_correct", off_12b, "qwen3:32b", id_col="task_id")),
        },
        "v05_before_vs_after_by_model": v05_before_vs_after_mcnemar,
    }

    v01_err_counts = df_v01["error_type"].value_counts().to_dict()
    v02_err_counts = df_v02["error_type"].value_counts().to_dict()
    v05_err_before = df_v05_bef["error_type"].value_counts().to_dict()
    v05_err_after = df_v05_aft["error_type"].value_counts().to_dict()

    pair_names = [off_12b, self_12b]
    gemma_pair = {
        "v01": [r for r in v01_sum if r["model_name"] in pair_names],
        "v02": [r for r in v02_sum if r["model_name"] in pair_names],
        "v04": [r for r in v04_sum if r["model_name"] in pair_names],
        "v05_model_mode": [r for r in v05_mod if r["model_name"] in pair_names],
        "v05_comparison": [r for r in v05_comp if r["model_name"] in pair_names],
    }

    hash_targets = [
        REGISTRY_PATH,
        V05_REG_PATH,
        V05_REP_ENV,
        V01_TEST,
        V02_TEST,
        V03_SPEC,
        V05_TEST,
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
    ]
    hashes = {
        str(p.relative_to(BENCH_DIR)).replace("\\", "/"): sha256_file(p)
        for p in hash_targets
        if p.exists()
    }

    overall_pass = all(c["pass"] for c in checks.values())

    summary_payload = {
        "schema_version": "1.4.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_name": "Japan Open Data Lab (detamachi) — AI Open Benchmarks Suite v1.3 (V01–V05 + 3-Run MCP Repeatability)",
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
                "used_in": ["V01", "V02"],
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
                "name": "国税庁「法人番号公表サイト」・経済産業省「gBizINFO」",
                "survey_year": "公開アクティブ法人マスター",
                "used_in": ["V02"],
            },
            {
                "name": "国土交通省 土地鑑定委員会「地価公示」",
                "survey_year": "令和8年（2026年1月1日時点）",
                "used_in": ["V03"],
            },
            {
                "name": "Japan Open Data Lab「自治体スクリーナー（screener-data.json v1.2 / municipality-screener-mcp）」原典統計群",
                "survey_year": "2026-12-11公開編集版（一次出典: 総務省「2025年国勢調査確定値」「住民基本台帳人口移動報告」「地方公共団体の主要財政指標一覧（令和6年度）」「ふるさと納税現況調査（2025年度）」「地方財政状況調査」、総務省統計局「統計でみる市区町村のすがた（SSDS）」、総務省・経済産業省「経済センサス‐活動調査（2021年）」、厚生労働省「人口動態調査」「医療施設調査」、文部科学省「学校基本調査」、国土交通省「不動産取引価格情報」「道の駅」、警察庁「交通事故統計（2023年）」、Project PLATEAU 建物属性ほか）",
                "used_in": ["V05"],
            },
        ],
        "audit": {
            "overall_status": "PASS" if overall_pass else "FAIL",
            "checks": checks,
        },
        "environment": {
            "hardware": registry["hardware"],
            "ollama_version": registry["ollama_version"],
            "v05_hardware": v05_reg["hardware"],
            "v05_ollama_version": v05_reg["ollama_version"],
            "v05_mcp_server": v05_reg["mcp_server"],
            "v05_repeatability_env": v05_rep_env,
            "eligible_models": elig,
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
            "gemma4_official_vs_self_iq4nl": gemma_pair,
        },
        "artifact_sha256": hashes,
    }

    out_path = PUB_DIR / "detamachi_summary_v1.json"
    out_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[AUDIT] Status: {summary_payload['audit']['overall_status']} -> {out_path}")
    for k, v in checks.items():
        print(f"  - {k}: {'PASS' if v['pass'] else 'FAIL'} ({v})")

    if not overall_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
