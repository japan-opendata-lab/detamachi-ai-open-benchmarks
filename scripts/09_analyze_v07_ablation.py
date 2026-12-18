"""V07 因果解明アブレーション分析スクリプト。

V05で観察された2大現象の原因を切り分けるアブレーション実験結果を整形・統計検定する：
  - V07-A: Qwen3（8b / 14b / 32b）において、think=false で起きた「規模逆転・過剰棄権」が
           think=true（推論有効化・num_predict=2048）で解消するかを検証（600推論追加）。
  - V07-B: 自社量子化 gemma-4-12b-it-iq4_nl の MCP 敗北（72.0% vs 公式 95.0%）が、
           HF直pull時の Ollama Modelfile（RENDERER/PARSER/TEMPLATE欠落）によるものか、
           IQ4_NL モデル本体側の劣化によるものかを公式 Modelfile 移植版で検証（200推論追加）。
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from scipy.stats import binomtest

BENCH_DIR = Path(__file__).resolve().parents[1]
RES_V05 = BENCH_DIR / "results" / "v05_mcp_before_after"
RES_V07 = BENCH_DIR / "results" / "v07_causal_ablation"
ABLAT_GZ = BENCH_DIR / "results" / "_checkpoints" / "colab_v07_ablation.jsonl.gz"

GPU_G4 = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
GPU_A100 = "NVIDIA A100-SXM4-40GB"
QWEN3_MODELS = ["qwen3:8b", "qwen3:14b", "qwen3:32b"]
IQ4NL_ORIG = "hf.co/japan-opendata/gemma-4-12b-it-iq4_nl-gguf"
IQ4NL_TMPL = "detamachi-iq4nl-official-tmpl:latest"
GEMMA_OFF = "gemma4:12b"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson 95%信頼区間(%)を算出する。"""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)


def exact_mcnemar_paired(s_ref: pd.Series, s_tgt: pd.Series) -> tuple[int, int, float]:
    """対応のある2列の正誤系列に対し gain(偽->真), loss(真->偽), p値を返す。"""
    a = s_ref.astype(bool)
    b = s_tgt.astype(bool)
    assert (a.index == b.index).all()
    gain = int((~a & b).sum())
    loss = int((a & ~b).sum())
    n = gain + loss
    pval = 1.0 if n == 0 else round(float(binomtest(gain, n, 0.5, alternative="two-sided").pvalue), 6)
    return gain, loss, pval


def load_ablation_raw() -> pd.DataFrame:
    """V07チェックポイントを読み込む。"""
    rows: List[Dict[str, Any]] = []
    with gzip.open(ABLAT_GZ, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return pd.DataFrame(rows)


def normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Parquet書き出し前に文字列列の型を統一する。"""
    out = df.copy()
    for col in ("pred_value_str", "tools_used", "error_type", "expected_answer_str", "api_error", "trap_subtype", "raw_response_snippet", "think_param_mode"):
        if col in out.columns:
            out[col] = out[col].fillna("").astype(str)
    return out


def analyze_v07_a(df_v05: pd.DataFrame, df_ablat: pd.DataFrame) -> None:
    """V07-A: Qwen3 think=false vs think=true 因果アブレーションを集計する。"""
    df_false = df_v05[(df_v05["mode"] == "after") & (df_v05["model_name"].isin(QWEN3_MODELS))].copy()
    df_false["think_arm"] = "think=false"
    df_false["hardware_gpu_name"] = GPU_G4

    df_true = df_ablat[df_ablat["model_name"].isin(QWEN3_MODELS)].copy()
    df_true["think_arm"] = "think=true"
    df_true["hardware_gpu_name"] = GPU_A100
    assert len(df_false) == 600 and len(df_true) == 600

    cols = [c for c in df_false.columns if c in df_true.columns]
    df_rec = normalize_cols(pd.concat([df_false[cols], df_true[cols]], ignore_index=True))
    assert len(df_rec) == 1200
    df_rec.to_parquet(RES_V07 / "v07_qwen3_think_ablation_records.parquet", index=False)

    summary_rows: List[Dict[str, Any]] = []
    for m in QWEN3_MODELS:
        ref = df_false[df_false["model_name"] == m].set_index("task_id").sort_index()
        trt = df_true[df_true["model_name"] == m].set_index("task_id").sort_index()
        gain, loss, pval = exact_mcnemar_paired(ref["is_correct"], trt["is_correct"])
        ref_acc = round(float(ref["is_correct"].mean() * 100.0), 2)

        for arm_name, g, gpu in [("think=false", ref, GPU_G4), ("think=true", trt, GPU_A100)]:
            n = int(len(g))
            k = int(g["is_correct"].sum())
            lo, hi = wilson_ci(k, n)
            acc = round(k / n * 100.0, 2)
            cats = {
                cat: round(float(g[g["category"] == cat]["is_correct"].mean() * 100.0), 2)
                for cat in (
                    "t1_single_municipality_lookup",
                    "t2_multi_municipality_compare",
                    "t3_conditional_screening",
                    "t4_null_fake_and_scope_trap",
                )
            }
            summary_rows.append({
                "model_name": m,
                "think_arm": arm_name,
                "hardware_gpu_name": gpu,
                "n_tasks": n,
                "correct_count": k,
                "accuracy_pct": acc,
                "wilson_ci95_low": lo,
                "wilson_ci95_high": hi,
                "delta_vs_think_false_pp": 0.0 if arm_name == "think=false" else round(acc - ref_acc, 2),
                "mcnemar_gain_vs_false": 0 if arm_name == "think=false" else gain,
                "mcnemar_loss_vs_false": 0 if arm_name == "think=false" else loss,
                "mcnemar_p_vs_false": 1.0 if arm_name == "think=false" else pval,
                "t1_acc_pct": cats["t1_single_municipality_lookup"],
                "t2_acc_pct": cats["t2_multi_municipality_compare"],
                "t3_acc_pct": cats["t3_conditional_screening"],
                "t4_acc_pct": cats["t4_null_fake_and_scope_trap"],
                "abstained_count": int(g["abstained"].sum()),
                "abstain_rate_pct": round(float(g["abstained"].mean() * 100.0), 2),
                "tool_invoked_rate_pct": round(float((g["tool_calls_count"] > 0).mean() * 100.0), 2),
                "tool_schema_errors": int(g["tool_schema_errors"].sum()),
                "mean_wall_sec": round(float(g["wall_sec"].mean()), 3),
                "mean_eval_tokens": round(float(g["eval_tokens"].mean()), 1),
            })

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(RES_V07 / "v07_qwen3_think_ablation_summary.csv", index=False, encoding="utf-8-sig")


def analyze_v07_b(df_v05: pd.DataFrame, df_ablat: pd.DataFrame) -> None:
    """V07-B: 公式 vs 元IQ4_NL vs 公式Modelfile移植IQ4_NL の3アーム比較を集計する。"""
    df_off = df_v05[(df_v05["mode"] == "after") & (df_v05["model_name"] == GEMMA_OFF)].copy()
    df_off["ablation_arm"] = "official_gemma4_12b"
    df_off["hardware_gpu_name"] = GPU_G4

    df_iq4 = df_v05[(df_v05["mode"] == "after") & (df_v05["model_name"] == IQ4NL_ORIG)].copy()
    df_iq4["ablation_arm"] = "self_iq4nl_hf_default"
    df_iq4["hardware_gpu_name"] = GPU_G4

    df_tmpl = df_ablat[df_ablat["model_name"] == IQ4NL_TMPL].copy()
    df_tmpl["is_self_quantized"] = True
    df_tmpl["ablation_arm"] = "self_iq4nl_official_modelfile"
    df_tmpl["hardware_gpu_name"] = GPU_A100

    assert len(df_off) == 200 and len(df_iq4) == 200 and len(df_tmpl) == 200

    cols = [c for c in df_off.columns if c in df_tmpl.columns]
    df_rec = normalize_cols(pd.concat([df_off[cols], df_iq4[cols], df_tmpl[cols]], ignore_index=True))
    assert len(df_rec) == 600
    df_rec.to_parquet(RES_V07 / "v07_iq4nl_template_ablation_records.parquet", index=False)

    s_off = df_off.set_index("task_id").sort_index()
    s_iq4 = df_iq4.set_index("task_id").sort_index()
    s_tmpl = df_tmpl.set_index("task_id").sort_index()

    arms = [
        ("official_gemma4_12b", GEMMA_OFF, "Q4_K_M / Official RENDERER+PARSER gemma4", s_off, GPU_G4),
        ("self_iq4nl_hf_default", IQ4NL_ORIG, "IQ4_NL / HF raw GGUF (no RENDERER/PARSER)", s_iq4, GPU_G4),
        ("self_iq4nl_official_modelfile", IQ4NL_TMPL, "IQ4_NL + Official RENDERER+PARSER gemma4", s_tmpl, GPU_A100),
    ]

    summary_rows: List[Dict[str, Any]] = []
    iq4_acc = round(float(s_iq4["is_correct"].mean() * 100.0), 2)
    off_acc = round(float(s_off["is_correct"].mean() * 100.0), 2)
    for arm_id, mname, desc, g, gpu in arms:
        n = int(len(g))
        k = int(g["is_correct"].sum())
        lo, hi = wilson_ci(k, n)
        acc = round(k / n * 100.0, 2)
        g_iq4, l_iq4, p_iq4 = exact_mcnemar_paired(s_iq4["is_correct"], g["is_correct"])
        g_off, l_off, p_off = exact_mcnemar_paired(s_off["is_correct"], g["is_correct"])
        cats = {
            cat: round(float(g[g["category"] == cat]["is_correct"].mean() * 100.0), 2)
            for cat in (
                "t1_single_municipality_lookup",
                "t2_multi_municipality_compare",
                "t3_conditional_screening",
                "t4_null_fake_and_scope_trap",
            )
        }
        summary_rows.append({
            "ablation_arm": arm_id,
            "model_name": mname,
            "config_desc": desc,
            "hardware_gpu_name": gpu,
            "n_tasks": n,
            "correct_count": k,
            "accuracy_pct": acc,
            "wilson_ci95_low": lo,
            "wilson_ci95_high": hi,
            "delta_vs_self_iq4nl_pp": round(acc - iq4_acc, 2),
            "mcnemar_p_vs_self_iq4nl": p_iq4,
            "delta_vs_official_pp": round(acc - off_acc, 2),
            "mcnemar_p_vs_official": p_off,
            "mcnemar_gain_vs_iq4": g_iq4,
            "mcnemar_loss_vs_iq4": l_iq4,
            "t1_acc_pct": cats["t1_single_municipality_lookup"],
            "t2_acc_pct": cats["t2_multi_municipality_compare"],
            "t3_acc_pct": cats["t3_conditional_screening"],
            "t4_acc_pct": cats["t4_null_fake_and_scope_trap"],
            "abstained_count": int(g["abstained"].sum()),
            "abstain_rate_pct": round(float(g["abstained"].mean() * 100.0), 2),
            "tool_invoked_rate_pct": round(float((g["tool_calls_count"] > 0).mean() * 100.0), 2),
            "tool_schema_errors": int(g["tool_schema_errors"].sum()),
            "strict_raw_json_pct": round(float(g["strict_raw_json"].mean() * 100.0), 2),
            "json_valid_pct": round(float(g["json_valid"].mean() * 100.0), 2),
            "mean_wall_sec": round(float(g["wall_sec"].mean()), 3),
        })

    pd.DataFrame(summary_rows).to_csv(
        RES_V07 / "v07_iq4nl_template_ablation_summary.csv", index=False, encoding="utf-8-sig"
    )


def verify_modelfile_diff() -> None:
    """Modelfile / renderer / parser 差分JSONが存在し構文有効であることを確認する。"""
    diff_path = RES_V07 / "v07_modelfile_diff.json"
    assert diff_path.exists(), f"Missing {diff_path}"
    json.loads(diff_path.read_text(encoding="utf-8"))


def main() -> None:
    RES_V07.mkdir(parents=True, exist_ok=True)
    df_v05 = pd.read_parquet(RES_V05 / "eval_records.parquet")
    df_ablat = load_ablation_raw()

    analyze_v07_a(df_v05, df_ablat)
    analyze_v07_b(df_v05, df_ablat)
    verify_modelfile_diff()

    sa = pd.read_csv(RES_V07 / "v07_qwen3_think_ablation_summary.csv", encoding="utf-8-sig")
    sb = pd.read_csv(RES_V07 / "v07_iq4nl_template_ablation_summary.csv", encoding="utf-8-sig")
    print("=== V07-A: Qwen3 think=false vs think=true ===")
    print(sa[["model_name", "think_arm", "accuracy_pct", "delta_vs_think_false_pp", "mcnemar_p_vs_false", "t1_acc_pct", "t2_acc_pct", "t3_acc_pct", "t4_acc_pct", "abstained_count", "tool_schema_errors", "mean_wall_sec"]].to_string(index=False))
    print("\n=== V07-B: IQ4_NL Template/Renderer/Parser Ablation ===")
    print(sb[["ablation_arm", "accuracy_pct", "delta_vs_self_iq4nl_pp", "mcnemar_p_vs_self_iq4nl", "delta_vs_official_pp", "mcnemar_p_vs_official", "t1_acc_pct", "t2_acc_pct", "t3_acc_pct", "t4_acc_pct", "abstained_count", "tool_schema_errors", "strict_raw_json_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
