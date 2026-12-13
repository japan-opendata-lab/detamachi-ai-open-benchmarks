"""V05（自治体スクリーナー MCP After条件）3回同一条件反復テスト分析スクリプト。

Run 1（初回全9モデル検証時の After 条件）と Run 2・Run 3（同一条件 temp=0.0, seed=42,
think=false での再計測）を統合し、ツール対応7モデル×3ラン×200問＝計4,200評価について
スコア再現性・標本標準偏差(SD)・3/3完全一致率（正誤/出力値/ツール列）・多数決正答率・
全フリップ明細を算出・出力する。
"""

import gzip
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

BENCH_DIR = Path(__file__).resolve().parents[1]
RES_V05 = BENCH_DIR / "results" / "v05_mcp_before_after"
RUN1_PARQUET = RES_V05 / "eval_records.parquet"
REP_CKPT_GZ = BENCH_DIR / "results" / "_checkpoints" / "colab_v05_rep_run2_3.jsonl.gz"

TARGET_MODELS = [
    "gemma4:12b",
    "qwen3:8b",
    "hf.co/japan-opendata/gemma-4-12b-it-iq4_nl-gguf",
    "qwen3:14b",
    "qwen2.5:7b",
    "qwen3:32b",
    "qwen3:1.7b",
]
APPROVED_SPDX = {"Apache-2.0", "MIT"}


def load_run2_3() -> pd.DataFrame:
    """圧縮チェックポイントから Run 2・Run 3 レコードを読み込む。"""
    rows: List[Dict[str, Any]] = []
    with gzip.open(REP_CKPT_GZ, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["run_id", "model_name", "mode", "task_id"], keep="last").reset_index(drop=True)
    return df


def main() -> None:
    df_r1_all = pd.read_parquet(RUN1_PARQUET)
    df_r1 = df_r1_all[
        (df_r1_all["mode"] == "after") & (df_r1_all["model_name"].isin(TARGET_MODELS))
    ].copy()
    df_r1["run_id"] = 1

    df_r23 = load_run2_3()
    df_r23 = df_r23[(df_r23["mode"] == "after") & (df_r23["model_name"].isin(TARGET_MODELS))].copy()

    common_cols = [c for c in df_r1.columns if c in df_r23.columns]
    if "run_id" not in common_cols:
        common_cols = ["run_id"] + common_cols
    else:
        common_cols = ["run_id"] + [c for c in common_cols if c != "run_id"]

    df_all = pd.concat([df_r1[common_cols], df_r23[common_cols]], ignore_index=True)
    for col in ("pred_value_str", "tools_used", "error_type", "expected_answer_str"):
        if col in df_all.columns:
            df_all[col] = df_all[col].fillna("").astype(str)

    # 厳格整合性チェック
    assert len(df_all) == 4200, f"期待4,200行に対し {len(df_all)} 行でした"
    assert df_all["model_name"].nunique() == 7
    assert set(df_all["run_id"].astype(int)) == {1, 2, 3}
    assert df_all.duplicated(subset=["run_id", "model_name", "task_id"]).sum() == 0
    assert set(df_all["license_spdx"]).issubset(APPROVED_SPDX)

    RES_V05.mkdir(parents=True, exist_ok=True)
    out_parquet = RES_V05 / "repeatability_3runs_records.parquet"
    df_all.to_parquet(out_parquet, index=False)

    summary_rows: List[Dict[str, Any]] = []
    flip_rows: List[Dict[str, Any]] = []

    for model_name in TARGET_MODELS:
        sub = df_all[df_all["model_name"] == model_name]
        r1 = sub[sub["run_id"] == 1].set_index("task_id").sort_index()
        r2 = sub[sub["run_id"] == 2].set_index("task_id").sort_index()
        r3 = sub[sub["run_id"] == 3].set_index("task_id").sort_index()
        assert len(r1) == 200 and len(r2) == 200 and len(r3) == 200
        assert (r1.index == r2.index).all() and (r1.index == r3.index).all()

        acc1 = round(float(r1["is_correct"].astype(bool).mean() * 100.0), 2)
        acc2 = round(float(r2["is_correct"].astype(bool).mean() * 100.0), 2)
        acc3 = round(float(r3["is_correct"].astype(bool).mean() * 100.0), 2)
        accs = [acc1, acc2, acc3]

        c1 = r1["is_correct"].astype(bool)
        c2 = r2["is_correct"].astype(bool)
        c3 = r3["is_correct"].astype(bool)
        p1, p2, p3 = r1["pred_value_str"], r2["pred_value_str"], r3["pred_value_str"]
        t1, t2, t3 = r1["tools_used"], r2["tools_used"], r3["tools_used"]

        same_correct = (c1 == c2) & (c2 == c3)
        same_pred = (p1 == p2) & (p2 == p3)
        same_tools = (t1 == t2) & (t2 == t3)
        majority_ok = (c1.astype(int) + c2.astype(int) + c3.astype(int)) >= 2

        flip_tasks = int((~same_correct).sum())
        summary_rows.append({
            "model_name": model_name,
            "license_spdx": str(r1["license_spdx"].iloc[0]),
            "is_self_quantized": bool(r1["is_self_quantized"].iloc[0]),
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
            "flip_tasks_count": flip_tasks,
            "majority_vote_acc_pct": round(float(majority_ok.mean() * 100.0), 2),
        })

        for tid in r1.index:
            diff_correct = not bool(same_correct.loc[tid])
            diff_pred = not bool(same_pred.loc[tid])
            if diff_correct or diff_pred:
                flip_rows.append({
                    "model_name": model_name,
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

    df_sum = pd.DataFrame(summary_rows).sort_values("mean_acc_pct", ascending=False).reset_index(drop=True)
    out_sum = RES_V05 / "repeatability_3runs_summary.csv"
    df_sum.to_csv(out_sum, index=False, encoding="utf-8-sig")

    flip_cols = [
        "model_name", "task_id", "category", "sub_type", "expected_answer_str",
        "correct_flipped", "pred_flipped",
        "r1_correct", "r2_correct", "r3_correct",
        "r1_pred", "r2_pred", "r3_pred",
        "r1_err", "r2_err", "r3_err",
        "r1_tools", "r2_tools", "r3_tools",
    ]
    df_flips = pd.DataFrame(flip_rows, columns=flip_cols)
    out_flips = RES_V05 / "repeatability_3runs_flips.csv"
    df_flips.to_csv(out_flips, index=False, encoding="utf-8-sig")

    print(f"[OK] Saved {out_parquet} ({len(df_all)} rows)")
    print(f"[OK] Saved {out_sum} ({len(df_sum)} models)")
    print(f"[OK] Saved {out_flips} ({len(df_flips)} flip tasks)")
    print("\n=== repeatability_3runs_summary.csv ===")
    print(df_sum.to_string(index=False))
    if len(df_flips):
        print(f"\n=== Top flip rows (showing up to 30 of {len(df_flips)}) ===")
        print(df_flips.head(30).to_string(index=False))
    else:
        print("\n=== ZERO FLIPS across all 1,400 model-task triples! ===")


if __name__ == "__main__":
    main()
