"""
V03: データ品質（欠損0埋め・単位混在・重複リーク・空間分割リーク・文字列揺らぎ vs 検品済み）
     × LightGBM 予測精度・地域バイアス定量検証スクリプト

一次出典:
  国土交通省 土地鑑定委員会「地価公示（令和8年／2026年1月1日時点）」25,565地点・47都道府県

出力:
  - ai_open_benchmarks/datasets/v03_data_quality_ml_impact/experiment_spec.json
  - ai_open_benchmarks/results/v03_data_quality_ml/fold_metrics.parquet (45行: 9シナリオ × 5 fold)
  - ai_open_benchmarks/results/v03_data_quality_ml/summary_by_scenario.csv (utf-8-sig)
  - ai_open_benchmarks/results/v03_data_quality_ml/regional_bias_summary.csv (utf-8-sig)
"""

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parents[1]
SPEC_OUT = BENCH_DIR / "datasets" / "v03_data_quality_ml_impact" / "experiment_spec.json"
RES_DIR = BENCH_DIR / "results" / "v03_data_quality_ml"

LAND_PATH = ROOT / "data" / "dist" / "japan_land_price_official_master" / "japan_land_price_official_master.parquet"
PRIMARY_SOURCE = "国土交通省 土地鑑定委員会「地価公示（令和8年／2026年1月1日時点）」"
SEED = 42

NUM_COLS = [
    "latitude",
    "longitude",
    "land_area_sqm",
    "distance_to_station_m",
    "front_road_width_m",
    "building_coverage_ratio_pct",
    "floor_area_ratio_pct",
    "above_ground_floors",
    "basement_floors",
    "frontage_ratio",
    "depth_ratio",
]
BOOL_COLS = ["has_water_supply", "has_gas_supply", "has_sewerage"]
CAT_COLS = [
    "land_use_category_ja",
    "zoning_district_ja",
    "building_structure",
    "front_road_type",
    "prefecture",
]
ALL_FEATURES = NUM_COLS + BOOL_COLS + CAT_COLS

MISSING_INJECT_COLS = [
    "distance_to_station_m",
    "front_road_width_m",
    "floor_area_ratio_pct",
    "building_coverage_ratio_pct",
    "land_area_sqm",
]

METRO_PREFS = {"東京都", "神奈川県", "埼玉県", "千葉県", "大阪府", "愛知県"}

LGBM_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "random_state": SEED,
    "n_jobs": -1,
    "verbose": -1,
}


def load_clean_land_data() -> pd.DataFrame:
    """地価公示マスターから実験対象列を読み込む。"""
    cols = (
        ["entity_id", "municipality_code", "price_per_sqm_jpy", "price_2025_jpy"]
        + ALL_FEATURES
    )
    col_sql = ", ".join(cols)
    con = duckdb.connect()
    df = con.execute(
        f"SELECT {col_sql} FROM read_parquet('{LAND_PATH.as_posix()}') ORDER BY entity_id"
    ).df()
    for c in NUM_COLS:
        df[c] = df[c].astype("float64")
    for c in BOOL_COLS:
        df[c] = df[c].astype("float64")
    for c in CAT_COLS:
        df[c] = df[c].fillna("__MISSING__").astype(str)
    df["y_log"] = np.log1p(df["price_per_sqm_jpy"].astype("float64"))
    df["prior_year_log_price"] = np.where(
        df["price_2025_jpy"].notna(),
        np.log1p(df["price_2025_jpy"].fillna(0.0).astype("float64")),
        np.nan,
    )
    df["region_tier"] = np.where(df["prefecture"].isin(METRO_PREFS), "三大都市圏6都府県", "その他41道府県")
    return df


def prepare_categoricals(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    cat_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """学習折のカテゴリ辞書を基準に pandas category 型へ変換する。"""
    X_tr = X_train.copy()
    X_te = X_test.copy()
    for c in cat_cols:
        cats = pd.Index(sorted(X_tr[c].astype(str).unique()))
        X_tr[c] = pd.Categorical(X_tr[c].astype(str), categories=cats)
        X_te[c] = pd.Categorical(X_te[c].astype(str), categories=cats)
    return X_tr, X_te


def compute_metrics(y_true_jpy: np.ndarray, y_pred_log: np.ndarray, y_true_log: np.ndarray) -> Dict[str, float]:
    """対数指標および実価格（円/m2）指標を一貫して算出する。"""
    pred_jpy = np.expm1(np.clip(y_pred_log, 0.0, 22.0))
    abs_pct = np.abs(pred_jpy - y_true_jpy) / y_true_jpy * 100.0
    signed_pct = (pred_jpy - y_true_jpy) / y_true_jpy * 100.0
    return {
        "log_rmse": float(math.sqrt(mean_squared_error(y_true_log, y_pred_log))),
        "log_mae": float(mean_absolute_error(y_true_log, y_pred_log)),
        "r2_log": float(r2_score(y_true_log, y_pred_log)),
        "rmse_jpy": float(math.sqrt(mean_squared_error(y_true_jpy, pred_jpy))),
        "mae_jpy": float(mean_absolute_error(y_true_jpy, pred_jpy)),
        "medape_pct": float(np.median(abs_pct)),
        "mean_signed_pct_err": float(np.mean(signed_pct)),
    }


def inject_dirty_categories(df_in: pd.DataFrame, rng: np.random.Generator, rate: float = 0.30) -> pd.DataFrame:
    """実務データで典型的な文字列表記揺らぎ（全角・末尾空白・大文字小文字・略称混在）を注入する。"""
    out = df_in.copy()
    n = len(out)
    mask_pref = rng.random(n) < rate
    out.loc[mask_pref, "prefecture"] = out.loc[mask_pref, "prefecture"].map(lambda s: f"　{s} ")

    mask_use = rng.random(n) < rate
    out.loc[mask_use, "land_use_category_ja"] = out.loc[mask_use, "land_use_category_ja"].map(
        lambda s: f"{s}地" if s in {"住宅", "商業", "工業"} else f"{s} "
    )

    mask_zone = rng.random(n) < rate
    fw_digits = str.maketrans("12", "１２")
    out.loc[mask_zone, "zoning_district_ja"] = out.loc[mask_zone, "zoning_district_ja"].map(
        lambda s: s.translate(fw_digits) + "　"
    )

    mask_bld = rng.random(n) < rate
    out.loc[mask_bld, "building_structure"] = out.loc[mask_bld, "building_structure"].str.lower()
    return out


def inject_missing_mask(df_in: pd.DataFrame, rng: np.random.Generator, rate: float = 0.15) -> pd.DataFrame:
    """主要5数値列へ15% MCAR欠損（NaN）を注入する。"""
    out = df_in.copy()
    for col in MISSING_INJECT_COLS:
        m = rng.random(len(out)) < rate
        out.loc[m, col] = np.nan
    return out


def run_scenario(
    scenario_id: str,
    label_ja: str,
    eval_type: str,
    df: pd.DataFrame,
    splits: List[Tuple[np.ndarray, np.ndarray]],
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """指定シナリオの5-fold CVを実行し、fold別指標と全地点予測フレームを返す。"""
    fold_rows: List[Dict[str, Any]] = []
    oof_records: List[pd.DataFrame] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(splits, start=1):
        rng = np.random.default_rng(SEED * 100 + fold_idx)
        tr_df = df.iloc[tr_idx].copy()
        te_df = df.iloc[te_idx].copy()

        feature_cols = list(ALL_FEATURES)
        y_tr = tr_df["y_log"].to_numpy()
        y_te_log = te_df["y_log"].to_numpy()
        y_te_jpy = te_df["price_per_sqm_jpy"].to_numpy()

        # シナリオ別データ操作
        if scenario_id == "S1a_missing_15pct_native_nan":
            tr_df = inject_missing_mask(tr_df, rng, rate=0.15)
            # 推論時も同様の15%欠損条件下における LightGBM NaNネイティブ分岐耐性を検証
            te_eval_df = inject_missing_mask(te_df, np.random.default_rng(SEED * 200 + fold_idx), rate=0.15)
        elif scenario_id == "S1b_missing_15pct_zero_fill":
            tr_df = inject_missing_mask(tr_df, rng, rate=0.15)
            for c in MISSING_INJECT_COLS:
                tr_df[c] = tr_df[c].fillna(0.0)
            # 実務上「学習も推論も欠損を0埋めする」同一条件下の比較を主要評価としつつ、Clean test比較も記録
            te_eval_df = inject_missing_mask(te_df, np.random.default_rng(SEED * 200 + fold_idx), rate=0.15)
            for c in MISSING_INJECT_COLS:
                te_eval_df[c] = te_eval_df[c].fillna(0.0)
        elif scenario_id == "S2_unit_mix_tsubo_5pct":
            mask_tsubo = rng.random(len(tr_df)) < 0.05
            tr_price = tr_df["price_per_sqm_jpy"].to_numpy(dtype="float64").copy()
            tr_price[mask_tsubo] = tr_price[mask_tsubo] * 3.305785
            y_tr = np.log1p(tr_price)
            te_eval_df = te_df
        elif scenario_id in ("S3_duplicate_rows_20pct_group",):
            n_dup = int(len(tr_df) * 0.20)
            dup_rows = tr_df.sample(n=n_dup, replace=True, random_state=SEED + fold_idx)
            tr_df = pd.concat([tr_df, dup_rows], ignore_index=True)
            y_tr = tr_df["y_log"].to_numpy()
            te_eval_df = te_df
        elif scenario_id == "S5_target_leak_prior_year":
            feature_cols = feature_cols + ["prior_year_log_price"]
            te_eval_df = te_df
        elif scenario_id == "S6_dirty_category_strings_30pct":
            tr_df = inject_dirty_categories(tr_df, rng, rate=0.30)
            te_eval_df = inject_dirty_categories(te_df, np.random.default_rng(SEED * 300 + fold_idx), rate=0.30)
        else:
            te_eval_df = te_df

        X_tr, X_te = prepare_categoricals(tr_df[feature_cols], te_eval_df[feature_cols], CAT_COLS)
        model = lgb.LGBMRegressor(**LGBM_PARAMS)
        model.fit(X_tr, y_tr)
        y_pred_log = model.predict(X_te)

        m = compute_metrics(y_te_jpy, y_pred_log, y_te_log)

        # S1a/S1b については、評価側が完全Cleanだった場合の参考指標も追加記録
        clean_ref_medape = m["medape_pct"]
        if scenario_id in ("S1a_missing_15pct_native_nan", "S1b_missing_15pct_zero_fill"):
            _, X_te_clean = prepare_categoricals(tr_df[feature_cols], te_df[feature_cols], CAT_COLS)
            pred_clean_log = model.predict(X_te_clean)
            clean_ref_medape = compute_metrics(y_te_jpy, pred_clean_log, y_te_log)["medape_pct"]

        fold_rows.append(
            {
                "scenario_id": scenario_id,
                "label_ja": label_ja,
                "eval_type": eval_type,
                "fold": fold_idx,
                "n_train": len(tr_df),
                "n_test": len(te_eval_df),
                "clean_test_ref_medape_pct": clean_ref_medape,
                **m,
            }
        )

        pred_jpy = np.expm1(np.clip(y_pred_log, 0.0, 22.0))
        oof_df = te_df[["entity_id", "municipality_code", "prefecture", "region_tier", "price_per_sqm_jpy"]].copy()
        oof_df["scenario_id"] = scenario_id
        oof_df["pred_jpy"] = pred_jpy
        oof_df["abs_pct_err"] = np.abs(pred_jpy - oof_df["price_per_sqm_jpy"]) / oof_df["price_per_sqm_jpy"] * 100.0
        oof_df["signed_pct_err"] = (pred_jpy - oof_df["price_per_sqm_jpy"]) / oof_df["price_per_sqm_jpy"] * 100.0
        oof_records.append(oof_df)

    return fold_rows, pd.concat(oof_records, ignore_index=True)


def run_s3b_duplicate_leak(df: pd.DataFrame) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """S3b: 重複行を20%混ぜてからランダムKFold分割してしまう典型的なリーク事故を再現。"""
    n_dup = int(len(df) * 0.20)
    dup_df = df.sample(n=n_dup, replace=False, random_state=SEED)
    aug_df = pd.concat([df, dup_df], ignore_index=True)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(kf.split(aug_df))
    return run_scenario(
        "S3b_duplicate_rows_20pct_random",
        "重複20%混入後のランダムKFold（リーク過大評価）",
        "leak_antipattern",
        aug_df,
        splits,
    )


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    SPEC_OUT.parent.mkdir(parents=True, exist_ok=True)

    df = load_clean_land_data()
    gkf = GroupKFold(n_splits=5)
    group_splits = list(gkf.split(df, df["y_log"], groups=df["municipality_code"]))
    rkf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    random_splits = list(rkf.split(df))

    scenarios = [
        ("S0_clean_baseline", "検品済みClean基準（GroupKFold）", "clean_baseline", group_splits),
        ("S1a_missing_15pct_native_nan", "15%欠損をNaNのまま学習・推論", "quality_degradation", group_splits),
        ("S1b_missing_15pct_zero_fill", "15%欠損を0埋めして学習・推論（誤処理）", "quality_degradation", group_splits),
        ("S2_unit_mix_tsubo_5pct", "m2単価と坪単価の5%混在（単位事故）", "quality_degradation", group_splits),
        ("S3_duplicate_rows_20pct_group", "学習側20%重複混入（GroupKFold下）", "quality_degradation", group_splits),
        ("S4_random_kfold_spatial_leak", "自治体グループ無視のランダムKFold（空間リーク）", "leak_antipattern", random_splits),
        ("S5_target_leak_prior_year", "前年価格(price_2025_jpy)残存（ターゲットリーク）", "leak_antipattern", group_splits),
        ("S6_dirty_category_strings_30pct", "カテゴリ文字列30%表記揺らぎ未整備", "quality_degradation", group_splits),
    ]

    all_folds: List[Dict[str, Any]] = []
    all_oof: List[pd.DataFrame] = []

    for sid, label_ja, eval_type, sp in scenarios:
        f_rows, oof_df = run_scenario(sid, label_ja, eval_type, df, sp)
        all_folds.extend(f_rows)
        all_oof.append(oof_df)

    s3b_folds, s3b_oof = run_s3b_duplicate_leak(df)
    all_folds.extend(s3b_folds)
    all_oof.append(s3b_oof)

    fold_df = pd.DataFrame(all_folds)
    assert len(fold_df) == 45, f"Expected 45 fold rows (9 scenarios * 5 folds), got {len(fold_df)}"
    fold_df.to_parquet(RES_DIR / "fold_metrics.parquet", index=False, compression="zstd")

    summary_df = (
        fold_df.groupby(["scenario_id", "label_ja", "eval_type"], as_index=False)
        .agg(
            folds=("fold", "count"),
            log_rmse_mean=("log_rmse", "mean"),
            log_rmse_std=("log_rmse", "std"),
            log_mae_mean=("log_mae", "mean"),
            r2_log_mean=("r2_log", "mean"),
            rmse_jpy_mean=("rmse_jpy", "mean"),
            mae_jpy_mean=("mae_jpy", "mean"),
            medape_pct_mean=("medape_pct", "mean"),
            mean_signed_pct_err_mean=("mean_signed_pct_err", "mean"),
            clean_test_ref_medape_pct=("clean_test_ref_medape_pct", "mean"),
        )
    )
    baseline_medape = float(
        summary_df.loc[summary_df["scenario_id"] == "S0_clean_baseline", "medape_pct_mean"].iloc[0]
    )
    baseline_log_rmse = float(
        summary_df.loc[summary_df["scenario_id"] == "S0_clean_baseline", "log_rmse_mean"].iloc[0]
    )
    summary_df["delta_medape_pct_vs_s0"] = summary_df["medape_pct_mean"] - baseline_medape
    summary_df["delta_log_rmse_vs_s0"] = summary_df["log_rmse_mean"] - baseline_log_rmse
    summary_df.to_csv(RES_DIR / "summary_by_scenario.csv", index=False, encoding="utf-8-sig")

    oof_all = pd.concat(all_oof, ignore_index=True)
    reg_df = (
        oof_all.groupby(["scenario_id", "region_tier"], as_index=False)
        .agg(
            n_points=("entity_id", "count"),
            medape_pct=("abs_pct_err", "median"),
            mean_abs_pct_err=("abs_pct_err", "mean"),
            mean_signed_pct_err=("signed_pct_err", "mean"),
            median_signed_pct_err=("signed_pct_err", "median"),
        )
    )
    reg_df.to_csv(RES_DIR / "regional_bias_summary.csv", index=False, encoding="utf-8-sig")

    spec = {
        "experiment_id": "V03_data_quality_ml_impact",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "primary_source": PRIMARY_SOURCE,
        "survey_year": "2026年1月1日時点（令和8年地価公示）",
        "total_points": int(len(df)),
        "total_municipalities": int(df["municipality_code"].nunique()),
        "total_prefectures": int(df["prefecture"].nunique()),
        "target_variable": "log1p(price_per_sqm_jpy)",
        "features": ALL_FEATURES,
        "model": "lightgbm.LGBMRegressor",
        "model_params": LGBM_PARAMS,
        "cv_strategy": "GroupKFold(n_splits=5) on municipality_code (except S3b, S4)",
        "scenarios": [s[0] for s in scenarios] + ["S3b_duplicate_rows_20pct_random"],
    }
    SPEC_OUT.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[OK] V03 LightGBM Data Quality Benchmark completed ->", RES_DIR)
    for _, row in summary_df.iterrows():
        print(
            f"  {row['scenario_id']:32s} | log_rmse={row['log_rmse_mean']:.4f} | "
            f"medape={row['medape_pct_mean']:.2f}% ({row['delta_medape_pct_vs_s0']:+.2f}pt) | "
            f"mae_jpy={row['mae_jpy_mean']:,.0f}"
        )


if __name__ == "__main__":
    main()
