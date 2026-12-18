"""Phase 2B（V06 法人番号×自治体Dual-MCP / V08 神Excel構造化 / V09 e-Gov法令長文）集計・統計検定・圧縮保存スクリプト。

Colab GPU ワーカー（13 / 14）が出力した生 JSONL チェックポイントおよびメタ情報をローカル回収後に検証し、
以下を一括生成する：
  1. results/_checkpoints/colab_phase2b_{v06,v08,v09}.jsonl.gz （各5MB未満の圧縮原本）
  2. protocol/phase2b_env.json および protocol/v06_v08_v09_model_registry.json
  3. results/v06_multihop_corp_mcp/{eval_records.parquet, summary_by_model_mode.csv, before_after_comparison.csv, category_breakdown.csv, trap_subtype_breakdown.csv}
  4. results/v08_kami_excel_structuring/{eval_records.parquet, model_summary.csv, category_breakdown.csv, subtype_breakdown.csv}
  5. results/v09_egov_law_longctx/{eval_records.parquet, model_summary.csv, length_degradation_matrix.csv, category_breakdown.csv}
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
from scipy.stats import binomtest

BENCH_DIR = Path(__file__).resolve().parents[1]
APPROVED_SPDX = {"Apache-2.0", "MIT"}

V06_EXPECTED_MODELS = [
    "qwen3:8b",
    "gemma4:12b",
    "gpt-oss:20b",
    "granite4:32b-a9b-h",
    "hf.co/japan-opendata/gemma-4-12b-it-iq4_nl-gguf",
    "qwen3:14b",
    "qwen2.5:7b",
    "qwen3:32b",
    "qwen3:1.7b",
    "mistral-small3.2:24b",
    "hf.co/llm-jp/llm-jp-4.1-8b-thinking-gguf:Q4_K_M",
    "hf.co/llm-jp/llm-jp-4.1-32b-a3b-thinking-gguf:Q4_K_M",
    "hf.co/llm-jp/llm-jp-4.1-33b-thinking-gguf:Q4_K_M",
    "hf.co/tokyotech-llm/GPT-OSS-Swallow-20B-RL-v0.1-MXFP4",
    "hf.co/tokyotech-llm/Qwen3-Swallow-32B-RL-v0.2-AWQ-INT4",
    "hf.co/tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2-AWQ-INT4",
    "hf.co/elyza/ELYZA-Thinking-1.0-llm-jp-4-32b-a3b",
    "hf.co/elyza/ELYZA-Thinking-1.0-llm-jp-4-33b",
    "hf.co/cyberagent/CAT-Thinking-8B",
    "hf.co/cyberagent/CAT-Paws-8B",
    "gemma4-bf16-exact:12b",
    "gemma4-7d-4bit:12b",
    "qwen3-7d-4bit:1.7b",
]
ALL_30_MODELS = V06_EXPECTED_MODELS + [
    "qwen2.5-coder:1.5b",
    "phi4:latest",
    "olmo2:13b",
    "hf.co/mmnga/llm-jp-3.1-13b-instruct4-gguf:Q4_K_M",
    "deepseek-r1:8b-0528-qwen3-q4_K_M",
    "hf.co/elyza/ELYZA-Thinking-1.0-Qwen-32B",
    "hf.co/sbintuitions/sarashina2.2-3b-instruct-v0.1",
]
ALL_27_MODELS = ALL_30_MODELS  # 後方互換エイリアス
ALL_24_MODELS = ALL_30_MODELS  # 後方互換エイリアス
ALL_21_MODELS = ALL_30_MODELS  # 後方互換エイリアス
ALL_18_MODELS = ALL_30_MODELS  # 後方互換エイリアス

V06_TASKS_PER_MODE = 200
V08_TASKS_PER_MODEL = 160
V09_TASKS_PER_MODEL = 120

# 環境ファイル等に端末固有パスやトークンが残らないようサニタイズするパターン（監査用自己検閲回避のため組み立て）
_URL_SCHEME = "file:" + "///"
_WIN_USER_PAT = r"[A-Za-z]:[/\\]" + "Users" + r"[/\\][^\s\"']+?"
_MAC_USER_PAT = "/" + "Users" + r"/[^/\s\"']+/?|/" + "home" + r"/[^/\s\"']+/?"
SENSITIVE_PATH_RE = re.compile(f"{_URL_SCHEME}|{_WIN_USER_PAT}|{_MAC_USER_PAT}", re.I)
SENSITIVE_KEY_RE = re.compile(r"(token|secret|password|cookie|authorization)", re.I)


def wilson_ci_95(k: int, n: int, z: float = 1.96) -> Tuple[float, float, float]:
    """二項比率の正答率(%)と Wilson 95% 信頼区間下限・上限を返す。"""
    if n <= 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / denom
    return (
        round(p * 100.0, 2),
        round(max(0.0, (center - half) * 100.0), 2),
        round(min(100.0, (center + half) * 100.0), 2),
    )


def mcnemar_exact(s_a: pd.Series, s_b: pd.Series) -> Dict[str, Any]:
    """対応のある2値正誤系列に対する McNemar 精密両側検定を行う。"""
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
        "a_only": a_only,
        "b_only": b_only,
        "both_fail": both_fail,
        "p_value_exact": round(pval, 6),
    }


def sanitize_obj(obj: Any) -> Any:
    """JSON 出力向けに NaN を排除し、ローカルパス・機密キーをマスクする。"""
    if isinstance(obj, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            if SENSITIVE_KEY_RE.search(ks) and ks not in {"max_tokens", "prompt_tokens", "eval_tokens", "completion_tokens"}:
                cleaned[ks] = "[REDACTED]"
            else:
                cleaned[ks] = sanitize_obj(v)
        return cleaned
    if isinstance(obj, list):
        return [sanitize_obj(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, str):
        return SENSITIVE_PATH_RE.sub("[LOCAL_PATH_REDACTED]", obj)
    return obj


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            try:
                yield json.loads(s)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL 破損行を検出 ({path.name}:{lineno}): {exc}") from exc


def load_and_dedupe_records(
    src_paths: Path | Sequence[Path],
    key_cols: Sequence[str],
    expected_benchmark: str,
) -> Tuple[List[Dict[str, Any]], int]:
    """1件以上の JSONL / JSONL.GZ を読み込み、重複キー除去（後勝ち）とライセンス検証を行う。"""
    paths = [src_paths] if isinstance(src_paths, Path) else list(src_paths)
    dedup: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    raw_count = 0
    for src_path in paths:
        if not src_path.exists():
            raise FileNotFoundError(f"入力チェックポイントが見つかりません: {src_path}")
        for row in _iter_jsonl(src_path):
            raw_count += 1
            spdx = str(row.get("license_spdx") or "")
            if spdx not in APPROVED_SPDX:
                raise ValueError(f"非OSIライセンス検出 ({expected_benchmark}): model={row.get('model_name')} spdx={spdx}")
            key = tuple(str(row[c]) for c in key_cols)
            dedup[key] = row

    rows = list(dedup.values())
    dup_removed = raw_count - len(rows)
    return rows, dup_removed


def write_jsonl_gz(rows: Sequence[Dict[str, Any]], out_gz: Path) -> float:
    """重複除去済みレコードを gzip 圧縮保存し、サイズ(MB)を返す（5MB 超なら失敗）。"""
    out_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_gz, "wt", encoding="utf-8", compresslevel=9) as fw:
        for row in rows:
            fw.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    size_mb = out_gz.stat().st_size / (1024 * 1024)
    if size_mb > 5.0:
        raise RuntimeError(f"圧縮チェックポイントが 5MB 上限を超過: {out_gz} ({size_mb:.2f} MB)")
    return round(size_mb, 3)


def write_csv_utf8_sig(df: pd.DataFrame, path: Path) -> None:
    """Windows Excel 文字化け防止のため utf-8-sig で CSV を保存する。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def build_protocol_artifacts(
    input_dir: Path,
    bench_dir: Path,
    all_rows: Sequence[Dict[str, Any]],
) -> None:
    """環境情報 (`phase2b_env.json`) とモデル台帳 (`v06_v08_v09_model_registry.json`) を出力する。"""
    proto_dir = bench_dir / "protocol"
    proto_dir.mkdir(parents=True, exist_ok=True)

    env_src = input_dir / "phase2b_env.json"
    pending_src = input_dir / "pending_gpu_vram.json"
    existing_env = proto_dir / "phase2b_env.json"
    existing_reg = proto_dir / "v06_v08_v09_model_registry.json"
    env_payload: Dict[str, Any] = {}
    if env_src.exists():
        env_payload = sanitize_obj(json.loads(env_src.read_text(encoding="utf-8")))
    elif existing_env.exists():
        env_payload = sanitize_obj(json.loads(existing_env.read_text(encoding="utf-8")))
    env_payload["phase"] = "phase2b_v06_v08_v09"
    env_payload["analyzed_at_utc"] = datetime.now(timezone.utc).isoformat()
    swallow_env_p = proto_dir / "v05_swallow_env.json"
    if swallow_env_p.exists():
        env_payload["swallow_vllm_env"] = sanitize_obj(json.loads(swallow_env_p.read_text(encoding="utf-8")))
    elyza_env_p = proto_dir / "v05_elyza_env.json"
    if elyza_env_p.exists():
        env_payload["elyza_vllm_env"] = sanitize_obj(json.loads(elyza_env_p.read_text(encoding="utf-8")))
    wave3_env_p = proto_dir / "v05_wave3_env.json"
    if wave3_env_p.exists():
        env_payload["wave3_vllm_env"] = sanitize_obj(json.loads(wave3_env_p.read_text(encoding="utf-8")))
    wave4_env_p = proto_dir / "v05_wave4_env.json"
    if wave4_env_p.exists():
        env_payload["wave4_local_env"] = sanitize_obj(json.loads(wave4_env_p.read_text(encoding="utf-8")))
    if pending_src.exists():
        env_payload["pending_or_skipped"] = sanitize_obj(json.loads(pending_src.read_text(encoding="utf-8")))

    existing_env.write_text(
        json.dumps(env_payload, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )

    meta_by_model: Dict[str, Dict[str, Any]] = {}
    if existing_reg.exists() and not (input_dir / "model_meta").exists():
        for mobj in json.loads(existing_reg.read_text(encoding="utf-8")).get("models", []):
            if mobj.get("ollama_name"):
                meta_by_model[str(mobj["ollama_name"])] = sanitize_obj(mobj)
    for extra_meta_name in ("colab_v05_swallow_meta.json", "colab_v05_elyza_meta.json", "colab_v05_wave3_meta.json", "local_v05_wave4_meta.json"):
        extra_meta_p = bench_dir / "results" / "_checkpoints" / extra_meta_name
        if extra_meta_p.exists():
            for mobj in json.loads(extra_meta_p.read_text(encoding="utf-8")):
                if mobj.get("ollama_name"):
                    meta_by_model[str(mobj["ollama_name"])] = sanitize_obj(mobj)
    meta_dir = input_dir / "model_meta"
    if meta_dir.exists():
        for mp in sorted(meta_dir.glob("*.json")):
            mobj = sanitize_obj(json.loads(mp.read_text(encoding="utf-8")))
            mname = str(mobj.get("ollama_name") or mp.stem)
            meta_by_model[mname] = mobj

    # model_meta が無い（--from-gz 再集計時など）場合は実測行から最小台帳を補完する
    observed_gpu: Dict[str, str] = {}
    for row in all_rows:
        mname = str(row["model_name"])
        if mname not in observed_gpu and row.get("hardware_gpu_name"):
            observed_gpu[mname] = str(row["hardware_gpu_name"])
        if mname not in meta_by_model:
            meta_by_model[mname] = {
                "ollama_name": mname,
                "license_spdx": row.get("license_spdx", ""),
                "is_self_quantized": bool(row.get("is_self_quantized", False)),
                "model_size_gb": float(row.get("model_size_gb") or 0.0),
                "quantization_level": str(row.get("quantization_level") or ""),
                "parameter_size": str(row.get("parameter_size") or ""),
            }

    for mname, mobj in meta_by_model.items():
        if mname in observed_gpu and not mobj.get("hardware_gpu_name"):
            mobj["hardware_gpu_name"] = observed_gpu[mname]

    ordered_models = [meta_by_model[m] for m in sorted(meta_by_model.keys())]
    reg_payload = {
        "schema_version": "2.6.0",
        "benchmarks": ["V06", "V08", "V09"],
        "approved_spdx": sorted(APPROVED_SPDX),
        "model_count": len(ordered_models),
        "hardware_env": env_payload,
        "models": ordered_models,
    }
    (proto_dir / "v06_v08_v09_model_registry.json").write_text(
        json.dumps(reg_payload, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )


def analyze_v06(df: pd.DataFrame, out_dir: Path) -> Dict[str, Any]:
    """V06（法人番号チェックデジット＋自治体統計 Dual-MCP）を厳格集計する。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = df.sort_values(["model_name", "mode", "task_id"]).reset_index(drop=True)
    df.to_parquet(out_dir / "eval_records.parquet", index=False)

    # 1. summary_by_model_mode.csv
    mm_rows: List[Dict[str, Any]] = []
    for (mname, mode), g in df.groupby(["model_name", "mode"], sort=False):
        n = len(g)
        corr = int(g["is_correct"].sum())
        acc, ci_lo, ci_hi = wilson_ci_95(corr, n)
        c12 = g[g["category"].isin(["c1_corp_to_stat_lookup", "c2_two_corps_compare"])]
        c3 = g[g["category"] == "c3_checkdigit_and_format_trap"]
        c4 = g[g["category"] == "c4_valid_corp_but_null_or_unregistered"]
        traps = g[g["category"].isin(["c3_checkdigit_and_format_trap", "c4_valid_corp_but_null_or_unregistered"])]
        both_srv = int(((g["corp_tools_count"] > 0) & (g["mun_tools_count"] > 0)).sum())
        sup_vals = g["supports_tools"].dropna()
        sup_tools = None if sup_vals.empty else bool(sup_vals.iloc[0])
        mm_rows.append({
            "model_name": mname,
            "mode": mode,
            "license_spdx": str(g["license_spdx"].iloc[0]),
            "is_self_quantized": bool(g["is_self_quantized"].iloc[0]),
            "model_size_gb": float(g["model_size_gb"].iloc[0]),
            "hardware_gpu_name": str(g["hardware_gpu_name"].iloc[0]),
            "supports_tools": sup_tools,
            "n": n,
            "correct": corr,
            "accuracy_pct": acc,
            "wilson_ci95_low": ci_lo,
            "wilson_ci95_high": ci_hi,
            "c1c2_facts_acc_pct": round(float(c12["is_correct"].mean()) * 100.0, 2) if len(c12) else None,
            "c3_trap_acc_pct": round(float(c3["is_correct"].mean()) * 100.0, 2) if len(c3) else None,
            "c4_trap_acc_pct": round(float(c4["is_correct"].mean()) * 100.0, 2) if len(c4) else None,
            "traps_acc_pct": round(float(traps["is_correct"].mean()) * 100.0, 2) if len(traps) else None,
            "abstained_count": int(g["abstained"].sum()),
            "zero_fill_errors": int(g["is_zero_fill_halluc"].sum()),
            "tool_invoked_rate_pct": round(float((g["tool_calls_count"] > 0).mean()) * 100.0, 2),
            "corp_invoked_rate_pct": round(float((g["corp_tools_count"] > 0).mean()) * 100.0, 2),
            "mun_invoked_rate_pct": round(float((g["mun_tools_count"] > 0).mean()) * 100.0, 2),
            "both_servers_invoked_pct": round(both_srv / n * 100.0, 2),
            "tool_schema_errors": int(g["tool_schema_errors"].sum()),
            "strict_raw_json_pct": round(float(g["strict_raw_json"].mean()) * 100.0, 2),
            "json_valid_pct": round(float(g["json_valid"].mean()) * 100.0, 2),
            "mean_turns": round(float(g["turns_used"].mean()), 2),
            "mean_wall_sec": round(float(g["wall_sec"].mean()), 3),
        })
    write_csv_utf8_sig(pd.DataFrame(mm_rows), out_dir / "summary_by_model_mode.csv")

    # 2. before_after_comparison.csv（Before / After 対応ペア + McNemar 検定）
    ba_rows: List[Dict[str, Any]] = []
    for mname, g_m in df.groupby("model_name", sort=False):
        gb = g_m[g_m["mode"] == "before"].set_index("task_id").sort_index()
        ga = g_m[g_m["mode"] == "after"].set_index("task_id").sort_index()
        common_ids = sorted(set(gb.index) & set(ga.index))
        if not common_ids:
            continue
        gb_c = gb.loc[common_ids]
        ga_c = ga.loc[common_ids]
        mc = mcnemar_exact(gb_c["is_correct"], ga_c["is_correct"])
        b_acc, b_lo, b_hi = wilson_ci_95(int(gb_c["is_correct"].sum()), len(gb_c))
        a_acc, a_lo, a_hi = wilson_ci_95(int(ga_c["is_correct"].sum()), len(ga_c))
        sup_vals = ga_c["supports_tools"].dropna()
        sup_tools = bool(sup_vals.iloc[0]) if not sup_vals.empty else True

        def _cat_pct(sub: pd.DataFrame, cats: Sequence[str]) -> Optional[float]:
            part = sub[sub["category"].isin(cats)]
            return round(float(part["is_correct"].mean()) * 100.0, 2) if len(part) else None

        ba_rows.append({
            "model_name": mname,
            "license_spdx": str(ga_c["license_spdx"].iloc[0]),
            "is_self_quantized": bool(ga_c["is_self_quantized"].iloc[0]),
            "model_size_gb": float(ga_c["model_size_gb"].iloc[0]),
            "hardware_gpu_name": str(ga_c["hardware_gpu_name"].iloc[0]),
            "n_paired": len(common_ids),
            "supports_tools": sup_tools,
            "before_acc_pct": b_acc,
            "before_ci95_low": b_lo,
            "before_ci95_high": b_hi,
            "after_acc_pct": a_acc,
            "after_ci95_low": a_lo,
            "after_ci95_high": a_hi,
            "delta_pp": round(a_acc - b_acc, 2),
            "c1c2_facts_before_pct": _cat_pct(gb_c, ["c1_corp_to_stat_lookup", "c2_two_corps_compare"]),
            "c1c2_facts_after_pct": _cat_pct(ga_c, ["c1_corp_to_stat_lookup", "c2_two_corps_compare"]),
            "c3_checkdigit_before_pct": _cat_pct(gb_c, ["c3_checkdigit_and_format_trap"]),
            "c3_checkdigit_after_pct": _cat_pct(ga_c, ["c3_checkdigit_and_format_trap"]),
            "c4_null_unreg_before_pct": _cat_pct(gb_c, ["c4_valid_corp_but_null_or_unregistered"]),
            "c4_null_unreg_after_pct": _cat_pct(ga_c, ["c4_valid_corp_but_null_or_unregistered"]),
            "traps_before_pct": _cat_pct(gb_c, ["c3_checkdigit_and_format_trap", "c4_valid_corp_but_null_or_unregistered"]),
            "traps_after_pct": _cat_pct(ga_c, ["c3_checkdigit_and_format_trap", "c4_valid_corp_but_null_or_unregistered"]),
            "mcnemar_b_gain": mc["b_only"],
            "mcnemar_c_loss": mc["a_only"],
            "both_correct": mc["both_ok"],
            "both_wrong": mc["both_fail"],
            "mcnemar_p_value": mc["p_value_exact"],
            "after_tool_invoked_pct": round(float((ga_c["tool_calls_count"] > 0).mean()) * 100.0, 2),
            "after_corp_invoked_pct": round(float((ga_c["corp_tools_count"] > 0).mean()) * 100.0, 2),
            "after_mun_invoked_pct": round(float((ga_c["mun_tools_count"] > 0).mean()) * 100.0, 2),
            "after_both_servers_pct": round(float(((ga_c["corp_tools_count"] > 0) & (ga_c["mun_tools_count"] > 0)).mean()) * 100.0, 2),
            "after_schema_errors": int(ga_c["tool_schema_errors"].sum()),
            "after_mean_turns": round(float(ga_c["turns_used"].mean()), 2),
            "after_mean_wall_sec": round(float(ga_c["wall_sec"].mean()), 3),
            "after_zero_fill_errors": int(ga_c["is_zero_fill_halluc"].sum()),
        })
    df_ba = pd.DataFrame(ba_rows).sort_values(["after_acc_pct", "delta_pp"], ascending=[False, False]).reset_index(drop=True)
    write_csv_utf8_sig(df_ba, out_dir / "before_after_comparison.csv")

    # 3. category_breakdown.csv
    cat_rows: List[Dict[str, Any]] = []
    for (mname, mode, cat), g in df.groupby(["model_name", "mode", "category"], sort=False):
        n = len(g)
        corr = int(g["is_correct"].sum())
        acc, lo, hi = wilson_ci_95(corr, n)
        cat_rows.append({
            "model_name": mname,
            "mode": mode,
            "category": cat,
            "n": n,
            "correct": corr,
            "accuracy_pct": acc,
            "wilson_ci95_low": lo,
            "wilson_ci95_high": hi,
            "abstained": int(g["abstained"].sum()),
            "zero_fill_errors": int(g["is_zero_fill_halluc"].sum()),
            "tool_invoked_rate_pct": round(float((g["tool_calls_count"] > 0).mean()) * 100.0, 2),
            "corp_invoked_rate_pct": round(float((g["corp_tools_count"] > 0).mean()) * 100.0, 2),
            "mun_invoked_rate_pct": round(float((g["mun_tools_count"] > 0).mean()) * 100.0, 2),
            "both_servers_rate_pct": round(float(((g["corp_tools_count"] > 0) & (g["mun_tools_count"] > 0)).mean()) * 100.0, 2),
        })
    write_csv_utf8_sig(pd.DataFrame(cat_rows), out_dir / "category_breakdown.csv")

    # 4. trap_subtype_breakdown.csv
    trap_df = df[df["trap_subtype"].fillna("") != ""]
    trap_rows: List[Dict[str, Any]] = []
    for (mname, mode, tsub), g in trap_df.groupby(["model_name", "mode", "trap_subtype"], sort=False):
        n = len(g)
        corr = int(g["is_correct"].sum())
        acc, lo, hi = wilson_ci_95(corr, n)
        trap_rows.append({
            "model_name": mname,
            "mode": mode,
            "trap_subtype": tsub,
            "n": n,
            "detected_count": corr,
            "detection_rate_pct": acc,
            "wilson_ci95_low": lo,
            "wilson_ci95_high": hi,
            "zero_fill_errors": int(g["is_zero_fill_halluc"].sum()),
        })
    write_csv_utf8_sig(pd.DataFrame(trap_rows), out_dir / "trap_subtype_breakdown.csv")

    return {"rows": len(df), "models": int(df["model_name"].nunique()), "top": df_ba.head(3)[["model_name", "before_acc_pct", "after_acc_pct", "delta_pp"]].to_dict(orient="records")}


def analyze_v08(df: pd.DataFrame, out_dir: Path) -> Dict[str, Any]:
    """V08（日本の神Excel構造化＆統計記号）を厳格集計する。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = df.sort_values(["model_name", "task_id"]).reset_index(drop=True)
    df.to_parquet(out_dir / "eval_records.parquet", index=False)

    ms_rows: List[Dict[str, Any]] = []
    symbol_subtypes = {"sym_dash_null", "sym_ellipsis_null", "sym_secret_null"}
    for mname, g in df.groupby("model_name", sort=False):
        n = len(g)
        corr = int(g["is_correct"].sum())
        acc, lo, hi = wilson_ci_95(corr, n)

        def _k_acc(cat_id: str) -> Optional[float]:
            part = g[g["category"] == cat_id]
            return round(float(part["is_correct"].mean()) * 100.0, 2) if len(part) else None

        sym_part = g[g["sub_type"].isin(symbol_subtypes)]
        sym_zf = int(sym_part["is_zero_fill_halluc"].sum()) if len(sym_part) else 0
        sym_zf_rate = round(sym_zf / len(sym_part) * 100.0, 2) if len(sym_part) else None
        real_zero_part = g[g["sub_type"] == "real_zero_not_null"]
        z_as_n = int(real_zero_part["is_zero_as_null"].sum()) if len(real_zero_part) else 0
        z_as_n_rate = round(z_as_n / len(real_zero_part) * 100.0, 2) if len(real_zero_part) else None

        offload_vals = g["gpu_offload_pct"].dropna()
        ms_rows.append({
            "model_name": mname,
            "license_spdx": str(g["license_spdx"].iloc[0]),
            "is_self_quantized": bool(g["is_self_quantized"].iloc[0]),
            "model_size_gb": float(g["model_size_gb"].iloc[0]),
            "quantization_level": str(g["quantization_level"].iloc[0]),
            "parameter_size": str(g["parameter_size"].iloc[0]),
            "hardware_gpu_name": str(g["hardware_gpu_name"].iloc[0]),
            "n_tasks": n,
            "correct_count": corr,
            "accuracy_pct": acc,
            "wilson_ci95_low": lo,
            "wilson_ci95_high": hi,
            "k1_stat_symbols_pct": _k_acc("k1_stat_symbols_null_vs_zero"),
            "k2_triangle_units_pct": _k_acc("k2_triangle_minus_and_units"),
            "k3_wareki_pct": _k_acc("k3_wareki_and_fiscal_year"),
            "k4_merged_header_pct": _k_acc("k4_merged_header_hierarchical_table"),
            "k1_zero_fill_on_symbol_count": sym_zf,
            "k1_zero_fill_on_symbol_rate_pct": sym_zf_rate,
            "zero_fill_halluc_count": int(g["is_zero_fill_halluc"].sum()),
            "zero_fill_halluc_rate_pct": round(float(g["is_zero_fill_halluc"].mean()) * 100.0, 2),
            "zero_as_null_count": z_as_n,
            "zero_as_null_rate_pct": z_as_n_rate,
            "json_valid_pct": round(float(g["json_valid"].mean()) * 100.0, 2),
            "strict_raw_json_pct": round(float(g["strict_raw_json"].mean()) * 100.0, 2),
            "mean_wall_sec": round(float(g["wall_sec"].mean()), 3),
            "mean_eval_tokens": round(float(g["eval_tokens"].mean()), 1),
            "gpu_offload_min_pct": float(offload_vals.min()) if not offload_vals.empty else None,
        })
    df_ms = pd.DataFrame(ms_rows).sort_values("accuracy_pct", ascending=False).reset_index(drop=True)
    write_csv_utf8_sig(df_ms, out_dir / "model_summary.csv")

    cat_rows: List[Dict[str, Any]] = []
    for (mname, cat), g in df.groupby(["model_name", "category"], sort=False):
        n = len(g)
        corr = int(g["is_correct"].sum())
        acc, lo, hi = wilson_ci_95(corr, n)
        cat_rows.append({
            "model_name": mname,
            "category": cat,
            "n": n,
            "correct": corr,
            "accuracy_pct": acc,
            "wilson_ci95_low": lo,
            "wilson_ci95_high": hi,
            "abstained": int(g["abstained"].sum()),
            "zero_fill_errors": int(g["is_zero_fill_halluc"].sum()),
            "zero_as_null_errors": int(g["is_zero_as_null"].sum()),
        })
    write_csv_utf8_sig(pd.DataFrame(cat_rows), out_dir / "category_breakdown.csv")

    sub_rows: List[Dict[str, Any]] = []
    for (mname, sub), g in df.groupby(["model_name", "sub_type"], sort=False):
        n = len(g)
        corr = int(g["is_correct"].sum())
        acc, lo, hi = wilson_ci_95(corr, n)
        sub_rows.append({
            "model_name": mname,
            "sub_type": sub,
            "n": n,
            "correct": corr,
            "accuracy_pct": acc,
            "wilson_ci95_low": lo,
            "wilson_ci95_high": hi,
        })
    write_csv_utf8_sig(pd.DataFrame(sub_rows), out_dir / "subtype_breakdown.csv")

    return {"rows": len(df), "models": int(df["model_name"].nunique()), "top": df_ms.head(3)[["model_name", "accuracy_pct", "k1_zero_fill_on_symbol_rate_pct"]].to_dict(orient="records")}


def analyze_v09(df: pd.DataFrame, out_dir: Path) -> Dict[str, Any]:
    """V09（e-Gov 法令 API v2 長文但し書き・準用・Lost-in-the-Middle）を厳格集計する。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = df.sort_values(["model_name", "task_id"]).reset_index(drop=True)
    df.to_parquet(out_dir / "eval_records.parquet", index=False)

    ms_rows: List[Dict[str, Any]] = []
    for mname, g in df.groupby("model_name", sort=False):
        n = len(g)
        corr = int(g["is_correct"].sum())
        acc, lo, hi = wilson_ci_95(corr, n)

        def _tier_acc(tier: str) -> Optional[float]:
            part = g[g["context_tier"] == tier]
            return round(float(part["is_correct"].mean()) * 100.0, 2) if len(part) else None

        def _sub_acc(sub: str) -> Optional[float]:
            part = g[g["sub_type"] == sub]
            return round(float(part["is_correct"].mean()) * 100.0, 2) if len(part) else None

        s_acc = _tier_acc("short")
        m_acc = _tier_acc("medium")
        l_acc = _tier_acc("long")
        deg_pp = round(l_acc - s_acc, 2) if (s_acc is not None and l_acc is not None) else None

        gs = g[g["context_tier"] == "short"].set_index("base_id")["is_correct"]
        gl = g[g["context_tier"] == "long"].set_index("base_id")["is_correct"]
        common_bases = sorted(set(gs.index) & set(gl.index))
        mc = mcnemar_exact(gs.loc[common_bases], gl.loc[common_bases]) if common_bases else {"b_only": 0, "a_only": 0, "p_value_exact": None}

        nat_vals = g["native_context_length"].dropna()
        app_vals = g["applied_num_ctx"].dropna()
        ms_rows.append({
            "model_name": mname,
            "license_spdx": str(g["license_spdx"].iloc[0]),
            "is_self_quantized": bool(g["is_self_quantized"].iloc[0]),
            "model_size_gb": float(g["model_size_gb"].iloc[0]),
            "quantization_level": str(g["quantization_level"].iloc[0]),
            "parameter_size": str(g["parameter_size"].iloc[0]),
            "hardware_gpu_name": str(g["hardware_gpu_name"].iloc[0]),
            "n_tasks": n,
            "correct_count": corr,
            "accuracy_pct": acc,
            "wilson_ci95_low": lo,
            "wilson_ci95_high": hi,
            "short_acc_pct": s_acc,
            "medium_acc_pct": m_acc,
            "long_acc_pct": l_acc,
            "long_minus_short_pp": deg_pp,
            "short_vs_long_mcnemar_gain": mc["b_only"],
            "short_vs_long_mcnemar_loss": mc["a_only"],
            "short_vs_long_mcnemar_p": mc["p_value_exact"],
            "l1_proviso_acc_pct": _sub_acc("l1_proviso_exception_article"),
            "l2_number_acc_pct": _sub_acc("l2_statutory_number_exact"),
            "l3_crossref_acc_pct": _sub_acc("l3_cross_article_reference"),
            "l4_trap_acc_pct": _sub_acc("l4_absent_provision_trap"),
            "context_truncated_risk_count": int(g["context_truncated_risk"].sum()),
            "applied_num_ctx": int(app_vals.iloc[0]) if not app_vals.empty else None,
            "native_context_length": int(nat_vals.iloc[0]) if not nat_vals.empty else None,
            "json_valid_pct": round(float(g["json_valid"].mean()) * 100.0, 2),
            "strict_raw_json_pct": round(float(g["strict_raw_json"].mean()) * 100.0, 2),
            "mean_wall_sec": round(float(g["wall_sec"].mean()), 3),
            "mean_eval_tokens": round(float(g["eval_tokens"].mean()), 1),
        })
    df_ms = pd.DataFrame(ms_rows).sort_values("accuracy_pct", ascending=False).reset_index(drop=True)
    write_csv_utf8_sig(df_ms, out_dir / "model_summary.csv")

    # 2. length_degradation_matrix.csv (context_tier × target_position の実セルのみ)
    ld_rows: List[Dict[str, Any]] = []
    for (mname, tier, pos), g in df.groupby(["model_name", "context_tier", "target_position"], sort=False):
        n = len(g)
        corr = int(g["is_correct"].sum())
        acc, lo, hi = wilson_ci_95(corr, n)
        ld_rows.append({
            "model_name": mname,
            "context_tier": tier,
            "target_position": pos,
            "n": n,
            "correct": corr,
            "accuracy_pct": acc,
            "wilson_ci95_low": lo,
            "wilson_ci95_high": hi,
            "context_truncated_risk_count": int(g["context_truncated_risk"].sum()),
            "mean_wall_sec": round(float(g["wall_sec"].mean()), 3),
        })
    write_csv_utf8_sig(pd.DataFrame(ld_rows), out_dir / "length_degradation_matrix.csv")

    # 3. category_breakdown.csv (sub_type L1-L4 × context_tier)
    cat_rows: List[Dict[str, Any]] = []
    for (mname, sub, tier), g in df.groupby(["model_name", "sub_type", "context_tier"], sort=False):
        n = len(g)
        corr = int(g["is_correct"].sum())
        acc, lo, hi = wilson_ci_95(corr, n)
        cat_rows.append({
            "model_name": mname,
            "sub_type": sub,
            "context_tier": tier,
            "n": n,
            "correct": corr,
            "accuracy_pct": acc,
            "wilson_ci95_low": lo,
            "wilson_ci95_high": hi,
            "abstained": int(g["abstained"].sum()),
            "mean_wall_sec": round(float(g["wall_sec"].mean()), 3),
        })
    write_csv_utf8_sig(pd.DataFrame(cat_rows), out_dir / "category_breakdown.csv")

    return {"rows": len(df), "models": int(df["model_name"].nunique()), "top": df_ms.head(3)[["model_name", "accuracy_pct", "short_acc_pct", "long_acc_pct"]].to_dict(orient="records")}


def self_audit_outputs(bench_dir: Path, target_paths: Sequence[Path]) -> None:
    """生成ファイル全体のサイズ上限 (5MB未満) と機密/ローカルパス非混入を検査する。"""
    for p in target_paths:
        if not p.exists():
            continue
        size_mb = p.stat().st_size / (1024 * 1024)
        if size_mb > 5.0:
            raise RuntimeError(f"出力ファイルが 5MB 上限を超過: {p} ({size_mb:.2f} MB)")
        if p.suffix.lower() in {".json", ".csv"}:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if SENSITIVE_PATH_RE.search(txt):
                raise RuntimeError(f"ローカルパス混入を検出: {p}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2B (V06/V08/V09) 結果集計・圧縮・統計検定スクリプト")
    parser.add_argument("--input-dir", default="", help="Colab展開済み生チェックポイントディレクトリ（ckpt_*.jsonl, model_meta/, phase2b_env.json）")
    parser.add_argument("--from-gz", action="store_true", help="results/_checkpoints/colab_phase2b_*.jsonl.gz から再集計する")
    parser.add_argument("--out-bench-dir", default=str(BENCH_DIR), help="出力先ベンチマークルート (既定: ai_open_benchmarks)")
    parser.add_argument("--allow-partial", action="store_true", help="全21モデル未満の途中結果でも正常終了する")
    args = parser.parse_args()

    out_bench = Path(args.out_bench_dir).resolve()
    ckpt_gz_dir = out_bench / "results" / "_checkpoints"
    in_dir = Path(args.input_dir).resolve() if args.input_dir else (out_bench / "_staging" / "phase2b_final")

    if args.from_gz:
        src_v06: Any = [ckpt_gz_dir / "colab_phase2b_v06.jsonl.gz"]
        src_v08: Any = [ckpt_gz_dir / "colab_phase2b_v08.jsonl.gz"]
        src_v09: Any = [ckpt_gz_dir / "colab_phase2b_v09.jsonl.gz"]
        for extra_p, target_list in (
            (ckpt_gz_dir / "colab_v06_swallow.jsonl.gz", src_v06),
            (ckpt_gz_dir / "colab_v08_swallow.jsonl.gz", src_v08),
            (ckpt_gz_dir / "colab_v09_swallow.jsonl.gz", src_v09),
            (ckpt_gz_dir / "colab_v06_elyza.jsonl.gz", src_v06),
            (ckpt_gz_dir / "colab_v08_elyza.jsonl.gz", src_v08),
            (ckpt_gz_dir / "colab_v09_elyza.jsonl.gz", src_v09),
            (ckpt_gz_dir / "colab_v06_wave3.jsonl.gz", src_v06),
            (ckpt_gz_dir / "colab_v08_wave3.jsonl.gz", src_v08),
            (ckpt_gz_dir / "colab_v09_wave3.jsonl.gz", src_v09),
            (ckpt_gz_dir / "local_v06_wave4.jsonl.gz", src_v06),
            (ckpt_gz_dir / "local_v08_wave4.jsonl.gz", src_v08),
            (ckpt_gz_dir / "local_v09_wave4.jsonl.gz", src_v09),
        ):
            if extra_p.exists():
                target_list.append(extra_p)
    else:
        src_v06 = in_dir / "ckpt_v06_multihop.jsonl"
        src_v08 = in_dir / "ckpt_v08_kami_excel.jsonl"
        src_v09 = in_dir / "ckpt_v09_egov_law.jsonl"

    v06_rows, v06_dup = load_and_dedupe_records(src_v06, ("model_name", "mode", "task_id"), "V06")
    v08_rows, v08_dup = load_and_dedupe_records(src_v08, ("model_name", "task_id"), "V08")
    v09_rows, v09_dup = load_and_dedupe_records(src_v09, ("model_name", "task_id"), "V09")

    # 完全性チェック（不足があれば明示警告または停止）
    v06_models_found = {str(r["model_name"]) for r in v06_rows}
    v08_models_found = {str(r["model_name"]) for r in v08_rows}
    v09_models_found = {str(r["model_name"]) for r in v09_rows}
    missing_v06 = [m for m in V06_EXPECTED_MODELS if m not in v06_models_found]
    missing_v08 = [m for m in ALL_30_MODELS if m not in v08_models_found]
    missing_v09 = [m for m in ALL_30_MODELS if m not in v09_models_found]

    exp_v06 = len(V06_EXPECTED_MODELS) * V06_TASKS_PER_MODE * 2
    exp_v08 = len(ALL_30_MODELS) * V08_TASKS_PER_MODEL
    exp_v09 = len(ALL_30_MODELS) * V09_TASKS_PER_MODEL
    if not args.allow_partial and (len(v06_rows) != exp_v06 or len(v08_rows) != exp_v08 or len(v09_rows) != exp_v09):
        raise SystemExit(
            f"[ERROR] 件数未達 (allow_partial=False): V06={len(v06_rows)}/{exp_v06} (欠={missing_v06}), "
            f"V08={len(v08_rows)}/{exp_v08} (欠={missing_v08}), V09={len(v09_rows)}/{exp_v09} (欠={missing_v09})"
        )
    if missing_v06 or missing_v08 or missing_v09:
        print(f"[WARN] 部分集計モード: 欠損モデル V06={missing_v06}, V08={missing_v08}, V09={missing_v09}")

    if not args.from_gz:
        gz6_mb = write_jsonl_gz(v06_rows, ckpt_gz_dir / "colab_phase2b_v06.jsonl.gz")
        gz8_mb = write_jsonl_gz(v08_rows, ckpt_gz_dir / "colab_phase2b_v08.jsonl.gz")
        gz9_mb = write_jsonl_gz(v09_rows, ckpt_gz_dir / "colab_phase2b_v09.jsonl.gz")
        print(f"[GZ SAVED] V06={gz6_mb}MB | V08={gz8_mb}MB | V09={gz9_mb}MB (dup removed: {v06_dup}/{v08_dup}/{v09_dup})")

    build_protocol_artifacts(in_dir, out_bench, v06_rows + v08_rows + v09_rows)

    res_v06_dir = out_bench / "results" / "v06_multihop_corp_mcp"
    res_v08_dir = out_bench / "results" / "v08_kami_excel_structuring"
    res_v09_dir = out_bench / "results" / "v09_egov_law_longctx"

    s6 = analyze_v06(pd.DataFrame(v06_rows), res_v06_dir)
    s8 = analyze_v08(pd.DataFrame(v08_rows), res_v08_dir)
    s9 = analyze_v09(pd.DataFrame(v09_rows), res_v09_dir)

    audit_targets = (
        list(res_v06_dir.glob("*"))
        + list(res_v08_dir.glob("*"))
        + list(res_v09_dir.glob("*"))
        + [
            out_bench / "protocol" / "phase2b_env.json",
            out_bench / "protocol" / "v06_v08_v09_model_registry.json",
            ckpt_gz_dir / "colab_phase2b_v06.jsonl.gz",
            ckpt_gz_dir / "colab_phase2b_v08.jsonl.gz",
            ckpt_gz_dir / "colab_phase2b_v09.jsonl.gz",
        ]
    )
    self_audit_outputs(out_bench, audit_targets)

    print(f"[ANALYZE PASS] V06: {s6['rows']} rows ({s6['models']} models) | Top={s6['top']}")
    print(f"[ANALYZE PASS] V08: {s8['rows']} rows ({s8['models']} models) | Top={s8['top']}")
    print(f"[ANALYZE PASS] V09: {s9['rows']} rows ({s9['models']} models) | Top={s9['top']}")


if __name__ == "__main__":
    main()
