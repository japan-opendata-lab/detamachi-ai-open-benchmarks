"""Detamachi AI Open Benchmarks v4.2 Kaggle Dataset パッケージングスクリプト。

V01〜V09（全24モデル・NII LLM-jp-4.1＆東京科学大学Swallow＆ELYZA-Thinking-1.0各3種含む・固有33,320推論・監査39,765行）の設問データ、
監査済み評価ログ（Parquet）・集計表（CSV）・仕様JSON・レポート・プロトコル・CC BY 4.0 ライセンスを
Kaggle の Data Explorer が直接プレビューできるフラット構成に展開し、`dataset-metadata.json` を生成する。
チェックポイント（`_checkpoints/`）や非公開リポジトリ情報・秘密鍵は絶対に含めない。
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_STAGE_DIR = BASE_DIR / "_kaggle_stage"

FORBIDDEN_RE = re.compile(
    r"japan-" r"demographics-api|ghp_[A-Za-z0-9]+|gho_[A-Za-z0-9]+|"
    r"hf_[A-Za-z]{8,}|AIza[0-9A-Za-z_-]{20,}|[A-Za-z]:[/\\]Users[/\\]"
)

# (相対ソースパス, Kaggleフラット配置ファイル名, リソース説明)
FILE_SPECS: list[tuple[str, str, str]] = [
    # 設問・仕様（V01〜V09）
    ("datasets/v01_jp_public_factuality/test_questions.csv", "v01_questions.csv", "V01: 100 Japanese official statistics factuality & missing-value trap questions"),
    ("datasets/v02_jp_dirty_data_cleaning/test_tasks.csv", "v02_tasks.csv", "V02: 100 Japanese dirty business data cleaning tasks (Wareki, Corporate ID, multi-header CSV)"),
    ("datasets/v03_data_quality_ml_impact/experiment_spec.json", "v03_experiment_spec.json", "V03: LightGBM ML data-quality degradation & leakage experiment specification (25,565 land points)"),
    ("datasets/v05_mcp_municipality_screener/test_tasks.csv", "v05_mcp_tasks.csv", "V05: 200 live MCP municipality-screener benchmark tasks (T1 lookup to T4 null/fake traps)"),
    ("datasets/v06_multihop_corp_mcp/test_tasks.csv", "v06_dual_mcp_tasks.csv", "V06: 200 Dual-MCP cross-search tasks (13-digit Corporate Number + Municipality Stats)"),
    ("datasets/v06_multihop_corp_mcp/public_corp_registry.json", "v06_public_corp_registry.json", "V06: 224 public Japanese corporate registry records used by the V06 MCP server"),
    ("datasets/v08_kami_excel_structuring/test_tasks.csv", "v08_kami_excel_tasks.csv", "V08: 160 Japanese 'Kami-Excel' structuring tasks (stat symbols -, ..., x vs 0, Wareki, merged headers)"),
    ("datasets/v09_egov_law_longctx/test_tasks.csv", "v09_egov_law_tasks.csv", "V09: 120 e-Gov Law API v2 long-context tasks (2.5k-18.5k chars, head/middle/tail evidence)"),
    ("datasets/v09_egov_law_longctx/law_sources_manifest.json", "v09_law_sources_manifest.json", "V09: Manifest of 6 current Japanese statutes from Digital Agency e-Gov Law API v2"),
    # V01〜V09 全監査結果（Parquet生ログ + CSV集計表）
    ("results/v01_factuality/eval_records.parquet", "v01_eval_records.parquet", "V01: 900 row-level evaluation records across 9 base OSI OSS models"),
    ("results/v01_factuality/summary_by_model.csv", "v01_summary_by_model.csv", "V01: Per-model factuality accuracy & Wilson 95% CI summary"),
    ("results/v01_factuality/summary_by_category.csv", "v01_summary_by_category.csv", "V01: Per-model, per-category accuracy breakdown for V01"),
    ("results/v02_dirty_data_cleaning/eval_records.parquet", "v02_eval_records.parquet", "V02: 900 row-level Japanese dirty data cleaning records across 9 base models"),
    ("results/v02_dirty_data_cleaning/summary_by_model.csv", "v02_summary_by_model.csv", "V02: Per-model exact-match cleaning summary"),
    ("results/v02_dirty_data_cleaning/summary_by_category.csv", "v02_summary_by_category.csv", "V02: Per-model, per-category breakdown for V02"),
    ("results/v03_data_quality_ml/fold_metrics.parquet", "v03_fold_metrics.parquet", "V03: 45 LightGBM 5-fold GroupKFold metrics across 9 corruption/leakage scenarios"),
    ("results/v03_data_quality_ml/summary_by_scenario.csv", "v03_summary_by_scenario.csv", "V03: Aggregated ML bias & error summary (zero-fill vs NaN, tsubo mix, spatial leak)"),
    ("results/v03_data_quality_ml/regional_bias_summary.csv", "v03_regional_bias_summary.csv", "V03: Regional bias summary by prefecture/tier under ML data defects"),
    ("results/v04_local_gpu_limits/telemetry_records.parquet", "v04_telemetry_records.parquet", "V04: 1,800 inference telemetry logs on NVIDIA L4 24GB (tok/s, VRAM, strict JSON)"),
    ("results/v04_local_gpu_limits/summary_by_model.csv", "v04_summary_by_model.csv", "V04: GPU efficiency, peak VRAM, and strict JSON compliance summary"),
    ("results/v05_mcp_before_after/eval_records.parquet", "v05_eval_records.parquet", "V05: 9,600 paired Before/After MCP evaluation records across all 24 OSI OSS models"),
    ("results/v05_mcp_before_after/before_after_comparison.csv", "v05_before_after_comparison.csv", "V05: Paired Before vs After accuracy, delta (pp), and McNemar p-values (24 models)"),
    ("results/v05_mcp_before_after/summary_by_model_mode.csv", "v05_summary_by_model_mode.csv", "V05: Detailed metrics, wall time, VRAM, and schema errors per model and mode"),
    ("results/v05_mcp_before_after/summary_by_category.csv", "v05_summary_by_category.csv", "V05: Accuracy breakdown across T1-T4 categories (24 models)"),
    ("results/v05_mcp_before_after/repeatability_3runs_records.parquet", "v05_repeatability_3runs_records.parquet", "V05: 10,800 deterministic repeatability records across 18 tool-enabled models x 3 runs"),
    ("results/v05_mcp_before_after/repeatability_3runs_summary.csv", "v05_repeatability_3runs_summary.csv", "V05: 3-run exact prediction/tool consistency & flip counts (18 models)"),
    ("results/v05_mcp_before_after/repeatability_3runs_flips.csv", "v05_repeatability_3runs_flips.csv", "V05: Full 308 task-run flip rows across 11 unstable model configs (0 flips on 7 models)"),
    ("results/v06_multihop_corp_mcp/eval_records.parquet", "v06_eval_records.parquet", "V06: 7,200 Dual-MCP Before/After evaluation records across 18 tool-capable models"),
    ("results/v06_multihop_corp_mcp/before_after_comparison.csv", "v06_before_after_comparison.csv", "V06: Dual-MCP Before vs After accuracy, McNemar p-values, and wall time (18 models)"),
    ("results/v06_multihop_corp_mcp/category_breakdown.csv", "v06_category_breakdown.csv", "V06: Accuracy breakdown across C1-C4 task categories"),
    ("results/v06_multihop_corp_mcp/trap_subtype_breakdown.csv", "v06_trap_subtype_breakdown.csv", "V06: Detection rates for 12/14-digit, invalid check-digit, null & scope traps"),
    ("results/v06_multihop_corp_mcp/summary_by_model_mode.csv", "v06_summary_by_model_mode.csv", "V06: Per-model, per-mode Dual-MCP tool invocation and JSON error summary"),
    ("results/v07_causal_ablation/v07_qwen3_think_ablation_records.parquet", "v07_qwen3_think_records.parquet", "V07A: 1,200 causal ablation records testing Qwen3 Think ON vs OFF on V05"),
    ("results/v07_causal_ablation/v07_qwen3_think_ablation_summary.csv", "v07_qwen3_think_summary.csv", "V07A: Qwen3 Think ON vs OFF recovery & latency tradeoff summary"),
    ("results/v07_causal_ablation/v07_iq4nl_template_ablation_records.parquet", "v07_iq4nl_template_records.parquet", "V07B: 600 ablation records isolating template vs IQ4_NL weight quantization effect"),
    ("results/v07_causal_ablation/v07_iq4nl_template_ablation_summary.csv", "v07_iq4nl_template_summary.csv", "V07B: Official Gemma4 renderer/parser port vs raw IQ4_NL summary"),
    ("results/v07_causal_ablation/v07_modelfile_diff.json", "v07_modelfile_diff.json", "V07B: Structural Modelfile diff between official gemma4:12b and custom IQ4_NL"),
    ("results/v08_kami_excel_structuring/eval_records.parquet", "v08_eval_records.parquet", "V08: 3,840 Japanese Kami-Excel structuring records across all 24 OSS models"),
    ("results/v08_kami_excel_structuring/model_summary.csv", "v08_model_summary.csv", "V08: Overall accuracy, K1-K4 scores, and stat-symbol zero-fill hallucination rate (24 models)"),
    ("results/v08_kami_excel_structuring/category_breakdown.csv", "v08_category_breakdown.csv", "V08: Breakdown across K1 missing symbols, K2 triangle/units, K3 Wareki, K4 merged headers"),
    ("results/v08_kami_excel_structuring/subtype_breakdown.csv", "v08_subtype_breakdown.csv", "V08: Detailed error subtype breakdown for Kami-Excel tasks"),
    ("results/v09_egov_law_longctx/eval_records.parquet", "v09_eval_records.parquet", "V09: 2,880 e-Gov Law long-context reading records across all 24 OSS models"),
    ("results/v09_egov_law_longctx/model_summary.csv", "v09_model_summary.csv", "V09: Overall, Short/Medium/Long accuracy, L1-L4 subscores, and truncation risk (24 models)"),
    ("results/v09_egov_law_longctx/category_breakdown.csv", "v09_category_breakdown.csv", "V09: Breakdown across L1 provisos, L2 thresholds, L3 mutatis mutandis, L4 unstated traps"),
    ("results/v09_egov_law_longctx/length_degradation_matrix.csv", "v09_length_degradation_matrix.csv", "V09: Lost-in-the-Middle accuracy matrix (context tier x head/middle/tail evidence position)"),
    # マスタ集計・規約・ライセンス
    ("publish/detamachi_summary_v1.json", "detamachi_summary_v1.json", "Master audited benchmark summary JSON (schema v4.2.0) with Wilson CI, McNemar tests & 51 SHA-256"),
    ("protocol/v05_model_registry.json", "v05_model_registry.json", "Registry of 24 OSI-approved OSS models (SPDX, binary SHA-256, GPU nodes, llama.cpp / vLLM 0.29/0.30 env)"),
    ("protocol/v06_v08_v09_model_registry.json", "v06_v08_v09_model_registry.json", "Phase 2B model registry with native context lengths and G4 / A100-80GB / L4 hardware metadata (24 models)"),
    ("protocol/v05_swallow_env.json", "v05_swallow_env.json", "Swallow 3-model Colab A100-80GB vLLM 0.29.0 (--concurrency 8) runtime environment log"),
    ("protocol/v05_elyza_env.json", "v05_elyza_env.json", "ELYZA-Thinking-1.0 3-model Colab G4 (RTX PRO 6000 Blackwell) vLLM 0.30.0 official BF16 runtime environment log"),
    ("publish/DETAMACHI_AI_BENCHMARKS_REPORT_v1.md", "DETAMACHI_AI_BENCHMARKS_REPORT_v1.md", "Full analytical research report (v4.2) in Japanese with wins, failure modes & primary attributions"),
    ("protocol/BENCHMARK_PROTOCOL_v1.md", "BENCHMARK_PROTOCOL_v1.md", "Benchmark protocol, OSI license purity gate, statistical definitions & reproduction rules"),
    ("LICENSE_DATA", "LICENSE_DATA.txt", "CC BY 4.0 license and primary public data attribution requirements (primary source terms take precedence)"),
]

DESCRIPTION_MD = """# Detamachi AI Open Benchmarks Suite v4.2 (V01–V09 / Full 24 OSI-Approved OSS LLMs)

An **open, reproducible primary benchmark dataset (CC BY 4.0)** evaluating **24 OSI-approved open-weight LLMs** (`Apache-2.0` ×22, `MIT` ×2 — zero commercial cloud APIs, zero proprietary-license models) across real Japanese public statistics, messy spreadsheets ("Kami-Excel"), statutory reading comprehension (e-Gov Law API v2), live MCP server tool use, deterministic 3-run repeatability, causal ablations, and tabular LightGBM data-quality sensitivity.

**Fixed Core Yardstick (v4.2):** `V05` (Single Municipality Screener MCP + 3-Run Repeatability), `V06` (Dual-MCP: 13-digit Corporate Number + Municipality Stats), `V08` (Kami-Excel & Statistical Missing Symbols), and `V09` (e-Gov Law Long-Context `2.5k–18.5k` chars).

- **Live Web Report & Interactive Explorer:** [https://jpopendata.jp/ai-benchmarks/](https://jpopendata.jp/ai-benchmarks/)
- **ELYZA-Thinking-1.0 Feature Review (Japanese):** [https://jpopendata.jp/reading/elyza-thinking-review/](https://jpopendata.jp/reading/elyza-thinking-review/)
- **Tokyo Tech Swallow Feature Review (Japanese):** [https://jpopendata.jp/reading/swallow-review/](https://jpopendata.jp/reading/swallow-review/)
- **LLM-jp-4.1 Feature Review (Japanese):** [https://jpopendata.jp/reading/llm-jp-4-1-review/](https://jpopendata.jp/reading/llm-jp-4-1-review/)
- **Hugging Face Dataset:** [https://huggingface.co/datasets/japan-opendata/detamachi-ai-open-benchmarks](https://huggingface.co/datasets/japan-opendata/detamachi-ai-open-benchmarks)
- **GitHub Code & Audit Scripts (Apache-2.0):** [https://github.com/japan-opendata-lab/detamachi-ai-open-benchmarks](https://github.com/japan-opendata-lab/detamachi-ai-open-benchmarks)

---

## v4.2 Scale & Audit Status (`PASS`)

- **Unique Tasks:** `880` unique LLM benchmark tasks across `V01–V09` + `25,565` MLIT land-price points (`V03`)
- **Measured Volume:** **`33,320` unique LLM inferences** / **`39,765` total audited records** / **0 unmeasured models** (`51` SHA-256 hashes)
- **24 Models Covered (US, China, France, Japan — Non-OSI `Llama-3-ELYZA-JP` & `Llama-2` excluded):**
  - **Japan ELYZA (`ELYZA-Thinking-1.0`, `vllm 0.30.0`, Colab `G4 RTX PRO 6000 Blackwell`, unquantized official `BF16` weights `64.28–66.44 GB`, official HF `vllm_plugins` without custom rescue):** `elyza/ELYZA-Thinking-1.0-llm-jp-4-33b` (`66.44 GB`, `conc=4`), `elyza/ELYZA-Thinking-1.0-llm-jp-4-32b-a3b` (`64.28 GB`, `conc=8`, `--moe-backend triton`), `elyza/ELYZA-Thinking-1.0-Qwen-32B` (`65.53 GB`, `conc=4`, `--reasoning-parser deepseek_r1`, no native tool support)
  - **Japan Tokyo Tech (`Swallow`, `vllm 0.29.0 --concurrency 8`, A100-80GB, official quantized weights):** `tokyotech-llm/Qwen3-Swallow-32B-RL-v0.2-AWQ-INT4` (`19.33 GB`), `tokyotech-llm/GPT-OSS-Swallow-20B-RL-v0.1-MXFP4` (`13.76 GB`), `tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2-AWQ-INT4` (`6.10 GB`)
  - **Japan NII (`LLM-jp-4.1`, `llama.cpp b13404`, A100-80GB, `Q4_K_M`, default `reasoning_effort=medium`):** `llm-jp-4.1-33b-thinking-gguf:Q4_K_M`, `llm-jp-4.1-32b-a3b-thinking-gguf:Q4_K_M`, `llm-jp-4.1-8b-thinking-gguf:Q4_K_M` + prior gen `llm-jp-3.1-13b-instruct4-gguf:Q4_K_M`
  - **Detamachi Self-Quantized (`Apache-2.0`):** `japan-opendata/gemma-4-12b-it-iq4_nl-gguf` (`IQ4_NL`)
  - **Multinational Official OSS (`Ollama 0.40.22`/`0.40.23`, `think=false`):** `gemma4:12b`, `gpt-oss:20b`, `qwen3:32b`, `qwen3:14b`, `qwen3:8b`, `qwen3:1.7b`, `qwen2.5:7b`, `qwen2.5-coder:1.5b`, `granite4:32b-a9b-h`, `mistral-small3.2:24b`, `deepseek-r1:8b-0528-qwen3-q4_K_M`, `olmo2:13b`, `phi4:latest`

---

## Key v4.2 Findings (Both Wins and Failures Disclosed)

1. **`ELYZA-llm-jp-4-33b` (BF16) excelled on Kami-Excel & Statutory Long-Context; domestic models swept V09 Top 7:** `ELYZA-Thinking-1.0-llm-jp-4-33b` achieved **100.0% (`160/160`, concise `136.2` mean `eval_tokens`)** on `V08` (tying #1 with `llm-jp-4.1-33b` and `Qwen3-Swallow-32B`) and **89.17%** (#2 overall, L1 `100%`, `-2.5 pp` Long−Short, parity `p=0.1796` vs #1 `4.1-33b` `94.17%`) on `V09`, followed by `ELYZA-llm-jp-4-32b-a3b` at #3 (**88.33%**, L3 cross-ref `73.33%`). `ELYZA-Qwen-32B` reached **99.38%** on `V08` (`9W/1L p=0.0215` over base `qwen3:32b`), but dropped to **73.33%** on `V09` (`26.67%` L3 cross-ref, `1W/20L p=0.000021` behind `ELYZA-llm-jp-4-33b`). Note the unquantized **`BF16`** (~65 GB) vs quantized `Q4_K_M`/`AWQ` (~20 GB) precision difference.
2. **Transparent MCP & Repeatability Failure Disclosures:** On `V05` (`temp=0.0`, `seed=42`), `ELYZA-llm-jp-4-33b` beat NII `4.1-33b` Before (`33.5% vs 28.0%, p=0.0266`), yet reached **80.5%** After (`V06` **82.5%**) due to over-abstentions (`14`/`21`) and `json_parse_error` (`10`/`10`), trailing `4.1-33b` (`99.0%`/`99.5%`, `p<1e-6`) and `Qwen3-Swallow-32B` (`97.5%`/`99.0%`, `p<1e-6`). `ELYZA-llm-jp-4-32b-a3b` (`--moe-backend triton`) fell to **54.5%** on `V05` (`mean_eval_tokens = 3,228.8` from hallucinated `functions.answer` calls & `3,072`-token CoT loops) with **72 flipped tasks** across 3 runs (`38.5%` 3/3 tool match; `95` intra-node `Run 2 vs 3` diffs across 5 continuous-batch vLLM models / `308` total diff rows across 18 rep models; `batch=1` 13 models stayed at `0` `Run 2 vs 3` diffs). `ELYZA-Qwen-32B` lacks native tool calling (`supports_tools=False`; `—` on `V05` Rep / `V06`, never zero-filled). Prior Swallow `8B`/`20B` MCP failures (`0.5%`/`11.5%`) and `V08` `1.7B` zero-fill hallucinations (**53.3%**) remain fully disclosed.
3. **Never zero-fill statistical missing symbols (`－` / `…` / `x`):** `7B–33B` leaders kept zero-fill hallucinations at **0%**, while `qwen3:1.7b` (**53.3%**) and `qwen2.5-coder:1.5b` (**26.7%**) fabricated zeros on missing-symbol cells.

---

## Quick Start (Python / pandas)

```python
import pandas as pd

v05 = pd.read_csv("/kaggle/input/detamachi-ai-open-benchmarks/v05_before_after_comparison.csv")
v08 = pd.read_csv("/kaggle/input/detamachi-ai-open-benchmarks/v08_model_summary.csv")
v09 = pd.read_csv("/kaggle/input/detamachi-ai-open-benchmarks/v09_model_summary.csv")
v06_raw = pd.read_parquet("/kaggle/input/detamachi-ai-open-benchmarks/v06_eval_records.parquet")

print(v08[["model_name", "accuracy_pct", "k3_wareki_pct", "k1_zero_fill_on_symbol_rate_pct"]].head(10))
```

---

## License, Attribution & Independence

- **Dataset License:** `CC BY 4.0` (Benchmark design, evaluation protocol & audited measurement records by **Japan Open Data Lab / Detamachi**). Source-derived content remains subject to original Japanese ministry/agency terms (e-Stat / MIC / NTA / MLIT / Digital Agency e-Gov Law API v2 Copyright Act Art. 13).
- **Independence Notice:** Japan Open Data Lab (Detamachi) is an independent open-data research project and is **not** an official service of the Japanese Government, ministries, or municipalities.
"""


def build_kaggle_stage(stage_dir: Path) -> list[dict[str, str]]:
    """Kaggle公開用フラットステージングディレクトリを生成して検証する。"""
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    resources: list[dict[str, str]] = []
    seen_targets: set[str] = set()
    total_bytes = 0

    for src_rel, dst_name, desc in FILE_SPECS:
        src_path = BASE_DIR / src_rel
        if not src_path.is_file():
            raise FileNotFoundError(f"必須ファイルが見つかりません: {src_path}")
        if dst_name in seen_targets:
            raise ValueError(f"出力ファイル名が重複しています: {dst_name}")
        seen_targets.add(dst_name)

        dst_path = stage_dir / dst_name
        shutil.copy2(src_path, dst_path)
        sz = dst_path.stat().st_size
        total_bytes += sz

        # テキスト系ファイルに対する機密・非公開URL混入検査
        if dst_path.suffix.lower() not in {".parquet", ".png"}:
            txt = dst_path.read_text(encoding="utf-8", errors="ignore")
            hits = FORBIDDEN_RE.findall(txt)
            if hits:
                raise RuntimeError(f"禁止トークン検出 ({dst_name}): {sorted(set(hits))}")

        resources.append({"path": dst_name, "description": desc})

    assert total_bytes < 25 * 1024 * 1024, f"合計サイズが25MB上限超過: {total_bytes}"

    subtitle = "24 OSS LLMs (LLM-jp-4.1, Swallow, ELYZA): 33,320 evals on MCP, Excel & Law"
    title = "Detamachi AI Open Benchmarks v4.2 (Japan LLMs)"
    assert len(title) <= 50, f"title超過: {len(title)}"
    assert 20 <= len(subtitle) <= 80, f"subtitle長異常: {len(subtitle)}"

    meta = {
        "id": "japanopendatalab/detamachi-ai-open-benchmarks",
        "title": title,
        "subtitle": subtitle,
        "description": DESCRIPTION_MD,
        "licenses": [{"name": "CC-BY-4.0"}],
        "keywords": [
            "artificial intelligence",
            "nlp",
            "statistical analysis",
            "model comparison",
            "tabular",
        ],
        "resources": resources,
    }
    meta_json = json.dumps(meta, ensure_ascii=False, indent=2)
    if FORBIDDEN_RE.search(meta_json):
        raise RuntimeError("dataset-metadata.json 内に禁止トークンが検出されました")
    (stage_dir / "dataset-metadata.json").write_text(meta_json, encoding="utf-8")

    print(
        f"[KAGGLE STAGE PASS] {len(resources)} files + dataset-metadata.json staged at {stage_dir} "
        f"({total_bytes / (1024 * 1024):.2f} MB)"
    )
    return resources


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Detamachi AI Open Benchmarks v4.2 Kaggle パッケージ生成")
    ap.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR, help="ステージング先フォルダ")
    args = ap.parse_args(argv)
    build_kaggle_stage(args.stage_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
