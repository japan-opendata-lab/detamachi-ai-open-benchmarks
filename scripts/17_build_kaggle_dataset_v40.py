"""Detamachi AI Open Benchmarks v4.4 Kaggle Dataset パッケージングスクリプト。

V01〜V09（全30モデル・NII LLM-jp-4.1＆東工大Swallow＆ELYZA-Thinking-1.0＆Wave 3 CAT/Sarashina＆Wave 4 自社ローカル量子化3種含む・固有41,400推論・監査48,845行）の設問データ、
監査済み評価ログ（Parquet）・集計表（CSV）・仕様JSON・レポート・プロトコル・レビュー図版・CC BY 4.0 ライセンスを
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
    ("results/v05_mcp_before_after/eval_records.parquet", "v05_eval_records.parquet", "V05: 12,000 paired Before/After MCP evaluation records across all 30 OSI OSS models"),
    ("results/v05_mcp_before_after/before_after_comparison.csv", "v05_before_after_comparison.csv", "V05: Paired Before vs After accuracy, delta (pp), and McNemar p-values (30 models)"),
    ("results/v05_mcp_before_after/summary_by_model_mode.csv", "v05_summary_by_model_mode.csv", "V05: Detailed metrics, wall time, VRAM, and schema errors per model and mode"),
    ("results/v05_mcp_before_after/summary_by_category.csv", "v05_summary_by_category.csv", "V05: Accuracy breakdown across T1-T4 categories (30 models)"),
    ("results/v05_mcp_before_after/repeatability_3runs_records.parquet", "v05_repeatability_3runs_records.parquet", "V05: 13,800 deterministic repeatability records across 23 tool-evaluated models x 3 runs"),
    ("results/v05_mcp_before_after/repeatability_3runs_summary.csv", "v05_repeatability_3runs_summary.csv", "V05: 3-run exact prediction/tool consistency & flip counts (23 models; 11 zero-flip)"),
    ("results/v05_mcp_before_after/repeatability_3runs_flips.csv", "v05_repeatability_3runs_flips.csv", "V05: Full 341 task-run flip rows across 12 unstable model configs (0 flips on 11 models)"),
    ("results/v06_multihop_corp_mcp/eval_records.parquet", "v06_eval_records.parquet", "V06: 9,200 Dual-MCP Before/After evaluation records across 23 tool-capable/evaluated models"),
    ("results/v06_multihop_corp_mcp/before_after_comparison.csv", "v06_before_after_comparison.csv", "V06: Dual-MCP Before vs After accuracy, McNemar p-values, and wall time (23 models)"),
    ("results/v06_multihop_corp_mcp/category_breakdown.csv", "v06_category_breakdown.csv", "V06: Accuracy breakdown across C1-C4 task categories"),
    ("results/v06_multihop_corp_mcp/trap_subtype_breakdown.csv", "v06_trap_subtype_breakdown.csv", "V06: Detection rates for 12/14-digit, invalid check-digit, null & scope traps"),
    ("results/v06_multihop_corp_mcp/summary_by_model_mode.csv", "v06_summary_by_model_mode.csv", "V06: Per-model, per-mode Dual-MCP tool invocation and JSON error summary"),
    ("results/v07_causal_ablation/v07_qwen3_think_ablation_records.parquet", "v07_qwen3_think_records.parquet", "V07A: 1,200 causal ablation records testing Qwen3 Think ON vs OFF on V05"),
    ("results/v07_causal_ablation/v07_qwen3_think_ablation_summary.csv", "v07_qwen3_think_summary.csv", "V07A: Qwen3 Think ON vs OFF recovery & latency tradeoff summary"),
    ("results/v07_causal_ablation/v07_iq4nl_template_ablation_records.parquet", "v07_iq4nl_template_records.parquet", "V07B: 600 ablation records isolating template vs IQ4_NL weight quantization effect"),
    ("results/v07_causal_ablation/v07_iq4nl_template_ablation_summary.csv", "v07_iq4nl_template_summary.csv", "V07B: Official Gemma4 renderer/parser port vs raw IQ4_NL summary"),
    ("results/v07_causal_ablation/v07_modelfile_diff.json", "v07_modelfile_diff.json", "V07B: Structural Modelfile diff between official gemma4:12b and custom IQ4_NL"),
    ("results/v08_kami_excel_structuring/eval_records.parquet", "v08_eval_records.parquet", "V08: 4,800 Japanese Kami-Excel structuring records across all 30 OSS models"),
    ("results/v08_kami_excel_structuring/model_summary.csv", "v08_model_summary.csv", "V08: Overall accuracy, K1-K4 scores, and stat-symbol zero-fill hallucination rate (30 models)"),
    ("results/v08_kami_excel_structuring/category_breakdown.csv", "v08_category_breakdown.csv", "V08: Breakdown across K1 missing symbols, K2 triangle/units, K3 Wareki, K4 merged headers"),
    ("results/v08_kami_excel_structuring/subtype_breakdown.csv", "v08_subtype_breakdown.csv", "V08: Detailed error subtype breakdown for Kami-Excel tasks"),
    ("results/v09_egov_law_longctx/eval_records.parquet", "v09_eval_records.parquet", "V09: 3,600 e-Gov Law long-context reading records across all 30 OSS models"),
    ("results/v09_egov_law_longctx/model_summary.csv", "v09_model_summary.csv", "V09: Overall, Short/Medium/Long accuracy, L1-L4 subscores, and 4K/8K ctx exceedances (30 models)"),
    ("results/v09_egov_law_longctx/category_breakdown.csv", "v09_category_breakdown.csv", "V09: Breakdown across L1 provisos, L2 thresholds, L3 mutatis mutandis, L4 unstated traps"),
    ("results/v09_egov_law_longctx/length_degradation_matrix.csv", "v09_length_degradation_matrix.csv", "V09: Lost-in-the-Middle accuracy matrix (context tier x head/middle/tail evidence position)"),
    # マスタ集計・規約・ライセンス
    ("publish/detamachi_summary_v1.json", "detamachi_summary_v1.json", "Master audited benchmark summary JSON (schema v4.4.0) with Wilson CI, McNemar tests & 53 SHA-256"),
    ("protocol/v05_model_registry.json", "v05_model_registry.json", "Registry of 30 OSI-approved OSS models (SPDX, binary SHA-256, GPU nodes, llama.cpp / vLLM / local RTX 3060)"),
    ("protocol/v06_v08_v09_model_registry.json", "v06_v08_v09_model_registry.json", "Phase 2B model registry with native context lengths and RTX 3060 / A100-40GB / G4 / A100-80GB / L4 metadata (30 models)"),
    ("protocol/v05_swallow_env.json", "v05_swallow_env.json", "Swallow 3-model Colab A100-80GB vLLM 0.29.0 (--concurrency 8) runtime environment log"),
    ("protocol/v05_elyza_env.json", "v05_elyza_env.json", "ELYZA-Thinking-1.0 3-model Colab G4 (RTX PRO 6000 Blackwell) vLLM 0.30.0 official BF16 runtime environment log"),
    ("protocol/v05_wave3_env.json", "v05_wave3_env.json", "Wave 3 lightweight domestic 3-model (CAT-8B, sarashina2.2-3b) Colab A100-40GB vLLM 0.29.0 BF16 runtime environment log"),
    ("protocol/v05_wave4_env.json", "v05_wave4_env.json", "Wave 4 local RTX 3060 12GB Ollama 0.40.5 self-quantized 3-model runtime & COI disclosure log"),
    ("publish/assets/cat-sarashina-review-v1.png", "cat-sarashina-review-v1.png", "Wave 3 CAT-8B & Sarashina2.2-3B 4-suite comparison infographic PNG (1600x980)"),
    ("publish/assets/self-quant-gemma4-review-v1.png", "self-quant-gemma4-review-v1.png", "Wave 4 self-quantized Gemma-4 & Qwen3 4-suite comparison infographic PNG (1600x980)"),
    ("publish/DETAMACHI_AI_BENCHMARKS_REPORT_v1.md", "DETAMACHI_AI_BENCHMARKS_REPORT_v1.md", "Full analytical research report (v4.4) in Japanese with wins, failure modes & primary attributions"),
    ("protocol/BENCHMARK_PROTOCOL_v1.md", "BENCHMARK_PROTOCOL_v1.md", "Benchmark protocol, OSI license purity gate, statistical definitions & reproduction rules"),
    ("LICENSE_DATA", "LICENSE_DATA.txt", "CC BY 4.0 license and primary public data attribution requirements (primary source terms take precedence)"),
]

DESCRIPTION_MD = """# Detamachi AI Open Benchmarks Suite v4.4 (V01–V09 / Full 30 OSI-Approved OSS LLMs)

An **open, reproducible primary benchmark dataset (CC BY 4.0)** evaluating **30 OSI-approved open-weight LLMs** (`Apache-2.0` ×27, `MIT` ×3 — zero commercial cloud APIs, zero proprietary-license models) across real Japanese public statistics, messy spreadsheets ("Kami-Excel"), statutory reading comprehension (e-Gov Law API v2), live MCP server tool use, deterministic 3-run repeatability, causal ablations, and tabular LightGBM data-quality sensitivity.

**Fixed Core Yardstick (v4.4):** `V05` (Single Municipality Screener MCP + 3-Run Repeatability), `V06` (Dual-MCP: 13-digit Corporate Number + Municipality Stats), `V08` (Kami-Excel & Statistical Missing Symbols), and `V09` (e-Gov Law Long-Context `2.5k–18.5k` chars).

- **Live Web Report & Interactive Explorer:** [https://jpopendata.jp/ai-benchmarks/](https://jpopendata.jp/ai-benchmarks/)
- **Wave 4 Self-Quantized Local Feature Review (Japanese):** [https://jpopendata.jp/reading/self-quant-gemma4-review/](https://jpopendata.jp/reading/self-quant-gemma4-review/)
- **Wave 3 CAT-8B & Sarashina2.2-3B Feature Review (Japanese):** [https://jpopendata.jp/reading/cat-sarashina-review/](https://jpopendata.jp/reading/cat-sarashina-review/)
- **ELYZA-Thinking-1.0 Feature Review (Japanese):** [https://jpopendata.jp/reading/elyza-thinking-review/](https://jpopendata.jp/reading/elyza-thinking-review/)
- **Tokyo Tech Swallow Feature Review (Japanese):** [https://jpopendata.jp/reading/swallow-review/](https://jpopendata.jp/reading/swallow-review/)
- **LLM-jp-4.1 Feature Review (Japanese):** [https://jpopendata.jp/reading/llm-jp-4-1-review/](https://jpopendata.jp/reading/llm-jp-4-1-review/)
- **Hugging Face Dataset:** [https://huggingface.co/datasets/japan-opendata/detamachi-ai-open-benchmarks](https://huggingface.co/datasets/japan-opendata/detamachi-ai-open-benchmarks)
- **GitHub Code & Audit Scripts (Apache-2.0):** [https://github.com/japan-opendata-lab/detamachi-ai-open-benchmarks](https://github.com/japan-opendata-lab/detamachi-ai-open-benchmarks)

---

## v4.4 Scale & Audit Status (`PASS`)

- **Unique Tasks:** `880` unique LLM benchmark tasks across `V01–V09` + `25,565` MLIT land-price points (`V03`)
- **Measured Volume:** **`41,400` unique LLM inferences** / **`48,845` total audited records** / **0 unmeasured models** (`53` SHA-256 hashes)
- **30 Models Covered (US, China, France, Japan — Non-OSI `Llama-3/2`, `Llama-3.1-70B-Japanese-Instruct`, `calm2`, `plamo-3`, `gemma3-7d-*` & broken `gemma4-bf16-rmt-ot:12b` excluded):**
  - **Wave 4 Local Self-Quantized (`Ollama 0.40.5`, local `RTX 3060 12GB`, `batch=1`, 100% GPU, $0 Colab; COI / `local_ollama_only` / `modelfile_license_omitted` disclosed):** `gemma4-bf16-exact:12b` (`5tier-BF16-master`, GGUF `BF16`, `9.03 GB`, upstream `google/gemma-4-12B` `Apache-2.0`), `gemma4-7d-4bit:12b` (`7D-IQ3_S-4bit`, GGUF `BF16`, `6.72 GB`), `qwen3-7d-4bit:1.7b` (`7D-IQ3_S-4bit`, GGUF `IQ4_NL`, `1.15 GB`, upstream `Qwen/Qwen3-1.7B` `Apache-2.0`)
  - **Wave 3 Lightweight Domestic (`vllm 0.29.0`, Colab `A100-SXM4-40GB`, `sentencepiece 0.2.1`, unquantized official `BF16` `6.71–16.38 GB`, 12GB local GPU assumes Q4/AWQ quantization):** `cyberagent/CAT-Thinking-8B` (`Apache-2.0`, `16.38 GB`, `hermes+qwen3`), `cyberagent/CAT-Paws-8B` (`Apache-2.0`, `16.38 GB`, `hermes+qwen3`), `sbintuitions/sarashina2.2-3b-instruct-v0.1` (`MIT`, `6.71 GB`, `native_ctx=8192`, custom `<|tool_calls|>`/`tool_results` template -> `supports_tools=False`)
  - **Japan ELYZA (`ELYZA-Thinking-1.0`, `vllm 0.30.0`, Colab `G4 RTX PRO 6000 Blackwell`, unquantized official `BF16` weights `64.28–66.44 GB`, official HF `vllm_plugins` without custom rescue):** `elyza/ELYZA-Thinking-1.0-llm-jp-4-33b`, `elyza/ELYZA-Thinking-1.0-llm-jp-4-32b-a3b`, `elyza/ELYZA-Thinking-1.0-Qwen-32B`
  - **Japan Tokyo Tech (`Swallow`, `vllm 0.29.0 --concurrency 8`, A100-80GB, official quantized weights):** `Qwen3-Swallow-32B-RL-v0.2-AWQ-INT4`, `GPT-OSS-Swallow-20B-RL-v0.1-MXFP4`, `Qwen3-Swallow-8B-RL-v0.2-AWQ-INT4`
  - **Japan NII (`LLM-jp-4.1`, `llama.cpp b13404`, A100-80GB, `Q4_K_M`):** `llm-jp-4.1-33b-thinking-gguf:Q4_K_M`, `llm-jp-4.1-32b-a3b-thinking-gguf:Q4_K_M`, `llm-jp-4.1-8b-thinking-gguf:Q4_K_M` + prior gen `llm-jp-3.1-13b-instruct4-gguf:Q4_K_M`
  - **Detamachi Published Self-Quantized (`Apache-2.0`):** `japan-opendata/gemma-4-12b-it-iq4_nl-gguf` (`IQ4_NL`)
  - **Multinational Official OSS (`Ollama 0.40.22`/`0.40.23`, `think=false`):** `gemma4:12b`, `gpt-oss:20b`, `qwen3:32b`, `qwen3:14b`, `qwen3:8b`, `qwen3:1.7b`, `qwen2.5:7b`, `qwen2.5-coder:1.5b`, `granite4:32b-a9b-h`, `mistral-small3.2:24b`, `deepseek-r1:8b-0528-qwen3-q4_K_M`, `olmo2:13b`, `phi4:latest`

---

## Key v4.4 Findings (Both Wins and Failures Disclosed)

1. **Wave 4 (`RTX 3060 12GB`, `Ollama 0.40.5`, Local Self-Quantized Apache-2.0) Results:** `gemma4-bf16-exact:12b` (`5tier-BF16-master`, `9.03 GB`, `9,942 MiB` VRAM, 100% GPU) tied for **#2 on `V05` (`97.5%`, `0` flips)**, reached **98.0% (`V06` #7, `0` schema errors)**, **98.12% (`V08` #9 tie, `0` zero-fills)**, and **83.33% (`V09` #6, `S 87.5% -> L 82.5%`)** — statistically matching official `gemma4:12b` (`p=0.1797..1.0`). `gemma4-7d-4bit:12b` (`6.72 GB`, `7,933 MiB` VRAM) tied for **#2 on `V06` (`99.0%`)**, hit `95.62%` (`V08`) and `81.67%` (`V09`), yet dropped to **`68.0%` on `V05`** (`128` schema errors; `p<1e-6` vs `bf16-exact`/`gemma4:12b`). Conversely, `qwen3-7d-4bit:1.7b` (`1.15 GB`, `2,776 MiB` VRAM) ranked **last (#30) on `V08` at `25.00%`** (`14` zero-fill hallucinations = `46.67%`; `1W/23L p=3e-6` vs official `qwen3:1.7b`), `41.0%` (`V05`), `55.0%` (`V06`), and `51.67%` (`V09` `L 32.5%`). Local sibling `gemma4-bf16-rmt-ot:12b` could not load (missing blob -> Ollama `/api/show HTTP 500`) and was excluded alongside non-OSI `gemma3-7d-*`.
2. **Wave 3 & Large Domestic Leaders:** `llm-jp-4.1-33b` kept the overall sweep (`V05` **99.0%**, `V06` **99.5%**, `V08` **100.0%**, `V09` **94.17%**), followed by `ELYZA-llm-jp-4-33b` (`V08` **100.0%**, `V09` **89.17%** #2), `Qwen3-Swallow-32B` (`V05` **97.5%**, `V06` **99.0%**, `V08` **100.0%**, `V09` **86.67%**), and `CAT-8B`/`sarashina2.2-3b` (`V08` **98.12%** / `72.50%` with `0` zero-fills; `CAT-Paws` `V05`/`V06` `0.0%` raw JSON `tc=0%`; `sarashina` `supports_tools=False` and `32` `V09` `8K` exceedances). Across `23` repeatable models (`13,800` runs), all `16` `batch=1` configs had **0** intra-node `Run 2 vs 3` diffs, whereas `7` continuous-batch vLLM configs showed **108** intra-node `Run 2 vs 3` diffs (`341` total flip rows / `187` correct-flipped rows; `11` models with `0` flips).
3. **Never zero-fill statistical missing symbols (`－` / `…` / `x`):** `7B–33B` and `sarashina2.2-3b` (`3.4B`) kept zero-fill hallucinations at **0%**, while 1.5B–1.7B models (`qwen3:1.7b` **53.3%**, `qwen3-7d-4bit:1.7b` **46.7%**, `qwen2.5-coder:1.5b` **26.7%**) fabricated zeros on missing-symbol cells.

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

    subtitle = "30 OSS LLMs (4.1, Swallow, ELYZA, CAT, Wave 4): 41,400 evals"
    title = "Detamachi AI Open Benchmarks v4.4 (Japan LLMs)"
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
    ap = argparse.ArgumentParser(description="Detamachi AI Open Benchmarks v4.4 Kaggle パッケージ生成")
    ap.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR, help="ステージング先フォルダ")
    args = ap.parse_args(argv)
    build_kaggle_stage(args.stage_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
