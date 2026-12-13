---
license: cc-by-4.0
language:
- ja
- en
task_categories:
- question-answering
- text-generation
- tabular-regression
tags:
- japanese
- open-data
- benchmark
- hallucination
- data-cleaning
- local-llm
- apache-2.0
- tool-use
- mcp
- primary-empirical-data
pretty_name: Detamachi AI Open Benchmarks Suite v1.2
---

# Detamachi AI Open Benchmarks Suite v1.2 (V01–V05: Including 18-Run Live MCP Evaluation)

A reproducible **primary empirical benchmark suite** evaluating **100% OSI-approved open-source LLMs (Apache-2.0 / MIT only, 1.5B–32B)** and **LightGBM data-quality sensitivity** across authentic Japanese public statistics, messy administrative text, official land appraisal records, and **Before/After live MCP tool integration (`municipality-screener-mcp`)**—with **zero reliance on commercial cloud LLMs** and full statistical testing (Wilson 95% CIs and McNemar exact tests).

> **Attribution & Non-Affiliation Notice**:
> - **Primary Empirical Data & Test Design (`CC BY 4.0`)**: The benchmark task definitions (100 V01 + 100 V02 + 200 V05 = 400 items), evaluation protocol, and all 5,400 LLM inference records (1,800 static + 3,600 Before/After MCP) plus 45 LightGBM fold metrics were independently designed and measured by **Japan Open Data Lab (detamachi / https://jpopendata.jp/)**.
> - **Upstream Public Data Sources (Original Terms Apply)**: Input facts and statistics derive from official Japanese public open data compiled by Japan Open Data Lab (*SSDSE-A*, *2025 Population Census*, *Municipal Taxation Survey*, *Local Fiscal Indicators FY2024*, *Furusato Nozei Survey FY2025*, *Economic Census 2021*, *Medical Facilities Survey*, *School Basic Survey*, Digital Agency *Address Base Registry*, NTA / METI *gBizINFO*, MLIT *Official Land Price Survey 2026* / *Real Estate Transactions* / *Michi-no-eki*, NPA *Traffic Accidents 2023*, and Project PLATEAU). Where upstream terms differ, **original source terms take priority**.
> - **Independent Research Project**: Japan Open Data Lab (detamachi) is an independent open-data research initiative and is **not** affiliated with or endorsed by the Japanese government or any ministry/municipality.

---

## Included Series (V01–V05)

| Series | Focus | Records | Files |
|---|---|---:|---|
| **V01** (`v01_jp_public_factuality`) | Japanese 5-digit JIS code zero-preservation, table-grounded arithmetic, explicit `null` / out-of-range / fake-entity abstention traps, population scale bins | **100** questions × 9 models = **900** | `datasets/v01_jp_public_factuality/`, `results/v01_factuality/` |
| **V02** (`v02_jp_dirty_data_cleaning`) | Full-width / half-width address & postal normalization, corporate entity & 13-digit `corporate_number` validation (including 6 malformed 12/14-digit traps), Japanese era (*Wareki*) / units (up to 兆) / statistical missing symbols (`－`, `…`, `X`, `***`, `秘匿` vs `0`), 3-row header SSDSE CSV extraction | **100** tasks × 9 models = **900** | `datasets/v02_jp_dirty_data_cleaning/`, `results/v02_dirty_data_cleaning/` |
| **V03** (`v03_data_quality_ml`) | Impact of 15% naive zero-filling, 5% m²/tsubo unit mixing, duplicate leaks, spatial GroupKFold leakage, target leakage, and dirty category strings on LightGBM across 25,565 MLIT land price points | 9 scenarios × 5 folds = **45** | `datasets/v03_data_quality_ml_impact/`, `results/v03_data_quality_ml/` |
| **V04** (`v04_local_gpu_limits`) | Dedicated NVIDIA L4 (23,034 MiB, 100% GPU offload, Ollama 0.40.22) latency, tokens/sec, peak VRAM, and strict raw JSON compliance across all 9 models | V01+V02 = **1,800** | `results/v04_local_gpu_limits/` |
| **V05** (`v05_mcp_before_after`) | Paired **Before vs. After** evaluation connected to live `municipality-screener-mcp` (1,741 municipalities × 50 indicators) across single-lookup, multi-city compare, conditional screening, and `null`/fake/out-of-scope traps | **200** tasks × 9 models × 2 modes = **3,600** | `datasets/v05_mcp_municipality_screener/`, `results/v05_mcp_before_after/` |

---

## Key Empirical Findings (Both Wins and Failures Disclosed)

### 1. V05 Live MCP Before / After (All 9 Models, 18 Runs on NVIDIA RTX PRO 6000 Blackwell, `think=false`, `temp=0.0`, `seed=42`)

| Model | License | Before [95% CI] | After (MCP) [95% CI] | Delta (McNemar p) | Known Facts (n=150) | Traps (n=50) | Tool Calls / Schema Errs |
|---|---|---:|---:|---|---:|---:|---|
| `gemma4:12b` (Official Q4_K_M) | Apache-2.0 | 38.5% `[32.0, 45.4]` | **95.0%** `[91.0, 97.3]` | **+56.5 pp** (`p < 1e-6`) | 20.0% → **95.33%** | 94.0% → **94.0%** | 100% / 60 |
| `qwen3:8b` | Apache-2.0 | 38.5% `[32.0, 45.4]` | **88.0%** `[82.8, 91.8]` | **+49.5 pp** (`p < 1e-6`) | 20.0% → 88.67% | 94.0% → 86.0% | 100% / 133 |
| `hf.co/japan-opendata/gemma-4-12b-it-iq4_nl-gguf` *(Self-Quantized)* | Apache-2.0 | 35.5% `[29.2, 42.4]` | **72.0%** `[65.4, 77.8]` | **+36.5 pp** (`p < 1e-6`) | 16.0% → 72.0% | 94.0% → 72.0% | 100% / 196 |
| `qwen3:14b` | Apache-2.0 | 38.0% `[31.6, 44.9]` | 64.5% `[57.7, 70.8]` | +26.5 pp (`p < 1e-6`) | 22.67% → 56.67% | 84.0% → 88.0% | 99.5% / 96 |
| `qwen2.5:7b` | Apache-2.0 | **39.5%** `[33.0, 46.4]` | 62.5% `[55.6, 68.9]` | +23.0 pp (`p = 1e-6`) | 19.33% → 53.33% | **100.0%** → 90.0% | 98.0% / 189 |
| `qwen3:32b` | Apache-2.0 | 35.5% `[29.2, 42.4]` | 59.0% `[52.1, 65.6]` | +23.5 pp (`p = 1e-6`) | 22.0% → 47.33% | 76.0% → **94.0%** | 99.0% / 113 |
| `qwen3:1.7b` | Apache-2.0 | 32.5% `[26.4, 39.3]` | 47.5% `[40.7, 54.4]` | +15.0 pp (`p = 0.00122`) | 14.67% → 38.67% | 86.0% → 74.0% | 85.5% / 66 |
| `qwen2.5-coder:1.5b` | Apache-2.0 | 11.0% `[7.4, 16.1]` | 20.0% `[15.1, 26.1]` | +9.0 pp (`p = 4e-5`) | 11.33% → 12.0% | 10.0% → 44.0% | **0.0%** *(never invoked)* |
| `phi4:latest` | MIT | 28.5% `[22.7, 35.1]` | **0.0%** `[0.0, 1.9]` | **-28.5 pp** *(unsupported)* | 5.33% → 0.0% | 98.0% → 0.0% | Unsupported (`HTTP 400`) |

- **Empirical Takeaway on MCP Grounding & Failure Modes**: Without MCP tools, factual municipal accuracy (`T1–T3`, n=150) stays at `5.33%–22.67%` across all 9 OSS models. Connecting live `municipality-screener-mcp` lifts 6 of 9 models to **100.0%** on single lookups (`T1`), led by `gemma4:12b` at **95.0%** overall (`95.33%` factual, `94.0%` traps). At the same time, real-world failure modes emerged sharply: (1) under `think=false`, `qwen3:14b` (64.5%) and `qwen3:32b` (59.0%) trailed `qwen3:8b` (88.0%) because the larger Qwen3 models frequently abstained with `null` after a single `compare_municipalities` schema error rather than calling `list_indicators` to recover; (2) self-quantized `IQ4_NL` trailed official `gemma4:12b` significantly under multi-turn MCP (`72.0%` vs `95.0%`, `p < 1e-6`, `196` vs `60` schema errors); (3) `phi4:latest` lacked Ollama native tool-calling template support (`HTTP 400`), and `qwen2.5-coder:1.5b` invoked zero tool calls (`0.0%`) and still emitted 3 zero-fill errors on missing `null` data (`07546` Futaba Town).

#### 3-Run Identical-Condition Repeatability (`temp=0.0`, `seed=42`, `think=false`, 7 Tool-Capable Models = 4,200 Evals)

| Model | Run 1 | Run 2 | Run 3 | Mean ± SD | 3/3 Exact Correct | 3/3 Exact Pred | 3/3 Exact Tools | Flips | Majority (2/3) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemma4:12b` (Official) | 95.0% | 95.0% | 95.0% | **95.00% ± 0.000** | **100.0%** | **100.0%** | **100.0%** | **0** | 95.0% |
| `qwen3:8b` | 88.0% | 89.5% | 89.5% | **89.00% ± 0.866** | 97.5% | 95.0% | 96.5% | 5 | 89.5% |
| `hf.co/japan-opendata/gemma-4-12b-it-iq4_nl-gguf` *(Self)* | 72.0% | 72.0% | 72.0% | **72.00% ± 0.000** | **100.0%** | **100.0%** | **100.0%** | **0** | 72.0% |
| `qwen3:14b` | 64.5% | 63.0% | 63.0% | **63.50% ± 0.866** | 97.5% | 97.0% | 98.0% | 5 | 63.0% |
| `qwen2.5:7b` | 62.5% | 62.0% | 62.0% | **62.17% ± 0.289** | 95.5% | 92.0% | 94.0% | 9 | 62.0% |
| `qwen3:32b` | 59.0% | 59.0% | 59.0% | **59.00% ± 0.000** | 98.0% | 98.0% | 98.0% | 4 | 59.0% |
| `qwen3:1.7b` | 47.5% | 47.5% | 47.5% | **47.50% ± 0.000** | 94.0% | 85.0% | 88.5% | 12 | 47.5% |

- Within the same GPU VM container (`Run 2` vs `Run 3` across VRAM unloads and fresh MCP stdio spawns), all 7 models were **100.0% deterministic** (`0 / 1,400` diffs). Across separate Colab `G4` VM instances (`Run 1` vs `Run 2/3`), both Gemma-4 models stayed **100.0% bit-stable** (`0` flips), while all 5 Qwen models exhibited task-level flips (`4–12` correctness flips; `4–29` prediction diffs), proving headline SD=0.000 on `qwen3:32b`/`1.7b` can mask offsetting per-task variance.

### 2. V01, V02 & V04 Static Benchmarks on Dedicated NVIDIA L4 (24GB, `temp=0.0`, `seed=42`, `think=false`)

| Model | License | Size | V01 Acc [95% CI] | V01 Zero-Fill | V02 Exact [95% CI] | Raw JSON | Tok/s | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gemma4:12b` (Official Q4_K_M) | Apache-2.0 | 8.02 GB | **74.0%** `[64.6, 81.6]` | 0 | **93.0%** `[86.2, 96.6]` | 0.0% | 78.97 | 8,798 MiB |
| `hf.co/japan-opendata/gemma-4-12b-it-iq4_nl-gguf` *(Self-Quantized)* | Apache-2.0 | 6.72 GB | 69.0% `[59.4, 77.2]` | 0 | 91.0% `[83.8, 95.2]` | 99.0% | 34.38 | 7,312 MiB |
| `qwen3:32b` | Apache-2.0 | 20.20 GB | 61.0% `[51.2, 70.0]` | 0 | 92.0% `[85.0, 95.9]` | 3.5% | 12.69 | 20,340 MiB |
| `qwen3:14b` | Apache-2.0 | 9.28 GB | 67.0% `[57.3, 75.4]` | 0 | 81.0% `[72.2, 87.5]` | **100.0%** | 28.11 | 9,466 MiB |
| `phi4:latest` | MIT | 9.05 GB | 57.0% `[47.2, 66.3]` | 0 | 59.0% `[49.2, 68.1]` | 0.0% | 28.00 | 9,544 MiB |
| `qwen3:8b` | Apache-2.0 | 5.23 GB | 51.0% `[41.4, 60.6]` | 0 | 64.0% `[54.2, 72.7]` | 97.5% | 49.07 | 5,582 MiB |
| `qwen2.5:7b` | Apache-2.0 | 4.68 GB | 32.0% `[23.7, 41.7]` | 0 | 65.0% `[55.2, 73.6]` | **100.0%** | 55.44 | 4,776 MiB |
| `qwen3:1.7b` | Apache-2.0 | 1.36 GB | 25.0% `[17.6, 34.3]` | 1 | 37.0% `[28.2, 46.8]` | 92.0% | 164.91 | 1,880 MiB |
| `qwen2.5-coder:1.5b` | Apache-2.0 | 0.99 GB | 10.0% `[5.5, 17.4]` | 5 *(+4 in V02)* | 27.0% `[19.3, 36.4]` | 26.0% | **194.27** | 1,352 MiB |

*(Note: `gemma3:1b`, `gemma2:2b`, and `gemma3:12b` were intentionally excluded after automated manifest inspection detected `Gemma Terms of Use` rather than an OSI-approved license.)*

### 3. Static Statistical Testing (McNemar Exact) & Documented Failures
- **Official `gemma4:12b` vs. Self-Quantized `IQ4_NL`**: No statistically significant accuracy difference across V01 (`p = 0.3018`), V02 (`p = 0.6250`), or combined 200 items (`83.5%` vs `80.0%`, `p = 0.1671`), while `IQ4_NL` reduces peak VRAM by **1,486 MiB (-16.9%)** (`8,798 → 7,312 MiB`) and raises strict raw JSON compliance from `0.0% → 99.0%`, at the cost of slower decoding (`78.97 → 34.38 tok/s`) and concrete errors (`4,200百万円 → 420,000,000`, `令和8年度 → 2036`, `R42205 → "042205"`).
- **Statistically Significant Separations**: On V02 (`n=100`), `gemma4:12b` (93.0%) outperforms `qwen3:14b` (81.0%, `p = 0.00183`). On V01 (`n=100`, `think=false`), `gemma4:12b` (74.0%) outperforms `qwen3:32b` (61.0%, `p = 0.01916`) due to 1-pass arithmetic/table errors in `qwen3:32b`.
- **0/54 Failure on Malformed Corporate Number Traps (`V02_C2_17`–`20`, `24`–`25`)**: Every model (0/6 each) failed to reject 12-digit or 14-digit corporate numbers as `null`; `IQ4_NL` and `qwen3:32b` even truncated 14-digit inputs into 13-digit strings. Deterministic regex/check-digit validation remains mandatory.
- **V03 Data Quality Proof (25,565 Land Price Points)**: Naive `0`-filling under 15% MCAR missingness degraded every metric (`MedAPE 27.30%`, `MAE 118,787 JPY/m²`) relative to native `NaN` handling (`27.13%`), while a 5% `m²`/`tsubo` unit mix inflated mean signed bias from `+8.32% → +14.89%`. Spatial/duplicate/target leakage inflated apparent scores by `4.5` to `25.1` percentage points.

---

## License & Citation

- **Datasets & Benchmark Logs**: `CC BY 4.0` (Japan Open Data Lab), subject to upstream Japanese public open data source terms.
- **Evaluation & Audit Scripts**: `Apache License 2.0`.
- **Public Web Report (Japanese)**: https://jpopendata.jp/ai-benchmarks/
- **GitHub Repository**: https://github.com/japan-opendata-lab/detamachi-ai-open-benchmarks
- **Hugging Face Dataset**: https://huggingface.co/datasets/japan-opendata/detamachi-ai-open-benchmarks

```bibtex
@dataset{japan_opendata_lab_2026_detamachi_ai_benchmarks,
  title   = {Detamachi AI Open Benchmarks Suite v1.3},
  author  = {Japan Open Data Lab},
  year    = {2026},
  url     = {https://jpopendata.jp/ai-benchmarks/},
  license = {CC-BY-4.0}
}
```
