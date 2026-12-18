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
pretty_name: Detamachi AI Open Benchmarks Suite v4.0
---

# Detamachi AI Open Benchmarks Suite v4.0 (V01–V09: Static + Live MCP + Causal Ablation + Dual-MCP + Kami-Excel + e-Gov Law Long-Context / Full 18 Models incl. NII LLM-jp-4.1)

A reproducible **primary empirical benchmark suite** evaluating **100% OSI-approved open-weight LLMs (`Apache-2.0 × 16`, `MIT × 2`; US / CN / FR / JP, 1.5B–33B including self-quantized IQ4_NL and NII LLM-jp-4.1)** and **LightGBM data-quality sensitivity** across authentic Japanese public statistics, messy administrative text, official land appraisal records, **Before/After live MCP tool integration (`municipality-screener-mcp`)**, **3-run repeatability**, **V07 causal ablations**, **V06 Dual-MCP corporate number check-digit + municipal lookup**, **V08 Japanese "Kami-Excel" & statistical symbol structuring**, and **V09 e-Gov Law API v2 long-context reasoning**—with **zero reliance on commercial cloud LLMs** and full statistical testing (Wilson 95% CIs and McNemar exact tests).

*(Execution & Runtime Disclosure: Base 9–15 models were measured via Ollama `0.40.22`/`0.40.23` at `think=false` on dedicated Colab `L4`, `G4 RTX PRO 6000 Blackwell`, `A100-40GB`, and `A100-80GB`. The 3 NII thinking models—[`llm-jp-4.1-8b-thinking-gguf`](https://huggingface.co/llm-jp/llm-jp-4.1-8b-thinking-gguf), [`llm-jp-4.1-32b-a3b-thinking-gguf`](https://huggingface.co/llm-jp/llm-jp-4.1-32b-a3b-thinking-gguf), and [`llm-jp-4.1-33b-thinking-gguf`](https://huggingface.co/llm-jp/llm-jp-4.1-33b-thinking-gguf), official `Q4_K_M`, `Apache-2.0`—were evaluated on dedicated Colab `NVIDIA A100-SXM4-80GB` using official [`ggml-org/llama.cpp b13404`](https://github.com/ggml-org/llama.cpp) (`--jinja -c 24576`, `max_tokens=3072`, `reasoning_effort=default(medium)`, `temp=0.0`, `seed=42`) because upstream Ollama lacks Harmony parser fixes ([`ollama/ollama#18728`](https://github.com/ollama/ollama/issues/18728), [`#19440`](https://github.com/ollama/ollama/issues/19440)). Because `LLM-jp-4.1` models use thinking tokens natively, accuracy comes with higher wall time [`33b`: `25.12s` on V05 After, `26.12s` on V06 After, `14.06s` on V09 vs. `gemma4:12b` `1.10s`/`3.99s`], comparable to `V07A` `qwen3:32b think=true` [`33.51s`].)*

> **Attribution & Non-Affiliation Notice**:
> - **Primary Empirical Data & Test Design (`CC BY 4.0`)**: The benchmark task definitions (`880` unique tasks: 100 V01 + 100 V02 + 200 V05 + 200 V06 + 160 V08 + 120 V09), evaluation protocol, and all **30,685 audited evaluation rows** (**25,240 unique LLM inferences**: 1,800 static + 7,200 V05 MCP + 5,200 extra repeatability runs + 800 new V07 counterfactual runs + 10,240 Phase 2B runs, plus 1,000 shared V07 baseline rows, 1,800 V04 telemetry rows, and 45 LightGBM fold metrics) were independently designed and measured by **Japan Open Data Lab (detamachi / https://jpopendata.jp/)**.
> - **Upstream Public Data Sources (Original Terms Apply)**: Input facts and statistics derive from official Japanese public open data compiled by Japan Open Data Lab (*SSDSE-A*, *2025 Population Census*, *Municipal Taxation Survey*, *Local Fiscal Indicators FY2024*, *Furusato Nozei Survey FY2025*, *Economic Census 2021*, *Medical Facilities Survey*, *School Basic Survey*, Digital Agency *Address Base Registry* & *e-Gov Law API v2* [public domain under Copyright Act Art. 13], NTA / METI *gBizINFO*, MLIT *Official Land Price Survey 2026* / *Real Estate Transactions* / *Michi-no-eki*, NPA *Traffic Accidents 2023*, and Project PLATEAU). Where upstream terms differ, **original source terms take priority**.
> - **Independent Research Project**: Japan Open Data Lab (detamachi) is an independent open-data research initiative and is **not** affiliated with or endorsed by the Japanese government or any ministry/municipality.

---

## Included Series (V01–V09)

| Series | Focus | Records | Files |
|---|---|---:|---|
| **V01** (`v01_jp_public_factuality`) | Japanese 5-digit JIS code zero-preservation, table-grounded arithmetic, explicit `null` / out-of-range / fake-entity abstention traps, population scale bins | **100** questions × 9 models = **900** | `datasets/v01_jp_public_factuality/`, `results/v01_factuality/` |
| **V02** (`v02_jp_dirty_data_cleaning`) | Full-width / half-width address & postal normalization, corporate entity & 13-digit `corporate_number` validation (including 6 malformed traps), Japanese era (*Wareki*) / units (up to 兆) / statistical missing symbols, 3-row header SSDSE CSV extraction | **100** tasks × 9 models = **900** | `datasets/v02_jp_dirty_data_cleaning/`, `results/v02_dirty_data_cleaning/` |
| **V03** (`v03_data_quality_ml`) | Impact of 15% naive zero-filling, 5% m²/tsubo unit mixing, duplicate leaks, spatial GroupKFold leakage, target leakage, and dirty category strings on LightGBM across 25,565 MLIT land price points | 9 scenarios × 5 folds = **45** | `datasets/v03_data_quality_ml_impact/`, `results/v03_data_quality_ml/` |
| **V04** (`v04_local_gpu_limits`) | Dedicated NVIDIA L4 (23,034 MiB, 100% GPU offload, Ollama 0.40.22) latency, tokens/sec, peak VRAM, and strict raw JSON compliance across 9 base models | V01+V02 = **1,800** | `results/v04_local_gpu_limits/` |
| **V05** (`v05_mcp_before_after`) | Paired **Before vs. After** evaluation connected to live `municipality-screener-mcp` (1,741 municipalities × 50 indicators) across **18 multinational OSI models**, plus **13-model × 3-run repeatability** | **7,200** B/A + **7,800** 3-run rep | `datasets/v05_mcp_municipality_screener/`, `results/v05_mcp_before_after/` |
| **V06** (`v06_multihop_corp_mcp`) | Multi-hop **Before vs. After** across two simultaneous stdio MCP servers (13-digit NTA Modulus-9 check-digit / public 224-corp registry + `municipality-screener-mcp`) *(8 L4 + 2× 32B + 3× LLM-jp-4.1 A100-80GB)* | **200** tasks × 13 models × 2 = **5,200** | `datasets/v06_multihop_corp_mcp/`, `results/v06_multihop_corp_mcp/` |
| **V07** (`v07_causal_ablation`) | Counterfactual causal ablations: **V07A** Qwen3 `think=false` vs `think=true` (`8b/14b/32b`) and **V07B** porting official `RENDERER/PARSER gemma4` onto self-quantized `IQ4_NL` | **1,200** V07A + **600** V07B | `results/v07_causal_ablation/` |
| **V08** (`v08_kami_excel_structuring`) | Japanese statistical formatting & "Kami-Excel" traps: statistical missing symbols (`－`/`…`/`x`) vs real `0`, `▲`/`△` negative signs & scale units, *Wareki* eras, merged hierarchical headers *(13 L4 + 5× A100-80GB)* | **160** tasks × 18 models = **2,880** | `datasets/v08_kami_excel_structuring/`, `results/v08_kami_excel_structuring/` |
| **V09** (`v09_egov_law_longctx`) | e-Gov Law API v2 long-context reasoning (`Short ~2.5k / Medium ~8.5k / Long ~18.5k chars` × `head/middle/tail` placement) testing provisos, statutory numbers, cross-references (L3), and absent-rule abstention *(13 L4 + 5× A100-80GB)* | **120** tasks × 18 models = **2,160** | `datasets/v09_egov_law_longctx/`, `results/v09_egov_law_longctx/` |

---

## Key Empirical Findings (Both Wins and Failures Disclosed)

### 1. V05 Live MCP Before / After (18 Multinational OSI Models, `temp=0.0`, `seed=42`)

*(Measured at 100% GPU offload on NVIDIA RTX PRO 6000 Blackwell [base 9], A100-SXM4-40GB [6 expansion], and A100-SXM4-80GB via `llama.cpp b13404` [3 NII LLM-jp-4.1 thinking models].)*

| Model | License | Before [95% CI] | After (MCP) [95% CI] | Delta (McNemar p) | Known Facts (n=150) | Traps (n=50) | Tool Calls / Schema Errs |
|---|---|---:|---:|---|---:|---:|---|
| `hf.co/llm-jp/llm-jp-4.1-33b-thinking-gguf:Q4_K_M` *(Thinking)* | Apache-2.0 | 28.0% `[22.2, 34.6]` | **99.0%** `[96.4, 99.7]` | **+71.0 pp** (`p < 1e-6`) | 4.0% → **98.7%** | **100.0% → 100.0%** | **100%** / 20 |
| `gemma4:12b` (Official Q4_K_M) | Apache-2.0 | 38.5% `[32.0, 45.4]` | **95.0%** `[91.0, 97.3]` | **+56.5 pp** (`p < 1e-6`) | 20.0% → 95.3% | 94.0% → 94.0% | 100% / 60 |
| `gpt-oss:20b` | Apache-2.0 | 26.0% `[20.4, 32.5]` | **90.0%** `[85.1, 93.4]` | **+64.0 pp** (`p < 1e-6`) | 1.3% → 91.3% | **100.0%** → 86.0% | 100% / 82 |
| `qwen3:8b` | Apache-2.0 | 38.5% `[32.0, 45.4]` | **88.0%** `[82.8, 91.8]` | **+49.5 pp** (`p < 1e-6`) | 20.0% → 88.7% | 94.0% → 86.0% | 100% / 133 |
| `granite4:32b-a9b-h` | Apache-2.0 | **40.0%** `[33.5, 46.9]` | **86.5%** `[81.1, 90.6]` | **+46.5 pp** (`p < 1e-6`) | 21.3% → 83.3% | 96.0% → 96.0% | 99.0% / 109 |
| `hf.co/japan-opendata/gemma-4-12b-it-iq4_nl-gguf` *(Self-Quantized)* | Apache-2.0 | 35.5% `[29.2, 42.4]` | **72.0%** `[65.4, 77.8]` | **+36.5 pp** (`p < 1e-6`) | 16.0% → 72.0% | 94.0% → 72.0% | 100% / 196 |
| `hf.co/llm-jp/llm-jp-4.1-32b-a3b-thinking-gguf:Q4_K_M` *(MoE / Thinking)* | Apache-2.0 | 27.5% `[21.8, 34.1]` | 67.5% `[60.7, 73.6]` | +40.0 pp (`p < 1e-6`) | 3.3% → 61.3% | **100.0%** → 86.0% | 87.0% / 16 |
| `qwen3:14b` | Apache-2.0 | 38.0% `[31.6, 44.9]` | 64.5% `[57.7, 70.8]` | +26.5 pp (`p < 1e-6`) | **22.7%** → 56.7% | 84.0% → 88.0% | 99.5% / 96 |
| `qwen2.5:7b` | Apache-2.0 | 39.5% `[33.0, 46.4]` | 62.5% `[55.6, 68.9]` | +23.0 pp (`p = 1e-6`) | 19.3% → 53.3% | **100.0%** → 90.0% | 98.0% / 189 |
| `qwen3:32b` | Apache-2.0 | 35.5% `[29.2, 42.4]` | 59.0% `[52.1, 65.6]` | +23.5 pp (`p < 1e-6`) | 22.0% → 47.3% | 76.0% → 94.0% | 99.0% / 113 |
| `qwen3:1.7b` | Apache-2.0 | 32.5% `[26.4, 39.3]` | 47.5% `[40.7, 54.4]` | +15.0 pp (`p = 0.00122`) | 14.7% → 38.7% | 86.0% → 74.0% | 85.5% / 66 |
| `mistral-small3.2:24b` | Apache-2.0 | **40.0%** `[33.5, 46.9]` | 42.5% `[35.9, 49.4]` | +2.5 pp (`p = 0.6718`) | **22.7%** → 32.0% | 92.0% → 74.0% | 92.5% / 93 |
| `qwen2.5-coder:1.5b` | Apache-2.0 | 11.0% `[7.4, 16.1]` | 20.0% `[15.1, 26.1]` | +9.0 pp (`p = 4e-5`) | 11.3% → 12.0% | 10.0% → 44.0% | **0.0%** *(never invoked)* |
| `hf.co/llm-jp/llm-jp-4.1-8b-thinking-gguf:Q4_K_M` *(Thinking)* | Apache-2.0 | 29.0% `[23.2, 35.6]` | **11.5%** `[7.8, 16.7]` | **-17.5 pp** (`p = 8e-6`) | 5.3% → 9.3% | **100.0%** → 18.0% | **13.5%** / 2 |
| `deepseek-r1:8b-0528-qwen3-q4_K_M` | MIT | 21.5% `[16.4, 27.7]` | 3.0% `[1.4, 6.4]` | **-18.5 pp** (`p < 1e-6`) | 0.0% → 0.0% | 86.0% → 12.0% | **0.0%** *(never invoked)* |
| `phi4:latest` | MIT | 28.5% `[22.7, 35.1]` | **0.0%** `[0.0, 1.9]` | **-28.5 pp** *(unsupported)* | 5.3% → 0.0% | 98.0% → 0.0% | Unsupported (`HTTP 400`) |
| `olmo2:13b` | Apache-2.0 | 32.5% `[26.4, 39.3]` | **0.0%** `[0.0, 1.9]` | **-32.5 pp** *(unsupported)* | 15.3% → 0.0% | 84.0% → 0.0% | Unsupported (`HTTP 400`) |
| `hf.co/mmnga/llm-jp-3.1-13b-instruct4-gguf:Q4_K_M` | Apache-2.0 | 32.5% `[26.4, 39.3]` | **0.0%** `[0.0, 1.9]` | **-32.5 pp** *(unsupported)* | 18.7% → 0.0% | 74.0% → 0.0% | Unsupported (`HTTP 400`) |

- **Empirical Takeaway on MCP Grounding & Failure Modes**: `llm-jp-4.1-33b-thinking` reached **99.0%** overall (**+71.0 pp**, `10W / 2L` vs `gemma4:12b` 95.0%, McNemar `p = 0.03857`), jumping from `llm-jp-3.1-13b`'s `0.0%` (`198W / 0L`, `p < 1e-6`), albeit at `25.12s` mean latency vs `gemma4:12b`'s `1.10s`. Conversely, MoE `llm-jp-4.1-32b-a3b` dropped to `67.5%` (`64L / 1W` vs `33b`, `p < 1e-6`) due to `20` `HTTP 400` context-overflow errors (`32.6K–228.8K` tokens > `24,576` from unfiltered `V05_T3` queries) and `36` `json_parse_error`s + `1` HTTP 500, while `llm-jp-4.1-8b-thinking` collapsed to **11.5%** (`169` `missing_answer_key` from emitting tool JSON in final text + `6` `peg-native format` HTTP 500s). Other failure patterns: `mistral-small3.2:24b` (`+2.5 pp, p = 0.6718`), `deepseek-r1:8b-0528-qwen3` / `qwen2.5-coder:1.5b` (`0.0%` tool invocation), and `phi4`/`olmo2`/`llm-jp-3.1` (`HTTP 400` tools unsupported).

#### 3-Run Identical-Condition Repeatability (`temp=0.0`, `seed=42`, 13 Tool-Capable Models = 7,800 Evals)

| Model | Run 1 | Run 2 | Run 3 | Mean ± SD | 3/3 Exact Correct | 3/3 Exact Pred | 3/3 Exact Tools | Flips | Majority (2/3) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hf.co/llm-jp/llm-jp-4.1-33b-thinking-gguf:Q4_K_M` *(A100-80GB)* | 99.0% | 99.0% | 99.0% | **99.00% ± 0.000** | **100.0%** | **100.0%** | **100.0%** | **0** | 99.0% |
| `gemma4:12b` (Official) | 95.0% | 95.0% | 95.0% | **95.00% ± 0.000** | **100.0%** | **100.0%** | **100.0%** | **0** | 95.0% |
| `gpt-oss:20b` | 90.0% | 90.0% | 90.0% | **90.00% ± 0.000** | **100.0%** | **100.0%** | **100.0%** | **0** | 90.0% |
| `qwen3:8b` | 88.0% | 89.5% | 89.5% | **89.00% ± 0.866** | 97.5% | 95.0% | 96.5% | 5 | 89.5% |
| `granite4:32b-a9b-h` | 86.5% | 86.5% | 86.5% | **86.50% ± 0.000** | **100.0%** | **100.0%** | **100.0%** | **0** | 86.5% |
| `hf.co/japan-opendata/gemma-4-12b-it-iq4_nl-gguf` *(Self)* | 72.0% | 72.0% | 72.0% | **72.00% ± 0.000** | **100.0%** | **100.0%** | **100.0%** | **0** | 72.0% |
| `hf.co/llm-jp/llm-jp-4.1-32b-a3b-thinking-gguf:Q4_K_M` *(A100-80GB)* | 67.5% | 67.5% | 67.5% | **67.50% ± 0.000** | **100.0%** | **100.0%** | **100.0%** | **0** | 67.5% |
| `qwen3:14b` | 64.5% | 63.0% | 63.0% | **63.50% ± 0.866** | 97.5% | 97.0% | 98.0% | 5 | 63.0% |
| `qwen2.5:7b` | 62.5% | 62.0% | 62.0% | **62.17% ± 0.289** | 95.5% | 92.0% | 94.0% | 9 | 62.0% |
| `qwen3:32b` | 59.0% | 59.0% | 59.0% | **59.00% ± 0.000** | 98.0% | 98.0% | 98.0% | 4 | 59.0% |
| `qwen3:1.7b` | 47.5% | 47.5% | 47.5% | **47.50% ± 0.000** | 94.0% | 85.0% | 88.5% | 12 | 47.5% |
| `mistral-small3.2:24b` | 42.5% | 45.5% | 45.5% | **44.50% ± 1.732** | 93.0% | 86.0% | 87.0% | **14** | 45.5% |
| `hf.co/llm-jp/llm-jp-4.1-8b-thinking-gguf:Q4_K_M` *(A100-80GB)* | 11.5% | 11.5% | 11.5% | **11.50% ± 0.000** | **100.0%** | **100.0%** | **100.0%** | **0** | 11.5% |

- Within the same GPU VM (`Run 2` vs `Run 3`), all 13 models were **100.0% identical** (`0 / 2,600` diffs). All 3 `LLM-jp-4.1` models recorded **0 flips (`100.0%` 3/3 match)** across server restarts, alongside the 4 bit-stable Ollama models (`gemma4:12b`, `gpt-oss:20b`, `granite4:32b-a9b-h`, self `IQ4_NL`), while `mistral-small3.2:24b` (`14` flips / `28` diff rows) and all 5 Qwen models accounted for all `49` flips / `94` diff rows.

### 2.2 V07 Counterfactual Causal Ablations (`1,200` V07A + `600` V07B Rows)

- **V07A (Qwen3 `think=false` vs `think=true`, A100-40GB)**: Enabling `think=true` (`num_predict=2048`) eliminated premature schema-error abstentions (`abstained_on_valid_task` dropped from `76 → 11` on `qwen3:32b` and `55 → 17` on `14b`):
  - `qwen3:32b`: **59.0% → 89.0%** (`+30.0 pp`, 70 wins / 10 losses, `p < 1e-6`), T2 compare `16% → 88%`, wall time `1.61s → 33.51s` (~21× slower).
  - `qwen3:14b`: **64.5% → 82.5%** (`+18.0 pp`, 53 wins / 17 losses, `p = 0.000019`), T2 compare `22% → 88%`, wall time `0.98s → 19.70s` (~20× slower).
  - `qwen3:8b`: `88.0% → 90.0%` (`+2.0 pp`, 18 wins / 14 losses, `p = 0.5966`, non-significant; `json_parse_error` rose `0 → 17`).
- **V07B (Porting Official `RENDERER/PARSER gemma4` onto Self-Quantized `IQ4_NL`, A100-40GB)**:
  - Official `gemma4:12b` (`Q4_K_M`): **95.0%** (`60` schema errs, `100.0%` valid JSON).
  - Self `IQ4_NL` (HF raw GGUF): **72.0%** (`196` schema errs, `92.0%` valid JSON).
  - Self `IQ4_NL` + Official `RENDERER/PARSER gemma4` (`detamachi-iq4nl-official-tmpl`): **71.5%** (`-0.5 pp`, 24 wins / 25 losses, `p = 1.0`). While schema errors dropped (`196 → 125`) and T2 improved (`32% → 48%`), runtime `api_error` rose (`4 → 26`) and T3 fell (`84% → 64%`), isolating IQ4_NL weight quantization—not Modelfile templating—as the root cause of the `-23 pp` MCP gap.

### 3. V01, V02 & V04 Static Benchmarks on Dedicated NVIDIA L4 (24GB, `temp=0.0`, `seed=42`, `think=false`)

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

### 4. Phase 2B Suites: V06 Dual-MCP, V08 Kami-Excel & V09 e-Gov Law Long-Context (Full 18 Models / 10,240 Rows / `100%` GPU Offload)

*(13 models measured on NVIDIA L4 `23,034 MiB`, Ollama `0.40.22`; `granite4:32b-a9b-h` and `qwen3:32b` on `A100-SXM4-80GB`, Ollama `0.40.23`; 3 NII `LLM-jp-4.1` thinking models on `A100-SXM4-80GB`, `llama.cpp b13404`. Zero deferred models.)*

- **V06 Dual-MCP (`5,200` rows, all `13` tool-capable models)**:
  - **#1 `llm-jp-4.1-33b-thinking`**: **99.5%** `[97.2, 99.9]` (`+49.5 pp`, `100.0%` C1/C2 facts & C3 check-digit traps, `98.0%` C4 null traps, `0` schema errors; McNemar vs `gemma4:12b` `1W/0L, p = 1.0`; `26.12s` mean wall sec).
  - **Tied #2 at 99.0%** `[96.4, 99.7]` (`+49.0 pp`): `gemma4:12b`, `gpt-oss:20b`, and self-quantized `IQ4_NL` (`p = 1.0` vs official `gemma4`, `0` schema errs), followed by `qwen3:8b` (`97.5%`), `qwen3:14b` (`97.0%`), `qwen3:32b` (`96.5%`), `qwen2.5:7b` (`94.5%`), and `granite4:32b-a9b-h` (`93.0%`, `13` schema errs + `1` Before cold-load timeout `120.1s`, `p = 0.00418`).
  - **Failures disclosed**: `llm-jp-4.1-32b-a3b` dropped to **77.0%** (`30` `invalid_json`, `5` `peg-native format` HTTP 500s; `45L / 0W` vs `33b`, `p < 1e-6`), `llm-jp-4.1-8b` hit **60.0%** (`59` `missing_answer_key`, `1` tool-arg HTTP 500), `qwen3:1.7b` reached `59.0%` (`271` schema errs), and `mistral-small3.2:24b` collapsed **50.0% → 13.0%** (`0%` 2nd-server calls, `147` `invalid_json`).
- **V08 Kami-Excel & Statistical Symbols (`2,880` rows, all `18` models)**:
  - **NII LLM-jp-4.1 swept Top 3 (all `100.0%` K3 Wareki, `0%` zero-fill, `100%` strict raw JSON)**: #1 `llm-jp-4.1-33b-thinking` **100.0%** `[97.7, 100.0]` (`160/160`, `p = 0.5` vs `gemma4:12b`, `45W/0L, p < 1e-6` vs `llm-jp-3.1-13b`), #2 `llm-jp-4.1-32b-a3b-thinking` **99.38%**, #3 tie `llm-jp-4.1-8b-thinking` (`5.50GB`, `1.85s`) & official `gemma4:12b` **98.75%**, ahead of tied `IQ4_NL` & `gpt-oss:20b` **95.62%**, tied `qwen3:32b` & `qwen3:14b` **94.38%**, `phi4:latest` `93.12%`, `mistral-small3.2:24b` `90.62%`, and `llm-jp-3.1-13b` `71.88%`.
  - Statistical symbol zero-fill hallucinations (`－`/`…`/`x` → `0`): `0.0%` across `>=7B` models except `olmo2:13b` (`10.0%`), vs **53.3%** (`16/30`) on `qwen3:1.7b` and **26.7%** (`8/30`) on `qwen2.5-coder:1.5b`. `deepseek-r1:8b-0528-qwen3` hit thinking truncation (`98` `invalid_json`, `37.50%`).
- **V09 e-Gov Law API v2 Long-Context (`2,160` rows, all `18` models, 6 public-domain statutes)**:
  - **NII LLM-jp-4.1 swept Top 3**: #1 `llm-jp-4.1-33b-thinking` **94.17%** `[88.5, 97.2]` (`Short 90.0% / Med 100.0% / Long 92.5%`, **+2.5 pp** Long−Short, **86.7% L3 cross-references**; `20W / 4L`, `p = 0.001544` vs `gemma4:12b`; `97W / 1L, p < 1e-6` vs `llm-jp-3.1-13b`), #2 `llm-jp-4.1-8b-thinking` **85.83%** (`S 90.0% / L 80.0%`), #3 `llm-jp-4.1-32b-a3b-thinking` **82.50%** (`1` `peg-native format` HTTP 500, `18L / 4W, p = 0.00434` vs `33b`), followed by `IQ4_NL` **81.67%**, official `gemma4:12b` **80.83%** (`0.0 pp` degradation), `gpt-oss:20b` `78.33%`, `qwen3:32b` `75.00%`.
  - Context limits & long-context collapse: Despite claiming a 1M context window, `granite4:32b-a9b-h` dropped **72.5% → 35.0%** (`-37.5 pp`, `p = 0.000729`, `56.67%` overall), `olmo2:13b` (`24.17%`) and `llm-jp-3.1-13b` (`14.17%`, `0.0%` Med/Long) truncated `79/120` prompts at `4,096` ctx, and `phi4:latest` (`16,384` ctx, `0` truncations) dropped `72.5% → 17.5%` (`-55.0 pp`, `p = 0.000010`).

---

## Evaluated Model Distribution Sources (`LLM-jp-4.1` Addition)

- [`llm-jp/llm-jp-4.1-8b-thinking-gguf`](https://huggingface.co/llm-jp/llm-jp-4.1-8b-thinking-gguf) (`Apache-2.0`)
- [`llm-jp/llm-jp-4.1-32b-a3b-thinking-gguf`](https://huggingface.co/llm-jp/llm-jp-4.1-32b-a3b-thinking-gguf) (`Apache-2.0`)
- [`llm-jp/llm-jp-4.1-33b-thinking-gguf`](https://huggingface.co/llm-jp/llm-jp-4.1-33b-thinking-gguf) (`Apache-2.0`)
- Inference runtime: [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`b13404`)

---

## License & Citation

- **Datasets & Benchmark Logs**: `CC BY 4.0` (Japan Open Data Lab), subject to upstream Japanese public open data source terms (e-Gov statutes: Copyright Act Art. 13 public domain).
- **Evaluation & Audit Scripts**: `Apache License 2.0`.
- **Public Web Report (Japanese)**: https://jpopendata.jp/ai-benchmarks/ (also `/v06/`, `/v07/`, `/v08/`, `/v09/`)
- **GitHub Repository**: https://github.com/japan-opendata-lab/detamachi-ai-open-benchmarks
- **Hugging Face Dataset**: https://huggingface.co/datasets/japan-opendata/detamachi-ai-open-benchmarks

```bibtex
@dataset{japan_opendata_lab_2026_detamachi_ai_benchmarks,
  title   = {Detamachi AI Open Benchmarks Suite v4.0 (V01-V09: Static + Live MCP + Causal Ablation + Dual-MCP + Kami-Excel + e-Gov Law Long-Context / Full 18 Models incl. NII LLM-jp-4.1)},
  author  = {Japan Open Data Lab},
  year    = {2026},
  url     = {https://jpopendata.jp/ai-benchmarks/},
  license = {CC-BY-4.0}
}
```
