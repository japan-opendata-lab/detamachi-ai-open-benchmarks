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
pretty_name: Detamachi AI Open Benchmarks Suite v4.3
---

# Detamachi AI Open Benchmarks Suite v4.3 (V01–V09: Static + Live MCP + Causal Ablation + Dual-MCP + Kami-Excel + e-Gov Law Long-Context / Full 27 Models incl. NII LLM-jp-4.1, Tokyo Tech Swallow, ELYZA-Thinking-1.0, CyberAgent CAT-8B & SB Intuitions Sarashina2.2-3B)

A reproducible **primary empirical benchmark suite** evaluating **100% OSI-approved open-weight LLMs (`Apache-2.0 × 24`, `MIT × 3`; US / CN / FR / JP, 1.5B–33B including self-quantized IQ4_NL, NII LLM-jp-4.1, Tokyo Tech Swallow, ELYZA-Thinking-1.0, CyberAgent CAT-8B, and SB Intuitions Sarashina2.2-3B)** and **LightGBM data-quality sensitivity** across authentic Japanese public statistics, messy administrative text, official land appraisal records, **Before/After live MCP tool integration (`municipality-screener-mcp`)**, **3-run repeatability**, **V07 causal ablations**, **V06 Dual-MCP corporate number check-digit + municipal lookup**, **V08 Japanese "Kami-Excel" & statistical symbol structuring**, and **V09 e-Gov Law API v2 long-context reasoning**—with **zero reliance on commercial cloud LLMs** and full statistical testing (Wilson 95% CIs and McNemar exact tests).

*(Execution & Runtime Disclosure: Base 9–15 models were measured via Ollama `0.40.22`/`0.40.23` at `think=false` on dedicated Colab `L4`, `G4 RTX PRO 6000 Blackwell`, `A100-40GB`, and `A100-80GB`. The 3 NII thinking models—[`llm-jp-4.1-8b-thinking-gguf`](https://huggingface.co/llm-jp/llm-jp-4.1-8b-thinking-gguf), [`llm-jp-4.1-32b-a3b-thinking-gguf`](https://huggingface.co/llm-jp/llm-jp-4.1-32b-a3b-thinking-gguf), and [`llm-jp-4.1-33b-thinking-gguf`](https://huggingface.co/llm-jp/llm-jp-4.1-33b-thinking-gguf), official `Q4_K_M`, `Apache-2.0`—were evaluated on dedicated Colab `NVIDIA A100-SXM4-80GB` using official [`ggml-org/llama.cpp b13404`](https://github.com/ggml-org/llama.cpp) (`--jinja -c 24576`, `max_tokens=3072`, `reasoning_effort=default(medium)`, `temp=0.0`, `seed=42`). In v4.1, 3 Tokyo Tech Swallow models—[`Qwen3-Swallow-32B-RL-v0.2-AWQ-INT4`](https://huggingface.co/tokyotech-llm/Qwen3-Swallow-32B-RL-v0.2-AWQ-INT4) (`19.33 GB`), [`GPT-OSS-Swallow-20B-RL-v0.1-MXFP4`](https://huggingface.co/tokyotech-llm/GPT-OSS-Swallow-20B-RL-v0.1-MXFP4) (`13.76 GB`), and [`Qwen3-Swallow-8B-RL-v0.2-AWQ-INT4`](https://huggingface.co/tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2-AWQ-INT4) (`6.10 GB`), all `Apache-2.0`—were evaluated on `A100-80GB` using [`vllm-project/vllm 0.29.0`](https://github.com/vllm-project/vllm) (`--concurrency 8`, `--max-model-len 24576`, `--gpu-memory-utilization 0.90`, `--no-enable-prefix-caching`, standard `hermes`/`openai` parsers without custom rescue heuristics). In v4.2, 3 ELYZA-Thinking-1.0 models—[`ELYZA-Thinking-1.0-llm-jp-4-33b`](https://huggingface.co/elyza/ELYZA-Thinking-1.0-llm-jp-4-33b) (`66.44 GB`, `BF16`, `conc=4`), [`ELYZA-Thinking-1.0-llm-jp-4-32b-a3b`](https://huggingface.co/elyza/ELYZA-Thinking-1.0-llm-jp-4-32b-a3b) (`64.28 GB`, `BF16`, MoE, `conc=8`, official `--moe-backend triton`), and [`ELYZA-Thinking-1.0-Qwen-32B`](https://huggingface.co/elyza/ELYZA-Thinking-1.0-Qwen-32B) (`65.53 GB`, `BF16`, `conc=4`, `--reasoning-parser deepseek_r1`), all `Apache-2.0`—were evaluated on dedicated Colab `G4` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `97,887 MiB`) via [`vllm 0.30.0`](https://github.com/vllm-project/vllm) using only official HF plugins (`vllm_plugins`). In v4.3 (Wave 3), 3 lightweight domestic models—[`cyberagent/CAT-Thinking-8B`](https://huggingface.co/cyberagent/CAT-Thinking-8B) (`16.38 GB`, `BF16`, `Apache-2.0`, `hermes`+`qwen3`), [`cyberagent/CAT-Paws-8B`](https://huggingface.co/cyberagent/CAT-Paws-8B) (`16.38 GB`, `BF16`, `Apache-2.0`, `hermes`+`qwen3`), and [`sbintuitions/sarashina2.2-3b-instruct-v0.1`](https://huggingface.co/sbintuitions/sarashina2.2-3b-instruct-v0.1) (`6.71 GB`, `BF16`, `MIT`, `native_ctx=8192`)—were evaluated on dedicated Colab `A100-SXM4-40GB` (`40,960 MiB`) via `vllm 0.29.0` (`--concurrency 8`, `sentencepiece 0.2.1` pinned for `protobuf 6.33.6` compatibility) without custom rescue parsers. Non-OSI `Llama-3-ELYZA-JP-*` (`llama3`), `ELYZA-japanese-Llama-2-*` (`llama2`), `Llama-3.1-70B-Japanese-Instruct-2407` (`llama3.1`), `calm2-7b-chat-dpo-experimental` (`cc-by-4.0`), and `pfnet/plamo-3-*` (`other`) were excluded. Precision & Compatibility Disclosure: both ELYZA and Wave 3 models ran in official unquantized **`BF16`** (12GB local GPU deployment assumes `Q4`/`AWQ` quantization), whereas NII `LLM-jp-4.1` (`Q4_K_M`) and Swallow (`AWQ-INT4`/`MXFP4`) are quantized; `CAT-Paws-8B` upstream README expects prompt-injected raw JSON tool payloads rather than `hermes` XML `<tool_call>` wrappers, yielding `tc=0%` (`0.0%` on V05/V06) under the shared OpenAI MCP harness; both `ELYZA-Thinking-1.0-Qwen-32B` and `sarashina2.2-3b-instruct-v0.1` (custom `<|tool_calls|>`/`tool_results` template incompatible with standard OpenAI tool API) have `supports_tools=False` so V05 Repeatability and V06 are recorded as non-applicable (`—`, never zero-filled), and `sarashina2.2-3b`'s 32 V09 Long prompts truly exceeding `8,192` tokens are recorded as `model_ctx_400` (`api_error: 32`) without truncation.)*

> **Attribution & Non-Affiliation Notice**:
> - **Primary Empirical Data & Test Design (`CC BY 4.0`)**: The benchmark task definitions (`880` unique tasks: 100 V01 + 100 V02 + 200 V05 + 200 V06 + 160 V08 + 120 V09), evaluation protocol, and all **43,805 audited evaluation rows** (**36,960 unique LLM inferences**: 1,800 static + 10,800 V05 MCP + 8,000 extra repeatability runs + 800 new V07 counterfactual runs + 15,560 Phase 2B runs, plus 4,000 shared V05 Run 1 repeatability rows, 1,000 shared V07 baseline rows, 1,800 V04 telemetry rows, and 45 LightGBM fold metrics; `52` SHA-256 hashes) were independently designed and measured by **Japan Open Data Lab (detamachi / https://jpopendata.jp/)**.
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
| **V05** (`v05_mcp_before_after`) | Paired **Before vs. After** evaluation connected to live `municipality-screener-mcp` (1,741 municipalities × 50 indicators) across **27 multinational OSI models**, plus **20-model × 3-run repeatability** | **10,800** B/A + **12,000** 3-run rep | `datasets/v05_mcp_municipality_screener/`, `results/v05_mcp_before_after/` |
| **V06** (`v06_multihop_corp_mcp`) | Multi-hop **Before vs. After** across two simultaneous stdio MCP servers (13-digit NTA Modulus-9 check-digit / public 224-corp registry + `municipality-screener-mcp`) *(8 L4 + 2× 32B + 3× LLM-jp-4.1 + 3× Swallow + 2× ELYZA + 2× CAT-8B)* | **200** tasks × 20 models × 2 = **8,000** | `datasets/v06_multihop_corp_mcp/`, `results/v06_multihop_corp_mcp/` |
| **V07** (`v07_causal_ablation`) | Counterfactual causal ablations: **V07A** Qwen3 `think=false` vs `think=true` (`8b/14b/32b`) and **V07B** porting official `RENDERER/PARSER gemma4` onto self-quantized `IQ4_NL` | **1,200** V07A + **600** V07B | `results/v07_causal_ablation/` |
| **V08** (`v08_kami_excel_structuring`) | Japanese statistical formatting & "Kami-Excel" traps: statistical missing symbols (`－`/`…`/`x`) vs real `0`, `▲`/`△` negative signs & scale units, *Wareki* eras, merged hierarchical headers *(13 L4 + 8× A100-80GB + 3× ELYZA G4 + 3× Wave 3 A100-40GB)* | **160** tasks × 27 models = **4,320** | `datasets/v08_kami_excel_structuring/`, `results/v08_kami_excel_structuring/` |
| **V09** (`v09_egov_law_longctx`) | e-Gov Law API v2 long-context reasoning (`Short ~2.5k / Medium ~8.5k / Long ~18.5k chars` × `head/middle/tail` placement) testing provisos, statutory numbers, cross-references (L3), and absent-rule abstention *(13 L4 + 8× A100-80GB + 3× ELYZA G4 + 3× Wave 3 A100-40GB)* | **120** tasks × 27 models = **3,240** | `datasets/v09_egov_law_longctx/`, `results/v09_egov_law_longctx/` |

---

## Key Empirical Findings (Both Wins and Failures Disclosed)

### 1. V05 Live MCP Before / After (27 Multinational OSI Models, `temp=0.0`, `seed=42`)

*(Measured at 100% GPU offload on NVIDIA RTX PRO 6000 Blackwell [base 9 & 3 ELYZA BF16 models], A100-SXM4-40GB [6 expansion & 3 Wave 3 BF16 models], and A100-SXM4-80GB via `llama.cpp b13404` [3 NII LLM-jp-4.1 models] and `vllm 0.29.0 --concurrency 8` [3 Tokyo Tech Swallow models].)*

| Model | License | Before [95% CI] | After (MCP) [95% CI] | Delta (McNemar p) | Known Facts (n=150) | Traps (n=50) | Tool Calls / Schema Errs |
|---|---|---:|---:|---|---:|---:|---|
| `hf.co/llm-jp/llm-jp-4.1-33b-thinking-gguf:Q4_K_M` *(Thinking)* | Apache-2.0 | 28.0% `[22.2, 34.6]` | **99.0%** `[96.4, 99.7]` | **+71.0 pp** (`p < 1e-6`) | 4.0% → **98.7%** | **100.0% → 100.0%** | **100%** / 20 |
| `hf.co/tokyotech-llm/Qwen3-Swallow-32B-RL-v0.2-AWQ-INT4` *(Swallow)* | Apache-2.0 | 31.5% `[25.5, 38.2]` | **97.5%** `[94.3, 98.9]` | **+66.0 pp** (`p < 1e-6`) | 18.7% → **97.3%** | 70.0% → **98.0%** | **100%** / 24 |
| `gemma4:12b` (Official Q4_K_M) | Apache-2.0 | 38.5% `[32.0, 45.4]` | **95.0%** `[91.0, 97.3]` | **+56.5 pp** (`p < 1e-6`) | 20.0% → 95.3% | 94.0% → 94.0% | 100% / 60 |
| `gpt-oss:20b` | Apache-2.0 | 26.0% `[20.4, 32.5]` | **90.0%** `[85.1, 93.4]` | **+64.0 pp** (`p < 1e-6`) | 1.3% → 91.3% | **100.0%** → 86.0% | 100% / 82 |
| `qwen3:8b` | Apache-2.0 | 38.5% `[32.0, 45.4]` | **88.0%** `[82.8, 91.8]` | **+49.5 pp** (`p < 1e-6`) | 20.0% → 88.7% | 94.0% → 86.0% | 100% / 133 |
| `granite4:32b-a9b-h` | Apache-2.0 | **40.0%** `[33.5, 46.9]` | **86.5%** `[81.1, 90.6]` | **+46.5 pp** (`p < 1e-6`) | 21.3% → 83.3% | 96.0% → 96.0% | 99.0% / 109 |
| `hf.co/elyza/ELYZA-Thinking-1.0-llm-jp-4-33b` *(ELYZA BF16)* | Apache-2.0 | 33.5% `[27.3, 40.3]` | **80.5%** `[74.5, 85.4]` | **+47.0 pp** (`p < 1e-6`) | 14.7% → 74.7% | 90.0% → **98.0%** | **100%** / 85 |
| `hf.co/japan-opendata/gemma-4-12b-it-iq4_nl-gguf` *(Self-Quantized)* | Apache-2.0 | 35.5% `[29.2, 42.4]` | **72.0%** `[65.4, 77.8]` | **+36.5 pp** (`p < 1e-6`) | 16.0% → 72.0% | 94.0% → 72.0% | 100% / 196 |
| `hf.co/llm-jp/llm-jp-4.1-32b-a3b-thinking-gguf:Q4_K_M` *(MoE / Thinking)* | Apache-2.0 | 27.5% `[21.8, 34.1]` | 67.5% `[60.7, 73.6]` | +40.0 pp (`p < 1e-6`) | 3.3% → 61.3% | **100.0%** → 86.0% | 87.0% / 16 |
| `qwen3:14b` | Apache-2.0 | 38.0% `[31.6, 44.9]` | 64.5% `[57.7, 70.8]` | +26.5 pp (`p < 1e-6`) | **22.7%** → 56.7% | 84.0% → 88.0% | 99.5% / 96 |
| `qwen2.5:7b` | Apache-2.0 | 39.5% `[33.0, 46.4]` | 62.5% `[55.6, 68.9]` | +23.0 pp (`p = 1e-6`) | 19.3% → 53.3% | **100.0%** → 90.0% | 98.0% / 189 |
| `qwen3:32b` | Apache-2.0 | 35.5% `[29.2, 42.4]` | 59.0% `[52.1, 65.6]` | +23.5 pp (`p < 1e-6`) | 22.0% → 47.3% | 76.0% → 94.0% | 99.0% / 113 |
| `hf.co/elyza/ELYZA-Thinking-1.0-llm-jp-4-32b-a3b` *(ELYZA MoE BF16)* | Apache-2.0 | 33.0% `[26.9, 39.8]` | **54.5%** `[47.6, 61.3]` | **+21.5 pp** (`p = 1e-6`) | 11.3% → 41.3% | 98.0% → 94.0% | **100%** / 122 |
| `qwen3:1.7b` | Apache-2.0 | 32.5% `[26.4, 39.3]` | 47.5% `[40.7, 54.4]` | +15.0 pp (`p = 0.00122`) | 14.7% → 38.7% | 86.0% → 74.0% | 85.5% / 66 |
| `mistral-small3.2:24b` | Apache-2.0 | **40.0%** `[33.5, 46.9]` | 42.5% `[35.9, 49.4]` | +2.5 pp (`p = 0.6718`) | **22.7%** → 32.0% | 92.0% → 74.0% | 92.5% / 93 |
| `hf.co/cyberagent/CAT-Thinking-8B` *(CAT BF16)* | Apache-2.0 | 25.0% `[19.5, 31.4]` | **26.5%** `[20.9, 33.0]` | +1.5 pp (`p = 0.5078`) | 0.7% → 3.3% | 98.0% → 96.0% | **0.0%** / 0 *(128 abstain)* |
| `qwen2.5-coder:1.5b` | Apache-2.0 | 11.0% `[7.4, 16.1]` | 20.0% `[15.1, 26.1]` | +9.0 pp (`p = 4e-5`) | 11.3% → 12.0% | 10.0% → 44.0% | **0.0%** *(never invoked)* |
| `hf.co/tokyotech-llm/GPT-OSS-Swallow-20B-RL-v0.1-MXFP4` *(Swallow)* | Apache-2.0 | 34.0% `[27.8, 40.8]` | **11.5%** `[7.8, 16.7]` | **-22.5 pp** (`p < 1e-6`) | 13.3% → **0.0%** | 96.0% → 46.0% | **0.0%** / 0 *(155 missing_answer_key)* |
| `hf.co/llm-jp/llm-jp-4.1-8b-thinking-gguf:Q4_K_M` *(Thinking)* | Apache-2.0 | 29.0% `[23.2, 35.6]` | **11.5%** `[7.8, 16.7]` | **-17.5 pp** (`p = 8e-6`) | 5.3% → 9.3% | **100.0%** → 18.0% | **13.5%** / 2 |
| `deepseek-r1:8b-0528-qwen3-q4_K_M` | MIT | 21.5% `[16.4, 27.7]` | 3.0% `[1.4, 6.4]` | **-18.5 pp** (`p < 1e-6`) | 0.0% → 0.0% | 86.0% → 12.0% | **0.0%** *(never invoked)* |
| `hf.co/tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2-AWQ-INT4` *(Swallow)* | Apache-2.0 | 31.0% `[25.0, 37.7]` | **0.5%** `[0.1, 2.8]` | **-30.5 pp** (`p < 1e-6`) | 20.0% → **0.0%** | 64.0% → 2.0% | **0.0%** / 0 *(189 missing_answer_key)* |
| `hf.co/sbintuitions/sarashina2.2-3b-instruct-v0.1` *(Sarashina BF16)* | MIT | 17.5% `[12.9, 23.4]` | **0.0%** `[0.0, 1.9]` | **-17.5 pp** *(unsupported)* | 10.7% → 0.0% | 38.0% → 0.0% | Unsupported (`custom tokens`) |
| `phi4:latest` | MIT | 28.5% `[22.7, 35.1]` | **0.0%** `[0.0, 1.9]` | **-28.5 pp** *(unsupported)* | 5.3% → 0.0% | 98.0% → 0.0% | Unsupported (`HTTP 400`) |
| `hf.co/cyberagent/CAT-Paws-8B` *(CAT BF16)* | Apache-2.0 | 29.0% `[23.2, 35.6]` | **0.0%** `[0.0, 1.9]` | **-29.0 pp** (`p < 1e-6`) | 10.0% → **0.0%** | 86.0% → **0.0%** | **0.0%** / 0 *(raw JSON, 179 missing_answer_key)* |
| `olmo2:13b` | Apache-2.0 | 32.5% `[26.4, 39.3]` | **0.0%** `[0.0, 1.9]` | **-32.5 pp** *(unsupported)* | 15.3% → 0.0% | 84.0% → 0.0% | Unsupported (`HTTP 400`) |
| `hf.co/mmnga/llm-jp-3.1-13b-instruct4-gguf:Q4_K_M` | Apache-2.0 | 32.5% `[26.4, 39.3]` | **0.0%** `[0.0, 1.9]` | **-32.5 pp** *(unsupported)* | 18.7% → 0.0% | 74.0% → 0.0% | Unsupported (`HTTP 400`) |
| `hf.co/elyza/ELYZA-Thinking-1.0-Qwen-32B` *(ELYZA BF16)* | Apache-2.0 | **34.5%** `[28.3, 41.3]` | **0.0%** `[0.0, 1.9]` | **-34.5 pp** *(unsupported)* | **22.7%** → 0.0% | 70.0% → 0.0% | Unsupported (`no native tools`) |

- **Empirical Takeaway on MCP Grounding & Wave 3 Failure Modes**: Both `llm-jp-4.1-33b-thinking` (**99.0%**) and `Qwen3-Swallow-32B` (**97.5%**) led V05. Among Wave 3 lightweight domestic additions (unquantized `BF16` without custom rescue parsers), `CAT-Thinking-8B` stayed at **26.5%** (`+1.5 pp, p = 0.5078`, `tc=0.0%`, `128` abstentions; `52W/0L p < 1e-6` vs `Swallow-8B`, `7W/130L p < 1e-6` vs `qwen3:8b`, `43W/13L p = 0.000073` vs `4.1-8b`); `CAT-Paws-8B` dropped from `29.0% → 0.0%` (`179` `missing_answer_key`, `21` `json_parse_error`) because its prompt-trained raw JSON tool format lacks `<tool_call>` XML tags required by standard `hermes` parsers (`tc=0.0%`); `sarashina2.2-3b-instruct-v0.1` scored `17.5%` Before (`5` zero-fill errors) and `supports_tools=False` After. Prior ELYZA (`33b` `80.5%`, `32b-a3b` `54.5%`), Swallow `8B/20B`, and NII `8B` MCP limits remain fully preserved.

#### 3-Run Identical-Condition Repeatability (`temp=0.0`, `seed=42`, 20 Tool-Capable Models = 12,000 Evals)

| Model | Run 1 | Run 2 | Run 3 | Mean ± SD | 3/3 Exact Correct | 3/3 Exact Pred | 3/3 Exact Tools | Flips | Majority (2/3) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hf.co/llm-jp/llm-jp-4.1-33b-thinking-gguf:Q4_K_M` *(A100-80GB)* | 99.0% | 99.0% | 99.0% | **99.00% ± 0.000** | **100.0%** | **100.0%** | **100.0%** | **0** | 99.0% |
| `hf.co/tokyotech-llm/Qwen3-Swallow-32B-RL-v0.2-AWQ-INT4` *(vLLM conc=8)* | 97.5% | 98.0% | 97.0% | **97.50% ± 0.500** | 94.5% | 94.5% | 80.5% | 11 | 98.0% |
| `gemma4:12b` (Official) | 95.0% | 95.0% | 95.0% | **95.00% ± 0.000** | **100.0%** | **100.0%** | **100.0%** | **0** | 95.0% |
| `gpt-oss:20b` | 90.0% | 90.0% | 90.0% | **90.00% ± 0.000** | **100.0%** | **100.0%** | **100.0%** | **0** | 90.0% |
| `qwen3:8b` | 88.0% | 89.5% | 89.5% | **89.00% ± 0.866** | 97.5% | 95.0% | 96.5% | 5 | 89.5% |
| `granite4:32b-a9b-h` | 86.5% | 86.5% | 86.5% | **86.50% ± 0.000** | **100.0%** | **100.0%** | **100.0%** | **0** | 86.5% |
| `hf.co/elyza/ELYZA-Thinking-1.0-llm-jp-4-33b` *(vLLM conc=4)* | 80.5% | 82.0% | 80.0% | **80.83% ± 1.041** | 93.0% | 85.5% | 85.5% | 14 | 80.5% |
| `hf.co/japan-opendata/gemma-4-12b-it-iq4_nl-gguf` *(Self)* | 72.0% | 72.0% | 72.0% | **72.00% ± 0.000** | **100.0%** | **100.0%** | **100.0%** | **0** | 72.0% |
| `hf.co/llm-jp/llm-jp-4.1-32b-a3b-thinking-gguf:Q4_K_M` *(A100-80GB)* | 67.5% | 67.5% | 67.5% | **67.50% ± 0.000** | **100.0%** | **100.0%** | **100.0%** | **0** | 67.5% |
| `qwen3:14b` | 64.5% | 63.0% | 63.0% | **63.50% ± 0.866** | 97.5% | 97.0% | 98.0% | 5 | 63.0% |
| `qwen2.5:7b` | 62.5% | 62.0% | 62.0% | **62.17% ± 0.289** | 95.5% | 92.0% | 94.0% | 9 | 62.0% |
| `qwen3:32b` | 59.0% | 59.0% | 59.0% | **59.00% ± 0.000** | 98.0% | 98.0% | 98.0% | 4 | 59.0% |
| `hf.co/elyza/ELYZA-Thinking-1.0-llm-jp-4-32b-a3b` *(vLLM conc=8)* | 54.5% | 55.0% | 60.0% | **56.50% ± 3.041** | 64.0% | 51.0% | 38.5% | **72** | 56.5% |
| `qwen3:1.7b` | 47.5% | 47.5% | 47.5% | **47.50% ± 0.000** | 94.0% | 85.0% | 88.5% | 12 | 47.5% |
| `mistral-small3.2:24b` | 42.5% | 45.5% | 45.5% | **44.50% ± 1.732** | 93.0% | 86.0% | 87.0% | 14 | 45.5% |
| `hf.co/cyberagent/CAT-Thinking-8B` *(vLLM conc=8)* | 26.5% | 25.0% | 26.5% | **26.00% ± 0.866** | 94.5% | 83.5% | **100.0%** | 11 | 26.5% |
| `hf.co/tokyotech-llm/GPT-OSS-Swallow-20B-RL-v0.1-MXFP4` *(vLLM conc=8)* | 11.5% | 14.0% | 15.5% | **13.67% ± 2.021** | 85.5% | 67.5% | **100.0%** | 29 | 14.5% |
| `hf.co/llm-jp/llm-jp-4.1-8b-thinking-gguf:Q4_K_M` *(A100-80GB)* | 11.5% | 11.5% | 11.5% | **11.50% ± 0.000** | **100.0%** | **100.0%** | **100.0%** | **0** | 11.5% |
| `hf.co/tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2-AWQ-INT4` *(vLLM conc=8)* | 0.5% | 0.0% | 0.0% | **0.17% ± 0.289** | 99.5% | 94.5% | **100.0%** | 1 | 0.0% |
| `hf.co/cyberagent/CAT-Paws-8B` *(vLLM conc=8)* | 0.0% | 0.0% | 0.0% | **0.00% ± 0.000** | **100.0%** | **100.0%** | **100.0%** | **0** | 0.0% |

- Within the same GPU VM (`Run 2` vs `Run 3`), all 13 `batch=1` (`Ollama` / `llama.cpp`) models were **100.0% identical** (`0` intra-node diffs), whereas the 7 vLLM continuous-batching models (`Swallow` ×3 + `ELYZA` ×2 + `CAT` ×2) showed **108 intra-node `Run 2` vs `Run 3` pred diffs** (producing `341` total pred diff rows across `187` flipped tasks across the 20 models, with `CAT-Thinking-8B` showing 11 flips / `83.5%` 3/3 pred match and `CAT-Paws-8B` deterministically failing at `0.0%` across all 3 runs). All zero-flip functional models remain `batch=1`.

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

### 4. Phase 2B Suites: V06 Dual-MCP, V08 Kami-Excel & V09 e-Gov Law Long-Context (Full 27 Models / 15,560 Rows / `100%` GPU Offload)

*(13 models measured on NVIDIA L4 `23,034 MiB`, Ollama `0.40.22`; `granite4:32b-a9b-h` and `qwen3:32b` on `A100-SXM4-80GB`, Ollama `0.40.23`; 3 NII `LLM-jp-4.1` thinking models on `A100-SXM4-80GB`, `llama.cpp b13404`; 3 Tokyo Tech `Swallow` models on `A100-SXM4-80GB`, `vllm 0.29.0 --concurrency 8`; 3 `ELYZA-Thinking-1.0` BF16 models on `G4 RTX PRO 6000 Blackwell`, `vllm 0.30.0`; 3 Wave 3 lightweight domestic BF16 models [`CAT-Thinking-8B`, `CAT-Paws-8B`, `sarashina2.2-3b-instruct-v0.1`] on `A100-SXM4-40GB`, `vllm 0.29.0 --concurrency 8`. Zero deferred models.)*

- **V06 Dual-MCP (`8,000` rows, all `20` tool-capable entries)**:
  - **#1 `llm-jp-4.1-33b-thinking`**: **99.5%** `[97.2, 99.9]`, followed by **Tied #2 at 99.0%**: `Qwen3-Swallow-32B`, `gemma4:12b`, `gpt-oss:20b`, self `IQ4_NL`, then `qwen3:8b` (`97.5%`), `qwen3:14b` (`97.0%`), `qwen3:32b` (`96.5%`), `qwen2.5:7b` (`94.5%`), `granite4:32b-a9b-h` (`93.0%`).
  - **Wave 3 & Prior Failure Disclosures**: `CAT-Thinking-8B` placed **#16 at 39.0%** (`-11.0 pp` from `50.0%` Before, `tc=0.0%`, `94` `false_abstention`, `17` `invalid_json`, `10` `missing_answer_key`), topping `Qwen3-Swallow-8B` (`3.0%`, `74W/2L p < 1e-6`) while trailing `qwen3:8b` (`97.5%`, `2W/119L p < 1e-6`) and `llm-jp-4.1-8b` (`60.0%`, `26W/68L p = 0.000017`). `CAT-Paws-8B` fell from `46.0% → 0.0%` (#20, `0W/92L p < 1e-6`; `196` `missing_answer_key`, `4` `invalid_json`, raw JSON without `<tool_call>` XML). Prior `ELYZA-33b` (`82.5%`), `ELYZA-32b-a3b` (`76.5%`), `GPT-OSS-Swallow-20B` (`19.5%`), `mistral-small3.2:24b` (`13.0%`), and `Qwen3-Swallow-8B` (`3.0%`) remain unchanged; `ELYZA-Qwen-32B` and `sarashina2.2-3b` are tool-unsupported (`—`).
- **V08 Kami-Excel & Statistical Symbols (`4,320` rows, all `27` models)**:
  - **9 of the top 10 models are domestic Japanese lineages**: Tied #1 at **100.0% (`160/160`, `0%` zero-fill)** (`ELYZA-llm-jp-4-33b`, `llm-jp-4.1-33b`, `Qwen3-Swallow-32B`), Tied #4 at **99.38%**, Tied #6 at **98.75%**, and **Tied #9 at 98.12% (`157/160`)**: **`CAT-Paws-8B`** (`99.38%` strict JSON) & **`CAT-Thinking-8B`** (`K1 100%, K2 100%, K3 92.5%, K4 100%`), both outperforming base `qwen3:8b` (`85.62%`, `22W/2L p = 0.000036`) and statistically tied with `llm-jp-4.1-8b` (`98.75%`, `p = 1.0`).
  - **3.4B Compact Breakthrough (`0` zero-fill on `k1_stat_symbols`)**: **`sarashina2.2-3b-instruct-v0.1`** reached **72.50%** (`116/160`, **#21**, `0.197s/task`, `0` zero-fill on `K1` symbols), decisively beating `qwen3:1.7b` (`38.75%`, **53.3%** zero-fill, `58W/4L p < 1e-6`) and `qwen2.5-coder:1.5b` (`36.88%`, **26.7%** zero-fill, `59W/2L p < 1e-6`) while matching legacy `llm-jp-3.1-13b` (`71.88%`, `12W/11L p = 1.0`).
- **V09 e-Gov Law API v2 Long-Context (`3,240` rows, all `27` models, 6 public-domain statutes)**:
  - **Domestic Top 7 Unchanged**: #1 `llm-jp-4.1-33b` (**94.17%**), #2 `ELYZA-llm-jp-4-33b` (**89.17%**), #3 `ELYZA-32b-a3b` (**88.33%**), #4 `Qwen3-Swallow-32B` (**86.67%**), #5 `llm-jp-4.1-8b` (**85.83%**), #6 tie `4.1-32b-a3b` & `Swallow-8B` (**82.50%**).
  - **Wave 3 Outcomes**: `CAT-Paws-8B` (**65.83%**, #16, `S/M 72.5% → L 52.5%`, `p = 0.0386`) and `CAT-Thinking-8B` (**62.50%**, #17, `false_abstention: 35`, `10.0%` L3 cross-ref) lagged `Swallow-8B` (`82.50%`, `p = 0.00018` / `p = 0.000003`) and `llm-jp-4.1-8b` (`85.83%`). `sarashina2.2-3b-instruct-v0.1` (`native_ctx=8192`) scored **30.00%** (#24, Short `45.0% [18/40]`, Medium `35.0% [14/40]`, Long `10.0% [4/40]`, `32` honest `model_ctx_400` above `8,192` tokens), beating `olmo2:13b` (`24.17%`), `llm-jp-3.1-13b` (`14.17%`, `27W/8L p = 0.001878`), and `qwen2.5-coder:1.5b` (`10.83%`, `30W/7L p = 0.000191`) while trailing `qwen3:1.7b` (`49.17%`, `10W/33L p = 0.000606`).

---

## Evaluated Model Distribution Sources (`LLM-jp-4.1`, `Swallow`, `ELYZA` & `Wave 3 CAT / Sarashina`)

- [`cyberagent/CAT-Thinking-8B`](https://huggingface.co/cyberagent/CAT-Thinking-8B) (`Apache-2.0`, `BF16` 16.38 GB) / [`cyberagent/CAT-Paws-8B`](https://huggingface.co/cyberagent/CAT-Paws-8B) (`Apache-2.0`, `BF16` 16.38 GB)
- [`sbintuitions/sarashina2.2-3b-instruct-v0.1`](https://huggingface.co/sbintuitions/sarashina2.2-3b-instruct-v0.1) (`MIT`, `BF16` 6.71 GB, `native_ctx=8192`)
- [`elyza/ELYZA-Thinking-1.0-llm-jp-4-33b`](https://huggingface.co/elyza/ELYZA-Thinking-1.0-llm-jp-4-33b) / [`elyza/ELYZA-Thinking-1.0-llm-jp-4-32b-a3b`](https://huggingface.co/elyza/ELYZA-Thinking-1.0-llm-jp-4-32b-a3b) / [`elyza/ELYZA-Thinking-1.0-Qwen-32B`](https://huggingface.co/elyza/ELYZA-Thinking-1.0-Qwen-32B) (`Apache-2.0`, `BF16`)
- [`tokyotech-llm/Qwen3-Swallow-32B-RL-v0.2-AWQ-INT4`](https://huggingface.co/tokyotech-llm/Qwen3-Swallow-32B-RL-v0.2-AWQ-INT4) / [`tokyotech-llm/GPT-OSS-Swallow-20B-RL-v0.1-MXFP4`](https://huggingface.co/tokyotech-llm/GPT-OSS-Swallow-20B-RL-v0.1-MXFP4) / [`tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2-AWQ-INT4`](https://huggingface.co/tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2-AWQ-INT4) (`Apache-2.0`)
- [`llm-jp/llm-jp-4.1-8b-thinking-gguf`](https://huggingface.co/llm-jp/llm-jp-4.1-8b-thinking-gguf) / [`llm-jp/llm-jp-4.1-32b-a3b-thinking-gguf`](https://huggingface.co/llm-jp/llm-jp-4.1-32b-a3b-thinking-gguf) / [`llm-jp/llm-jp-4.1-33b-thinking-gguf`](https://huggingface.co/llm-jp/llm-jp-4.1-33b-thinking-gguf) (`Apache-2.0`)
- Inference runtimes: [`vllm-project/vllm`](https://github.com/vllm-project/vllm) (`0.29.0`/`0.30.0`), [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`b13404`), [`ollama/ollama`](https://github.com/ollama/ollama) (`0.40.22`/`0.40.23`)

---

## License & Citation

- **Datasets & Benchmark Logs**: `CC BY 4.0` (Japan Open Data Lab), subject to upstream Japanese public open data source terms (e-Gov statutes: Copyright Act Art. 13 public domain).
- **Evaluation & Audit Scripts**: `Apache License 2.0`.
- **Public Web Report (Japanese)**: https://jpopendata.jp/ai-benchmarks/ (also `/reading/cat-sarashina-review/`, `/reading/elyza-thinking-review/`, `/reading/swallow-review/`, `/reading/llm-jp-4-1-review/`, `/v06/`, `/v07/`, `/v08/`, `/v09/`)
- **GitHub Repository**: https://github.com/japan-opendata-lab/detamachi-ai-open-benchmarks
- **Hugging Face Dataset**: https://huggingface.co/datasets/japan-opendata/detamachi-ai-open-benchmarks

```bibtex
@dataset{japan_opendata_lab_2026_detamachi_ai_benchmarks,
  title   = {Detamachi AI Open Benchmarks Suite v4.3 (V01-V09: Static + Live MCP + Causal Ablation + Dual-MCP + Kami-Excel + e-Gov Law Long-Context / Full 27 Models incl. NII LLM-jp-4.1, Tokyo Tech Swallow, ELYZA-Thinking-1.0, CyberAgent CAT-8B & SB Intuitions Sarashina2.2-3B)},
  author  = {Japan Open Data Lab},
  year    = {2026},
  url     = {https://jpopendata.jp/ai-benchmarks/},
  license = {CC-BY-4.0}
}
```
