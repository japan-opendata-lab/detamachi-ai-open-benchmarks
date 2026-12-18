# デタマチ AIオープンベンチマーク＆一次検証データスイート (v4.4 / V01〜V09 全30モデル完走版)

**Japan Open Data Lab (デタマチ / https://jpopendata.jp/)**

商用クラウドLLMに一切依存せず、**100% OSI準拠オープンソースLLM（Apache-2.0×27 / MIT×3 限定・米・中・仏・日 全30モデル）** および **LightGBM** を用いて、「日本の公的統計・汚い実務文書（神Excel）・e-Gov法令長文・自治体スクリーナーMCP・法人番号Dual-MCP・3回反復再現性・因果アブレーション」を実測・統計検定（Wilson 95%CI・McNemar精密検定）付きで公開する **再現可能な一次検証データ基盤** です。

> **一次データと原典の区分・独立性に関する注記**:
> - **本プロジェクトの一次検証データ（CC BY 4.0）**: テスト設問設計（V01〜V09 計880固有設問＋V03 25,565地点）、評価プロトコル、および Japan Open Data Lab が独自計測した **固有 41,400 推論（監査データセット全 48,845 行・成果物 53ファイル SHA-256・未測定 0 モデル）** の検証記録。
> - **固定の比較物差し（4スイート）**: 今後の新規国産・海外OSSモデルの追加評価も、同一の比較性を保つため **`V05`（自治体MCP＋3回反復）・`V06`（法人×自治体Dual-MCP）・`V08`（神Excel・統計記号）・`V09`（e-Gov法令長文）** の4スイートを固定基準として計測します（非OSIの `Llama-3-ELYZA-JP`・`Llama-2`・`Llama-3.1-70B-Japanese-Instruct`・`calm2-7b-chat-dpo-experimental`・`plamo-3`・ローカル `gemma3-7d-*` 系は除外、`gemma4-bf16-rmt-ot:12b` はローカルブロブ欠損による Ollama `/api/show` HTTP 500 ロード不能のため対象外）。Wave 4 自社独自量子化 3モデルは `local_ollama_only`・ローカル `RTX 3060 12GB` / `Ollama 0.40.5`（Colab予算消費ゼロ・同一プロンプト/スコアラー・`think=false`）で実測し、成功・退行の両面を開示しています。
> - **入力データの一次出典（原典規約優先）**: 総務省統計局・NSTAC「社会・人口統計体系（SSDSE-A）」「統計でみる市区町村のすがた（SSDS）」、総務省「2025年国勢調査確定値」「ふるさと納税現況調査（2025年度）」「地方財政状況調査」、総務省・経済産業省「経済センサス‐活動調査（2021年）」、デジタル庁「アドレス・ベース・レジストリ」「e-Gov 法令 API v2（著作権法第13条パブリックドメイン）」、国税庁「法人番号公表サイト」、経済産業省「gBizINFO」、国土交通省「地価公示（令和8年／2026年）」、厚生労働省「人口動態調査」「医療施設調査」、文部科学省「学校基本調査」等。原典に由来する部分については各原典の利用条件が優先されます。
> - **独立性の明示**: Japan Open Data Lab（デタマチ）は独立したオープンデータ研究プロジェクトであり、日本政府・各府省庁・地方自治体および各LLM開発元（NII・東京科学大学/Swallow・ELYZA・CyberAgent・SB Intuitions 等）の公式サービス・公式見解ではありません。

---

## 公開拠点リンク

- **デタマチ 総合検証レポート（Web）**: [https://jpopendata.jp/ai-benchmarks/](https://jpopendata.jp/ai-benchmarks/)
- **特集レビュー第5弾「独自量子化 Gemma-4 12B (`5tier-BF16` / `7D-4bit`) ＆ Qwen3-1.7B 実測レビュー」**: [https://jpopendata.jp/reading/self-quant-gemma4-review/](https://jpopendata.jp/reading/self-quant-gemma4-review/)
- **特集レビュー第4弾「CAT-Thinking/Paws-8B ＆ Sarashina2.2-3B 実測レビュー」**: [https://jpopendata.jp/reading/cat-sarashina-review/](https://jpopendata.jp/reading/cat-sarashina-review/)
- **特集レビュー第3弾「ELYZA-Thinking-1.0 3モデル実測レビュー」**: [https://jpopendata.jp/reading/elyza-thinking-review/](https://jpopendata.jp/reading/elyza-thinking-review/)
- **特集レビュー第2弾「東京科学大学 Swallow 3モデル実測レビュー」**: [https://jpopendata.jp/reading/swallow-review/](https://jpopendata.jp/reading/swallow-review/)
- **特集レビュー第1弾「LLM-jp-4.1 実測レビュー」**: [https://jpopendata.jp/reading/llm-jp-4-1-review/](https://jpopendata.jp/reading/llm-jp-4-1-review/)
- **読み物まとめ（V01〜V09 全体解説）**: [https://jpopendata.jp/reading/ai-open-benchmarks/](https://jpopendata.jp/reading/ai-open-benchmarks/)
- **Kaggle Dataset（Parquet / CSV プレビュー対応）**: [https://www.kaggle.com/datasets/japanopendatalab/detamachi-ai-open-benchmarks](https://www.kaggle.com/datasets/japanopendatalab/detamachi-ai-open-benchmarks)
- **Hugging Face Datasets**: [https://huggingface.co/datasets/japan-opendata/detamachi-ai-open-benchmarks](https://huggingface.co/datasets/japan-opendata/detamachi-ai-open-benchmarks)
- **GitHub 公開リポジトリ（コード・データ・監査ログ）**: [https://github.com/japan-opendata-lab/detamachi-ai-open-benchmarks](https://github.com/japan-opendata-lab/detamachi-ai-open-benchmarks)

---

## 1. 収録スイート一覧（V01〜V09 / 監査 STATUS: PASS）

| シリーズ | 名称 | 検証内容 | 実測規模 |
| :--- | :--- | :--- | :--- |
| **V01** | `v01_factuality` | 5桁JISコード（先頭0保持）・提示表集計・欠損（`null`）と`0`の峻別・範囲外棄権（100問） | 9モデル = **900推論** |
| **V02** | `v02_dirty_data_cleaning` | 全角揺らぎ住所、13桁法人番号（不正桁数罠6問含む）、和暦・兆億円単位、3段複合ヘッダー（100問） | 9モデル = **900推論** |
| **V03** | `v03_data_quality_ml` | 国交省「令和8年地価公示」25,565地点を用いた欠損0埋め・坪単価5%混在・空間/価格リークの LightGBM 検証 | 9シナリオ×5-fold = **45行** |
| **V04** | `v04_local_gpu_limits` | 専有 NVIDIA L4 (23,034 MiB) 上での推論速度・ピークVRAM・厳格生JSON遵守率テレメトリ | V01+V02 **1,800テレメトリ** |
| **V05** *(固定基準)* | `v05_mcp_before_after` | `municipality-screener-mcp`（1,741市区町村×50指標）接続前後（200問）＋ ツール動作枠23モデル 3回反復 | **12,000 + 13,800 = 25,800行** *(固有21,200推論)* |
| **V06** *(固定基準)* | `v06_multihop_corp_mcp` | 国税庁13桁チェックデジット法人MCP × 自治体スクリーナーMCPの2サーバー同時接続（200問） | 23モデル = **9,200推論** |
| **V07** | `v07_causal_ablation` | `V07A` Qwen3 思考ON/OFF因果比較（1,200推論）＋ `V07B` 自社IQ4_NL公式Modelfile枠移植（600推論） | 対照 **1,800推論** |
| **V08** *(固定基準)* | `v08_kami_excel_structuring` | 統計欠損記号(`－/…/x`) vs 実数`0`、`▲/△`単位換算、和暦年度、3段結合見出し（160問） | 30モデル = **4,800推論** |
| **V09** *(固定基準)* | `v09_egov_law_longctx` | e-Gov法令API v2 現行6法令（2.5k〜18.5k字）でのただし書き・準用・Lost-in-the-Middle（120問） | 30モデル = **3,600推論** |

---

## 2. v4.4 ハイライト：第4陣 ローカル独自量子化3モデル（`gemma4-bf16-exact:12b`・`gemma4-7d-4bit:12b`・`qwen3-7d-4bit:1.7b`）× 全30モデル

v4.4（Wave 4）では自社ローカル環境（`NVIDIA GeForce RTX 3060 12GB` / `Ollama 0.40.5` / GPU 100%オフロード / Colab GPUクレジット消費ゼロ）で独自量子化した Apache-2.0 派生3モデル（`gemma4-bf16-exact:12b` [`9.03GB`, `5tier-BF16-master`, Ollamaタグ `BF16`], `gemma4-7d-4bit:12b` [`6.72GB`, `7D-IQ3_S-4bit`, Ollamaタグ `BF16`], `qwen3-7d-4bit:1.7b` [`1.15GB`, `7D-IQ3_S-4bit`, Ollamaタグ `IQ4_NL`]）を固定4スイート（各 1,480 固有推論・計 4,440 推論）で実測追加しました。COI・ローカル非公開限定（`distribution_status="local_ollama_only"`）・`gemma4` 2種のローカル Modelfile `LICENSE` 省略（HF API 上流 `google/gemma-4-12B` は Apache-2.0 確認済み）・`gemma4-bf16-rmt-ot:12b`（ブロブ欠損 HTTP 500 除外）および `gemma3-7d-*`（非OSI除外）を含め、全30モデルの勝敗を隠さず開示しています。

| モデル | 実行環境 / 精度 | V05 MCP後 | V06 Dual-MCP | V08 神Excel | V09 法令長文 | V05 3回反復 | 主な実測所見（`eval_tokens` / 応答秒 / 失敗要因） |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`llm-jp-4.1-33b-thinking`** *(日/NII)* | `llama.cpp` `Q4_K_M` | **99.0%** *(1位/+71)* | **99.5%** *(1位)* | **100.0%** *(1位タイ)* | **94.17%** *(1位)* | **100.0%** *(0揺)* | 4スイート首位。思考応答 **14.1〜26.1秒/問**・VRAM **25,794 MiB** |
| **`gemma4-bf16-exact:12b`** *(日/自社 `5tier`)* | `RTX3060` **`5tier-BF16`** | **97.5%** *(2位タイ/+59)* | **98.0%** *(7位)* | **98.12%** *(9位タイ)* | **83.33%** *(6位)* | **100.0%** *(0揺)* | **12BでV05 #2タイ・V09 #6へ躍進**（公式95.0%・4bit 68〜72%超、VRAM 9,942 MiB） |
| **`Qwen3-Swallow-32B-RL-v0.2`** *(日/東工大)* | `vLLM` `AWQ-INT4` | **97.5%** *(2位タイ/+66)* | **99.0%** *(2位タイ)* | **100.0%** *(1位タイ)* | **86.67%** *(4位)* | 94.5% *(11揺)* | 基底 `qwen3:32b` 比 V05 `+38.5pt`・V08/09有意勝。`eval_tok 307〜708` |
| **`gemma4:12b`** *(米/Google)* | `Ollama` `Q4_K_M` | **95.0%** *(4位/+56.5)* | **99.0%** *(2位タイ)* | 98.75% *(6位タイ)* | 80.83% *(11位/劣化0)* | **100.0%** *(0揺)* | 1.1〜4.0秒/問・VRAM 9,807 MiB で全指標が高水準均衡 |
| **`ELYZA-llm-jp-4-33b`** *(日/ELYZA)* | `vLLM` **`BF16`** | **80.5%** *(8位/+47)* | **82.5%** *(13位)* | **100.0%** *(1位タイ)* | **89.17%** *(2位)* | 85.5% *(14揺)* | **V08 100%(136tok)・V09 2位(4.1-33bと互角)**。V05/06は過棄権・JSON不備 |
| **`自社 IQ4_NL (12B)`** *(日/デタマチ公開)* | `Ollama` `IQ4_NL` | 72.0% *(9位/+36.5)* | **99.0%** *(2位タイ)* | 95.62% *(12位タイ)* | 81.67% *(9位タイ)* | **100.0%** *(0揺)* | V05単独MCPは重み起因で-23pt敗北（V07B特定）だが Dual-MCP/長文は上位 |
| **`gemma4-7d-4bit:12b`** *(日/自社 `7D-4bit`)* | `RTX3060` `7D-4bit` | 68.0% *(10位/+32.0)* | **99.0%** *(2位タイ)* | 95.62% *(12位タイ)* | 81.67% *(9位タイ)* | **100.0%** *(0揺)* | **Dual-MCP 99.0%(#2タイ)・VRAM 7,933 MiB**。一方 V05は公式に `1勝55敗 p<1e-6` |
| **`ELYZA-llm-jp-4-32b-a3b`** *(日/ELYZA MoE)* | `vLLM triton` **`BF16`** | **54.5%** *(15位/+21.5)* | 76.5% *(15位)* | **98.75%** *(6位タイ)* | **88.33%** *(3位)* | 51.0% *(**72揺**)* | **V09 3位(L3 73.3%)**。V05は `functions.answer` 幻覚/3072tokループ(平均3,229tok) |
| **`ELYZA-Qwen-32B`** *(日/ELYZA)* | `vLLM` **`BF16`** | — *(Tool非対応)* | — *(対象外)* | **99.38%** *(4位タイ)* | 73.33% *(14位タイ)* | — *(対象外)* | V08基底超え(`p=0.0215`)。V09 L3準用 `26.7%` で llm-jp-4勢に有意劣後(`p=2.1e-5`) |
| **`qwen3:1.7b`** *(中/Alibaba公式)* | `Ollama` `Q4_K_M` | 47.5% *(16位/+15.0)* | 59.0% *(17位/+10)* | 38.75% *(27位/0埋16)* | 49.17% *(25位)* | 85.0% *(12揺)* | 超軽量2B級のベースライン（V08 38.75%、V09 -32.5pt劣化） |
| **`qwen3-7d-4bit:1.7b`** *(日/自社 `7D-4bit`)* | `RTX3060` `7D-4bit` | 41.0% *(18位/+8.5)* | 55.0% *(18位/+5.0)* | **25.00%** *(30位/0埋14)* | 51.67% *(22位)* | **100.0%** *(0揺)* | **軽量4bit退行の実証例**：V08は公式比 `-13.75pt (1勝23敗 p=3e-6)`・K4見出し27.5%崩壊 |
| **`CAT-Thinking-8B`** *(日/CyberAgent)* | `vLLM` **`BF16`** | 26.5% *(19位/+1.5pt)* | 39.0% *(19位/-11.0pt)* | **98.12%** *(9位タイ)* | 62.50% *(19位)* | 83.5% *(11揺)* | **V08基底超え(`p=3.6e-5`)**。非エージェント特化で MCP `tc=0%`・V09過剰棄権35 |
| **`CAT-Paws-8B`** *(日/CyberAgent)* | `vLLM` **`BF16`** | **0.0%** *(25位タイ/-29pt)* | **0.0%** *(23位/-46pt)* | **98.12%** *(9位タイ)* | 65.83% *(18位)* | **100.0%** *(0%固定)* | **V08基底超え(`p=3.6e-5`, 生JSON 99.4%)**。標準 `hermes` 枠下で生JSON未ラップ `tc=0%` |
| **`sarashina2.2-3b-instruct-v0.1`** *(日/SB Intuitions)* | `vLLM` **`BF16` / 8K** | — *(Tool非対応)* | — *(対象外)* | **72.50%** *(23位/0埋0)* | 30.00% *(27位/32件8K超)* | — *(対象外)* | **V08 `1.7B(38.8%)` 圧勝(`p<1e-6`)・記号0埋0件・0.20s/問**。8K超過V09 Long32問 |
| **`gpt-oss:20b`** *(米/OpenAI)* | `Ollama` `MXFP4` | **90.0%** *(5位/+64.0)* | **99.0%** *(2位タイ)* | 95.62% *(12位タイ)* | 78.33% *(12位/L3 70%)* | **100.0%** *(0揺)* | Dual-MCP 3.3秒/問・準用L3に強い |
| **`Qwen3-Swallow-8B-RL-v0.2`** *(日/東工大)* | `vLLM` `AWQ-INT4` | **0.5%** *(24位/-30.5)* | **3.0%** *(22位/-12.0)* | **93.75%** *(17位/+8.1 vs 8b)* | **82.50%** *(7位タイ)* | 94.5% *(1揺)* | Excel/法令は基底超えだが標準 `hermes` 枠で Tool呼出 **0.0%** 崩壊 |
| **`GPT-OSS-Swallow-20B-RL-v0.1`** *(日/東工大)* | `vLLM` `MXFP4` | **11.5%** *(21位タイ/-22.5)* | **19.5%** *(20位/-18.0)* | 89.38% *(20位)* | 50.00% *(24位/44長切)* | 67.5% *(29揺)* | V05 Beforeは基底超え(`34%`)だが MCP Tool 0%・V09 `eval_tok 1,677.5` 長超過 |
| **`llm-jp-4.1-32b-a3b-thinking`** *(日/NII MoE)* | `llama.cpp` `Q4_K_M` | 67.5% *(11位/+40.0)* | 77.0% *(14位/+27.0)* | **99.38%** *(4位タイ)* | **82.50%** *(7位タイ)* | **100.0%** *(0揺)* | Excel・法令は高精度。V05_T3 で 24K超過 `HTTP 400`(20件)+JSON解析失敗(36件) |
| **`llm-jp-4.1-8b-thinking`** *(日/NII)* | `llama.cpp` `Q4_K_M` | 11.5% *(21位タイ/-17.5)* | 60.0% *(16位/+10.0)* | 98.75% *(6位タイ)* | **85.83%** *(5位)* | **100.0%** *(0揺)* | Excel・法令上位だが MCP接続時にツールJSONを本文出力（`missing_answer_key` 169件） |
| **`qwen3:32b`** *(中/Alibaba)* | `Ollama` `Q4_K_M` | 59.0% *(14位/V07A→89%)* | 96.5% *(10位/+46.5)* | 94.38% *(15位タイ)* | 75.00% *(13位)* | 98.0% *(4問揺)* | V07A にて `think=true` 化で V05 89.0% (+30pt) 回復を因果証明 |
| **`llm-jp-3.1-13b-instruct4`** *(旧国産)* | `Ollama` `Q4_K_M` | — *(Tool非対応)* | — *(対象外)* | 71.88% *(24位)* | 14.17% *(29位/4K切詰)* | — | V08で `sarashina2.2-3b` と互角(`p=1.0`)。V09では3Bにも劣後(`p=0.0019`) |

詳細は [DETAMACHI_AI_BENCHMARKS_REPORT_v1.md](publish/DETAMACHI_AI_BENCHMARKS_REPORT_v1.md) および [独自量子化 Gemma-4 / Qwen3 実測レビュー記事](https://jpopendata.jp/reading/self-quant-gemma4-review/)・[CAT・Sarashina 実測レビュー記事](https://jpopendata.jp/reading/cat-sarashina-review/)・[ELYZA-Thinking-1.0 実測レビュー記事](https://jpopendata.jp/reading/elyza-thinking-review/)・[Swallow 3モデル実測レビュー記事](https://jpopendata.jp/reading/swallow-review/)・[llm-jp-4.1 実測レビュー記事](https://jpopendata.jp/reading/llm-jp-4-1-review/) を参照してください。

---

## 3. ディレクトリ構成と再現方法

- `datasets/`: V01〜V09 の設問CSV / JSONL / 法令マニフェスト一式
- `mcp_servers/`: V06 法人番号検証・公開224社レジストリ MCP サーバー (`v06_corp_registry_mcp.py`)
- `protocol/`: 実験プロトコル (`BENCHMARK_PROTOCOL_v1.md`)・全30モデルレジストリ (`v05_model_registry.json`, `v06_v08_v09_model_registry.json`)・Colab / llama.cpp / vLLM / ローカルRTX 3060実行環境ログ (`v05_wave4_env.json`, `v05_wave3_env.json`, `v05_elyza_env.json`, `v05_swallow_env.json` 含む)
- `results/`: V01〜V09 監査済み `eval_records.parquet`・統計集計 CSV（※大規模・途中生成の `_checkpoints/` は配布外）
- `publish/`: 統合サマリJSON (`detamachi_summary_v1.json` v4.4.0)・分析レポート・Hugging Face Dataset Card・要約PNG 8点
- `scripts/`: 設問生成・Colab / ローカルワーカー (`19_local_ollama_suite_worker.py`, `16_colab_llmjp41_llamacpp_worker.py`, `18_colab_vllm_suite_worker.py` 等)・監査スクリプト (`05_audit_and_summarize.py`)・Kaggle パッケージ生成 (`17_build_kaggle_dataset_v40.py`)

```bash
# ローカル再集計・ライセンス・4聖域完全監査の実行
python scripts/08b_merge_v05_multinational.py
python scripts/09_analyze_v07_ablation.py
python scripts/15_analyze_v06_v08_v09.py
python scripts/05_audit_and_summarize.py

# Kaggle 提出用フラットパッケージ生成
python scripts/17_build_kaggle_dataset_v40.py --stage-dir ./_kaggle_stage
```

---

## 4. ライセンスと引用方法

- **評価・集計コード (`scripts/`, `mcp_servers/`)**: Apache License 2.0 ([LICENSE_CODE](LICENSE_CODE))
- **問題セット・実測結果・レポート (`datasets/`, `results/`, `publish/`)**: CC BY 4.0（入力公的データの原典利用条件が優先されます。[LICENSE_DATA](LICENSE_DATA)）

```bibtex
@dataset{japan_opendata_lab_2026_detamachi_ai_benchmarks,
  title     = {Detamachi AI Open Benchmarks Suite v4.4 (V01-V09: Static + Live MCP + Causal Ablation + Dual-MCP + Kami-Excel + e-Gov Law Long-Context / Full 30 Models incl. LLM-jp-4.1, Tokyo Tech Swallow, ELYZA-Thinking-1.0, CyberAgent CAT-8B, SB Intuitions Sarashina2.2-3B & Self-Quantized Local Gemma-4/Qwen3)},
  author    = {Japan Open Data Lab},
  year      = {2026},
  url       = {https://jpopendata.jp/ai-benchmarks/},
  license   = {CC-BY-4.0}
}
```
