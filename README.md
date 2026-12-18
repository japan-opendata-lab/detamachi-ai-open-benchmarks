# デタマチ AIオープンベンチマーク＆一次検証データスイート (v4.0 / V01〜V09 全18モデル完走版)

**Japan Open Data Lab (デタマチ / https://jpopendata.jp/)**

商用クラウドLLMに一切依存せず、**100% OSI準拠オープンソースLLM（Apache-2.0×16 / MIT×2 限定・米・中・仏・日 全18モデル）** および **LightGBM** を用いて、「日本の公的統計・汚い実務文書（神Excel）・e-Gov法令長文・自治体スクリーナーMCP・法人番号Dual-MCP・3回反復再現性・因果アブレーション」を実測・統計検定（Wilson 95%CI・McNemar精密検定）付きで公開する **再現可能な一次検証データ基盤** です。

> **一次データと原典の区分・独立性に関する注記**:
> - **本プロジェクトの一次検証データ（CC BY 4.0）**: テスト設問設計（V01〜V09 計880固有設問＋V03 25,565地点）、評価プロトコル、および Japan Open Data Lab が独自計測した **固有 25,240 推論（監査データセット全 30,685 行・成果物 49ファイル SHA-256・未測定 0 モデル）** の検証記録。
> - **固定の比較物差し（4スイート）**: 今後の新規国産・海外OSSモデルの追加評価も、同一の比較性を保つため **`V05`（自治体MCP＋3回反復）・`V06`（法人×自治体Dual-MCP）・`V08`（神Excel・統計記号）・`V09`（e-Gov法令長文）** の4スイートを固定基準として計測します。
> - **入力データの一次出典（原典規約優先）**: 総務省統計局・NSTAC「社会・人口統計体系（SSDSE-A）」「統計でみる市区町村のすがた（SSDS）」、総務省「2025年国勢調査確定値」「ふるさと納税現況調査（2025年度）」「地方財政状況調査」、総務省・経済産業省「経済センサス‐活動調査（2021年）」、デジタル庁「アドレス・ベース・レジストリ」「e-Gov 法令 API v2（著作権法第13条パブリックドメイン）」、国税庁「法人番号公表サイト」、経済産業省「gBizINFO」、国土交通省「地価公示（令和8年／2026年）」、厚生労働省「人口動態調査」「医療施設調査」、文部科学省「学校基本調査」等。原典に由来する部分については各原典の利用条件が優先されます。
> - **独立性の明示**: Japan Open Data Lab（デタマチ）は独立したオープンデータ研究プロジェクトであり、日本政府・各府省庁・地方自治体および各LLM開発元（NII 等）の公式サービス・公式見解ではありません。

---

## 公開拠点リンク

- **デタマチ 総合検証レポート（Web）**: [https://jpopendata.jp/ai-benchmarks/](https://jpopendata.jp/ai-benchmarks/)
- **特集レビュー「LLM-jp-4.1 実測レビュー」**: [https://jpopendata.jp/reading/llm-jp-4-1-review/](https://jpopendata.jp/reading/llm-jp-4-1-review/)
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
| **V05** *(固定基準)* | `v05_mcp_before_after` | `municipality-screener-mcp`（1,741市区町村×50指標）接続前後（200問）＋ ツール動作13モデル 3回反復 | **7,200 + 7,800 = 15,000推論** |
| **V06** *(固定基準)* | `v06_multihop_corp_mcp` | 国税庁13桁チェックデジット法人MCP × 自治体スクリーナーMCPの2サーバー同時接続（200問） | 13モデル = **5,200推論** |
| **V07** | `v07_causal_ablation` | `V07A` Qwen3 思考ON/OFF因果比較（1,200推論）＋ `V07B` 自社IQ4_NL公式Modelfile枠移植（600推論） | 対照 **1,800推論** |
| **V08** *(固定基準)* | `v08_kami_excel_structuring` | 統計欠損記号(`－/…/x`) vs 実数`0`、`▲/△`単位換算、和暦年度、3段結合見出し（160問） | 18モデル = **2,880推論** |
| **V09** *(固定基準)* | `v09_egov_law_longctx` | e-Gov法令API v2 現行6法令（2.5k〜18.5k字）でのただし書き・準用・Lost-in-the-Middle（120問） | 18モデル = **2,160推論** |

---

## 2. v4.0 ハイライト：NII `LLM-jp-4.1` 3モデル vs 多国籍主力OSS・前世代 `3.1`

v4.0 では国立情報学研究所（NII）の **`LLM-jp-4.1`** シリーズ3種（公式 GGUF `Q4_K_M`, `Apache-2.0`, Google Colab `NVIDIA A100-SXM4-80GB`, `llama.cpp b13404 --jinja -c 24576 -np 1 --reasoning-format auto`, `temp=0.0`, `seed=42`, 既定思考 `reasoning_effort=medium`）を追加完走させました。**勝利と制約・失敗を両面開示**しています。

| モデル | 実行環境 / 設定 | V05 MCP後 | V06 Dual-MCP | V08 神Excel | V09 法令長文 | V05 3回反復 | 主な実測所見（平均応答秒 / 失敗要因） |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`llm-jp-4.1-33b-thinking`** *(日/NII)* | `llama.cpp` 既定思考 | **99.0%** *(+71.0)* | **99.5%** *(1位)* | **100.0%** *(160/160)* | **94.17%** *(L3 86.7%)* | **100.0%** *(0揺)* | 4スイート単独1位。ただし思考応答 **14.1〜26.1秒/問**・VRAM **25,794 MiB** |
| **`llm-jp-4.1-32b-a3b-thinking`** *(日/NII MoE)* | `llama.cpp` 既定思考 | 67.5% *(+40.0)* | 77.0% *(+27.0)* | **99.38%** *(2位)* | **82.50%** *(3位)* | **100.0%** *(0揺)* | Excel・法令は高精度。V05_T3 で 24K超過 `HTTP 400`(20件)+JSON解析失敗(36件) |
| **`llm-jp-4.1-8b-thinking`** *(日/NII)* | `llama.cpp` 既定思考 | 11.5% *(-17.5)* | 60.0% *(+10.0)* | **98.75%** *(3位タイ)* | **85.83%** *(2位)* | **100.0%** *(0揺)* | Excel・法令上位だが MCP接続時にツールJSONを本文出力（`missing_answer_key` 169件） |
| **`gemma4:12b`** *(米/Google)* | `Ollama` `think=false` | **95.0%** *(+56.5)* | **99.0%** *(2位タイ)* | **98.75%** *(3位タイ)* | 80.83% *(劣化0pt)* | **100.0%** *(0揺)* | 1.1〜4.0秒/問・VRAM 9,807 MiB で全指標が高水準均衡 |
| **`自社 IQ4_NL (12B)`** *(日/デタマチ)* | `Ollama` `think=false` | 72.0% *(+36.5)* | **99.0%** *(2位タイ)* | 95.62% | **81.67%** *(4位)* | **100.0%** *(0揺)* | V05単独MCPは重み起因で-23pt敗北（V07B特定）だが Dual-MCP/長文は上位 |
| **`gpt-oss:20b`** *(米/OpenAI)* | `Ollama` `think=false` | 90.0% *(+64.0)* | **99.0%** *(2位タイ)* | 95.62% | 78.33% *(L3 70%)* | **100.0%** *(0揺)* | Dual-MCP 3.3秒/問・準用L3に強い |
| **`qwen3:32b`** *(中/Alibaba)* | `Ollama` `think=false` | 59.0% *(V07A→89%)* | 96.5% *(+46.5)* | 94.38% | 75.00% | 98.0% *(4問揺)* | V07A にて `think=true` 化で V05 89.0% (+30pt) 回復を因果証明 |
| **`llm-jp-3.1-13b-instruct4`** *(旧国産)* | `Ollama` `think=false` | — *(Tool非対応)* | — *(対象外)* | 71.88% | 14.17% *(4K切詰)* | — | 4.1 世代交代により神Excel `+28.1pt`・法令 `+80.0pt` 改善 (`p<1e-6`) |

詳細は [DETAMACHI_AI_BENCHMARKS_REPORT_v1.md](publish/DETAMACHI_AI_BENCHMARKS_REPORT_v1.md) および [llm-jp-4.1 実測レビュー記事](https://jpopendata.jp/reading/llm-jp-4-1-review/) を参照してください。

---

## 3. ディレクトリ構成と再現方法

- `datasets/`: V01〜V09 の設問CSV / JSONL / 法令マニフェスト一式
- `mcp_servers/`: V06 法人番号検証・公開224社レジストリ MCP サーバー (`v06_corp_registry_mcp.py`)
- `protocol/`: 実験プロトコル (`BENCHMARK_PROTOCOL_v1.md`)・全18モデルレジストリ (`v05_model_registry.json`, `v06_v08_v09_model_registry.json`)・Colab / llama.cpp 実行環境ログ
- `results/`: V01〜V09 監査済み `eval_records.parquet`・統計集計 CSV（※大規模・途中生成の `_checkpoints/` は配布外）
- `publish/`: 統合サマリJSON (`detamachi_summary_v1.json` v4.0.0)・分析レポート・Hugging Face Dataset Card・要約PNG 4点
- `scripts/`: 設問生成・Colabワーカー (`16_colab_llmjp41_llamacpp_worker.py` 等)・監査スクリプト (`05_audit_and_summarize.py`)・Kaggle パッケージ生成 (`17_build_kaggle_dataset_v40.py`)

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
  title     = {Detamachi AI Open Benchmarks Suite v4.0 (V01-V09: Static + Live MCP + Causal Ablation + Dual-MCP + Kami-Excel + e-Gov Law Long-Context / Full 18 Models incl. LLM-jp-4.1)},
  author    = {Japan Open Data Lab},
  year      = {2026},
  url       = {https://jpopendata.jp/ai-benchmarks/},
  license   = {CC-BY-4.0}
}
```
