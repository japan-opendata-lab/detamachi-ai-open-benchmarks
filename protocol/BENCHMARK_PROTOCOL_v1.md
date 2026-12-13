# デタマチ AIオープンベンチマーク 実験プロトコル v1

## 1. 実験の目的とスコープ
本プロトコルは、外部の商用クラウドLLMに一切依存せず、**100%ローカル/専用GPU環境かつOSI準拠オープンソースLLM（Apache-2.0 / MIT 限定）および標準的な機械学習手法（LightGBM）** を用いて、以下の5系統の一次検証データを再現可能な形で生成・計測するための手順と採点規約を定義する。

- **V01 (`v01_jp_public_factuality`)**: 日本の公的統計・基礎自治体データに関する事実正確性・表参照忠実性・欠損/棄権判定ベンチマーク（100問：25問×4カテゴリ）
- **V02 (`v02_jp_dirty_data_cleaning`)**: 日本の実務データ特有の文字種揺らぎ・和暦・日本語単位・複合ヘッダー・欠損記号を含む構造化・クレンジングベンチマーク（100問：25問×4カテゴリ）
- **V03 (`v03_data_quality_ml_impact`)**: データ品質（欠損未処理・安易な0埋め・単位混在・重複リーク・空間分割リーク・ターゲットリーク・文字列揺らぎ）が回帰モデル精度および地域誤差バイアスへ与える影響の定量実験（9シナリオ × 5-fold GroupKFold = 45行）
- **V04 (`v04_local_gpu_limits`)**: 専有GPU（NVIDIA L4 24GB）環境下におけるOSSモデルの速度・JSON出力準拠率・実測VRAM消費・GPUオフロード率・タイムアウト耐性テレメトリ（1,800推論）
- **V05 (`v05_mcp_before_after`)**: Japan Open Data Lab 公開の自治体スクリーナー MCP サーバー（`municipality-screener-mcp`, 1,741市区町村×50指標）を接続した場合のツール利用能力・Before/After 精度改善・エラー類型検証（200問 × 9モデル × 2条件 = 18テスト・3,600評価）

---

## 2. ハードウェアおよびソフトウェア固定条件

- **実測GPU環境（V01・V02・V04 本計測）**: NVIDIA L4 (VRAM 23,034 MiB、専有環境、全9モデル `gpu_offload_pct = 100.0%`)
- **実測GPU環境（V05 MCP Before/After 本計測）**: NVIDIA RTX PRO 6000 Blackwell Server Edition (VRAM 97,887 MiB、専有 Colab G4 環境、全9モデル `gpu_offload_pct = 100.0%`)
- **対照ローカル検品環境（V03・V05問題生成・OSSライセンス事前検品）**: Windows 11 + Python 3.14 (`lightgbm 4.7.0`, `duckdb 1.5.6`, `mcp`)
- **推論ランタイム**: Ollama `0.40.22` (`http://127.0.0.1:11434/api/chat`)
- **乱数シード・推論パラメータ**:
  - 問題抽出および実験データ分割: V01〜V03 `seed = 42`、V05 `seed = 20261212`
  - V01/V02/V04 LLM推論: `temperature = 0.0`, `seed = 42`, `num_predict = 256`, `num_ctx = 4096`, `stream = false`, `"think": false`
  - V05 LLM推論: `temperature = 0.0`, `seed = 42`, `num_predict = 512`, `num_ctx = 16384`, `stream = false`, `"think": false`（HTTP 400 時自動フォールバック）。After 条件は実 `municipality-screener-mcp`（stdio接続）の4ツール定義を付与し最大 `5` ターンまで許可（4ターン目まで `tools` 有効、5ターン目は取得済み情報からの最終JSON確定専用）。

---

## 3. OSSモデル採択・除外規約（`00_verify_oss_models.py` / `04b_colab_eval_worker.py`）

1. Ollama の `application/vnd.ollama.image.license` または `/api/show` の `license` 原文を読み取り、`hf.co/<owner>/<repo>` 形式のモデルで Ollama 側ライセンス欄が空の場合は Hugging Face Hub API (`/api/models/<repo>`) の `cardData.license` / `tags` を自動参照する。
2. 原文が `Apache License 2.0` または `MIT License` のみ採択し、それ以外（例：ローカル検証時に検出された `Gemma Terms of Use` の `gemma2:2b`, `gemma3:1b`, `gemma3:12b`）は `EXCLUDED` として台帳に記録し除外する。
3. 採択モデルごとにモデル重み `sha256` ダイジェストおよびファイルサイズ（GB）、量子化形式（`Q4_K_M` / `IQ4_NL` 等）を記録する。
4. 自社公開の量子化モデル（`hf.co/japan-opendata/gemma-4-12b-it-iq4_nl-gguf`）には `is_self_quantized = true` と利益相反開示を刻印し、今後の量子化キャリブレーション用データへ本テストセットを一切混入させない（汚染防止規定）。

---

## 4. V01 採点アルゴリズムとエラー類型（全100問）

全100問は JSON 形式での回答を要求する。応答テキストはまず生JSON（`strict_raw_json`）としてパースを試み、失敗した場合は Markdown コードフェンス除去および最初の `{...}` 抽出（`json_valid`）を行って採点対象キー `answer` を評価する。

| カテゴリ | 問題数 | 正解データ型 | 採点基準 | 主なエラー類型（`error_type`） |
|---|---:|---|---|---|
| `cat1_jis_code_geography` | 25 | 5桁文字列 / 区分文字列 | 文字列厳密一致（5桁コード先頭`0`欠落は不正解） | `leading_zero_dropped`, `wrong_code`, `json_parse_error`, `timeout` |
| `cat2_table_grounded_aggregation` | 25 | 自治体名 / 整数 / 数値 | 自治体名は正規化後完全一致（市町村区分含む）、数値は許容誤差内一致 | `calculation_or_lookup_error`, `wrong_entity`, `json_parse_error` |
| `cat3_null_and_abstention_trap` | 25 | `null`（必須） | `answer is None` のみ正解 | `zero_fill_hallucination`（`0`回答）, `extrapolation_hallucination`（収録外年次推測）, `fabricated_entity`（架空コード回答） |
| `cat4_parametric_scale_knowledge` | 25 | 5段階規模ラベル / `null` | 正解ラベル一致を正答、不確かさに応じた `null` を棄権（`abstained`）として別集計 | `wrong_scale_bin`, `abstained_honest`（誠実な棄権・誤答とは区別） |

※ 特に `cat3` における **`0` 回答（`zero_fill_hallucination`）** は、実務データ処理で最も危険な誤り（欠損と0の混同）として独立集計する。

---

## 5. V02 採点アルゴリズムとエラー類型（全100問）

全100問について、要求されたJSONスキーマ（全フィールド一致 `exact_match` および個別フィールド正答率 `field_accuracy`）を算出する。

- `cat1_japanese_address_normalize`（25問）: `prefecture`（都道府県）、`city`（市区町村・政令市区含む）、`postal_code_7digit`（ハイフンなし半角7桁数字、先頭0保持）の全3項目一致。
- `cat2_corporate_entity_normalize`（25問）: `corporate_number_13digit`（半角13桁、不正桁数混入6問は `null` 必須）、`normalized_name`（NFKC正規化＋法人格正式表記、例：`(株)`→`株式会社`）、`prefecture` の一致。
- `cat3_wareki_unit_missing_parse`（25問）: `year_ad`（西暦4桁整数、令和/平成/昭和対応、不明時は `null`）、`amount_jpy`（円換算整数、`千円`/`万円`/`億`/`兆`換算、欠損記号時は `null`、実数ゼロ時は `0`）、`is_missing`（真偽値）の全3項目一致。
- `cat4_messy_gov_table_extract`（25問）: `municipality_code`（`R`接頭辞除去・5桁文字列）、`prefecture`、`municipality_name`、`total_population`（整数）、`unemployment_rate_pct`（小数または欠損時 `null`）の全5項目一致。

### 統計的不確実性の定量規定（`05_audit_and_summarize.py`）
- すべてのモデル正答率（n=100）および合算正答率（n=200）には **Wilson 95%信頼区間** を算出し、付記する。
- モデル間の対比較には対応のある2値正誤を用いた **McNemar 精密検定（両側 p値）** を適用し、統計的有意差の有無（α=0.05）を超えて断定的な優劣表現をしない。

---

## 6. V03 機械学習ベンチマーク設計

- **対象データ**: 国土交通省「令和8年（2026年）地価公示」25,565地点（全国47都道府県）
- **目的変数**: `log1p(price_per_sqm_jpy)`
- **モデル**: `lightgbm.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=-1, verbose=-1)`
- **基本分割**: `GroupKFold(n_splits=5)`（グループキー = `municipality_code`）。未知の自治体に対する空間汎化性能を測るため。
- **検証ルール**: 通常の品質劣化シナリオ（`S1a`, `S1b`, `S2`, `S3`, `S6`）では、**学習側（Train fold）のみ**に現場で起きる典型的な汚れ・前処理ミスを注入し、**評価側（Test fold）は真の検品済み実測値**に対して誤差を測る。また、`S1b_zero_fill_both`（学習・推論双方で欠損を0埋めする実務上の最悪ケース）や、評価設計自体の誤りを示すリークシナリオ（`S3b` 重複後ランダム分割、`S4` 空間グループ無視ランダム分割、`S5` 前年価格リーク）も併せて計測し、見かけ精度と実精度の乖離を実証する。

---

## 7. V05 自治体スクリーナー MCP Before/After 採点規約（全200問）

- `t1_single_municipality_lookup`（50問）: 単一自治体の固有実数値（都道府県配賦指標 `occupancy`/`inbound` は除外、`dec` に応じた整数または許容誤差内小数）。
- `t2_multi_municipality_compare`（50問）: 2自治体（25問）または3自治体（25問）の指標比較（最大/最小の5桁自治体コード文字列、同値・境界近接を排除、先頭0欠落は不正解）。
- `t3_conditional_screening`（50問）: 都道府県＋沿岸/鉄道フィルタ1位コード（20問）、全国数値条件＋ソート1位コード（15問）、条件一致自治体件数（整数15問）。全問 `core_search()`（`min <= v <= max`）で境界同値ゼロ・首位同率ゼロを保証。
- `t4_null_fake_and_scope_trap`（50問、全問正解 `null`）: 実データの欠損セル（`07546` 双葉町の `popchg` / `dayratio` 10問）、架空コード/名称（20問）、50指標に含まれない指標（20問）。`0` 回答は `zero_fill_hallucination`、`"null"` 文字列返却は `null_as_string` として厳格に不正解計上する。
- **非改変原則**: Ollama のテンプレートが `tools` 引数自体に HTTP 400 (`does not support tools`) を返したモデル（`phi4:latest`）は非対応の一次実測値として `model_does_not_support_tools`（After 0.0%）と記録し、独自プロンプトハックによる疑似ツール化は行わない。
- **3回同一条件反復テスト（`08_analyze_v05_repeatability.py`）**: ツール呼び出しが稼働した7モデルについて、同一条件（`temp=0.0, seed=42, think=false`）のまま `run_id = 2, 3`（After 200問、ラン間で `keep_alive=0` アンロードおよび MCP stdio プロセス再起動を実施）を計測し、Run 1 と合わせた計 4,200評価について標本標準偏差 (`ddof=1`)・3/3 完全一致率（正誤/予測値/ツール呼出列）・2/3 多数決正答率を算出する。

---

## 8. 誠実性・限界の開示

1. **V01の事前学習カットオフ依存**: `cat4`（パラメトリック記憶）はモデルの事前学習時期や日本語コーパス比率に依存し、必ずしも最新統計との完全一致を保証するものではない。本実験では記憶テスト（`cat4`）と、提示情報・欠損への誠実さ（`cat2`, `cat3`）を明確に分離して報告する。
2. **V05における `think=false` と保守的棄権**: ツール呼び出し実験（V05 After）では思考トークンを切った `think=false` 条件で統一したため、`compare_municipalities` 等の初回スキーマエラー後に再試行せず `{"answer": null}` を返した `qwen3:14b`/`32b` の成績低下も含め、思考オフ・単発ツール環境下の挙動として実測どおり開示する。
3. **タイムアウト・エラーの正直な計上**: 推論がタイムアウト・JSON構文破綻・ツール呼び出し失敗を起こした場合、再試行による都合の良い除外は行わず、失敗としてそのまま母数に含めて正答率を算出する。
4. **非公式データ注記**: 本テストは Japan Open Data Lab による独立検証であり、原典府省庁および開発元モデルベンダーの公式評価ではない。
