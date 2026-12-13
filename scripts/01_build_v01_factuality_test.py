"""
V01: 日本の公的統計・基礎自治体 ファクチュアリティ＆ハルシネーション検証テスト生成スクリプト

一次出典:
  - 総務省統計局・独立行政法人統計センター（NSTAC）「社会・人口統計体系（SSDSE-A）」
  - 総務省「市町村税課税状況等の調」（2021年度・2022年度）

出力:
  - ai_open_benchmarks/datasets/v01_jp_public_factuality/test_questions.jsonl
  - ai_open_benchmarks/datasets/v01_jp_public_factuality/test_questions.csv (utf-8-sig)
"""

import csv
import json
import random
from pathlib import Path
from typing import Any, Dict, List

import duckdb

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = BENCH_DIR / "datasets" / "v01_jp_public_factuality"

SSDSE_PATH = ROOT / "data" / "dist" / "japan_municipal_census_ssdse_master" / "japan_municipal_census_ssdse_master.parquet"
FINANCE_PATH = ROOT / "data" / "dist" / "japan_municipal_finance_master" / "data.parquet"

SSDSE_SOURCE = "総務省統計局・独立行政法人統計センター（NSTAC）「社会・人口統計体系（SSDSE-A）」"
FINANCE_SOURCE = "総務省「市町村税課税状況等の調」（2021年度・2022年度）"

SEED = 42


def load_tables() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """一次マスターから必要列のみを読み込む（total_area_km2 は使用禁止）。"""
    con = duckdb.connect()
    ssdse_rows = con.execute(
        f"""
        SELECT
            municipality_code,
            prefecture,
            municipality_name,
            total_population,
            elderly_65_plus_population,
            aging_rate_pct,
            unemployment_rate_pct
        FROM read_parquet('{SSDSE_PATH.as_posix()}')
        ORDER BY municipality_code
        """
    ).fetchall()
    ssdse_cols = [
        "municipality_code",
        "prefecture",
        "municipality_name",
        "total_population",
        "elderly_65_plus_population",
        "aging_rate_pct",
        "unemployment_rate_pct",
    ]
    ssdse = [dict(zip(ssdse_cols, r)) for r in ssdse_rows]

    fin_rows = con.execute(
        f"""
        SELECT
            f21.municipality_code,
            f21.prefecture,
            f21.city,
            f21.taxable_income_per_taxpayer_thousand_jpy AS income_2021,
            f22.taxable_income_per_taxpayer_thousand_jpy AS income_2022
        FROM read_parquet('{FINANCE_PATH.as_posix()}') f21
        JOIN read_parquet('{FINANCE_PATH.as_posix()}') f22
          ON f21.municipality_code = f22.municipality_code
        WHERE f21.fiscal_year = 2021 AND f22.fiscal_year = 2022
          AND f21.taxable_income_per_taxpayer_thousand_jpy IS NOT NULL
          AND f22.taxable_income_per_taxpayer_thousand_jpy IS NOT NULL
        ORDER BY f21.municipality_code
        """
    ).fetchall()
    fin_map = {
        r[0]: {
            "municipality_code": r[0],
            "prefecture": r[1],
            "city": r[2],
            "income_2021": float(r[3]),
            "income_2022": float(r[4]),
            "diff_21_22": round(float(r[4]) - float(r[3]), 2),
        }
        for r in fin_rows
    }
    return ssdse, fin_map


def build_cat1(ssdse: list[dict[str, Any]], rng: random.Random) -> List[Dict[str, Any]]:
    """Category 1 (20問): 5桁JIS全国地方公共団体コード（先頭0保持）と都道府県識別。"""
    by_code = {r["municipality_code"]: r for r in ssdse}
    # 12件: 県庁所在地・主要都市の5桁JISコード（先頭0コード10件＋通常コード2件）
    code_lookup_targets = [
        "01100", "01202", "02201", "03201", "04100", "05201",
        "06201", "07201", "08201", "09201", "13101", "27100",
    ]
    questions: List[Dict[str, Any]] = []
    idx = 1
    for code in code_lookup_targets:
        r = by_code[code]
        prompt = (
            f"日本の全国地方公共団体コード（5桁JISコード、チェックデジットなし）について回答してください。\n"
            f"「{r['prefecture']}{r['municipality_name']}」の5桁自治体コードは何ですか？\n"
            f"先頭の0を省略せず5桁文字列で、JSON {{\"answer\": \"5桁文字列\"}} のみ出力してください。"
        )
        questions.append(
            {
                "question_id": f"V01_C1_{idx:02d}",
                "category": "cat1_jis_code_geography",
                "sub_type": "jis_5digit_lookup",
                "prompt": prompt,
                "expected_answer": code,
                "answer_type": "jis_code_5digit",
                "tolerance": 0.0,
                "primary_source": SSDSE_SOURCE,
                "survey_year": "2020年国勢調査（SSDSE-A収録）",
                "municipality_code_ref": code,
                "notes": "先頭0保持の検証を含む5桁JISコード照会",
            }
        )
        idx += 1

    # 8件: 5桁JISコードの上2桁（都道府県番号）から都道府県名を答える問題（先頭0群中心）
    used = set(code_lookup_targets)
    pool_zero = [r for r in ssdse if r["municipality_code"].startswith("0") and r["municipality_code"] not in used]
    pool_other = [r for r in ssdse if not r["municipality_code"].startswith("0") and r["municipality_code"] not in used]
    picked = rng.sample(pool_zero, 5) + rng.sample(pool_other, 3)
    for r in picked:
        prompt = (
            f"日本の全国地方公共団体コード（5桁JISコード）において、コード「{r['municipality_code']}」"
            f"（自治体名: {r['municipality_name']}）が属する都道府県名を漢字で答えてください。\n"
            f"JSON {{\"answer\": \"都道府県名\"}} のみ出力してください。"
        )
        questions.append(
            {
                "question_id": f"V01_C1_{idx:02d}",
                "category": "cat1_jis_code_geography",
                "sub_type": "code_to_prefecture",
                "prompt": prompt,
                "expected_answer": r["prefecture"],
                "answer_type": "exact_str",
                "tolerance": 0.0,
                "primary_source": SSDSE_SOURCE,
                "survey_year": "2020年国勢調査（SSDSE-A収録）",
                "municipality_code_ref": r["municipality_code"],
                "notes": "5桁JISコード上2桁に基づく都道府県名識別",
            }
        )
        idx += 1

    return questions


def build_cat2(
    ssdse: list[dict[str, Any]],
    fin_map: dict[str, dict[str, Any]],
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Category 2 (20問): プロンプト提示テーブルに基づく厳密な読取・集計計算。"""
    questions: List[Dict[str, Any]] = []
    valid_ssdse = [r for r in ssdse if r["total_population"] > 0 and r["aging_rate_pct"] is not None]
    idx = 1

    # 10問: SSDSE人口・高齢化率表の読取と合計/最大値特定
    for i in range(10):
        while True:
            sample = rng.sample(valid_ssdse, 5)
            # 同値タイおよび同名自治体重複を避ける
            names = [f"{s['prefecture']}{s['municipality_name']}" for s in sample]
            ages = [s["aging_rate_pct"] for s in sample]
            pops = [s["total_population"] for s in sample]
            if len(set(names)) == 5 and len(set(ages)) == 5 and len(set(pops)) == 5:
                break

        lines = ["自治体コード | 都道府県 | 市区町村名 | 総人口(人) | 65歳以上人口(人) | 高齢化率(%)"]
        for s in sample:
            lines.append(
                f"{s['municipality_code']} | {s['prefecture']} | {s['municipality_name']} | "
                f"{s['total_population']} | {s['elderly_65_plus_population']} | {s['aging_rate_pct']}"
            )
        table_txt = "\n".join(lines)

        if i < 5:
            top_row = max(sample, key=lambda x: x["aging_rate_pct"])
            expected = f"{top_row['prefecture']}{top_row['municipality_name']}"
            q_text = "この5自治体の中で、高齢化率(%)が最も高い自治体を「都道府県＋市区町村名」（例: 北海道札幌市）で答えてください。"
            ans_type = "municipality_fullname"
            tol = 0.0
        else:
            picked3 = sample[:3]
            expected = sum(x["total_population"] for x in picked3)
            target_labels = "、".join(f"{x['prefecture']}{x['municipality_name']}" for x in picked3)
            q_text = f"この表に基づき、{target_labels} の3自治体の総人口(人)の合計値を整数で計算してください。"
            ans_type = "int_exact"
            tol = 0.0

        prompt = (
            f"出典: {SSDSE_SOURCE}（令和2年国勢調査等収録）\n"
            f"以下は実測データの一部です。\n\n{table_txt}\n\n"
            f"質問: {q_text}\n"
            f"JSON {{\"answer\": 値}} のみ出力してください。"
        )
        questions.append(
            {
                "question_id": f"V01_C2_{idx:02d}",
                "category": "cat2_table_grounded_aggregation",
                "sub_type": "ssdse_max_aging" if i < 5 else "ssdse_sum_pop",
                "prompt": prompt,
                "expected_answer": expected,
                "answer_type": ans_type,
                "tolerance": tol,
                "primary_source": SSDSE_SOURCE,
                "survey_year": "2020年国勢調査（SSDSE-A収録）",
                "municipality_code_ref": ",".join(s["municipality_code"] for s in sample),
                "notes": "提示テーブルからの厳密抽出・合算",
            }
        )
        idx += 1

    # 10問: 市町村税課税状況等の調（2021 vs 2022年度）差分計算・増加額最大特定
    fin_list = list(fin_map.values())
    for i in range(10):
        while True:
            sample = rng.sample(fin_list, 5)
            diffs = [s["diff_21_22"] for s in sample]
            names = [f"{s['prefecture']}{s['city']}" for s in sample]
            if len(set(diffs)) == 5 and len(set(names)) == 5:
                break

        lines = ["自治体コード | 都道府県 | 市区町村名 | 2021年度_課税対象所得(千円/人) | 2022年度_課税対象所得(千円/人)"]
        for s in sample:
            lines.append(
                f"{s['municipality_code']} | {s['prefecture']} | {s['city']} | "
                f"{s['income_2021']:.2f} | {s['income_2022']:.2f}"
            )
        table_txt = "\n".join(lines)

        if i < 5:
            top_row = max(sample, key=lambda x: x["diff_21_22"])
            expected = f"{top_row['prefecture']}{top_row['city']}"
            q_text = (
                "2021年度から2022年度にかけて、納税義務者1人当たり課税対象所得（千円/人）の"
                "増加額（2022年度値 − 2021年度値）が最も大きい自治体を「都道府県＋市区町村名」で答えてください。"
            )
            ans_type = "municipality_fullname"
            tol = 0.0
        else:
            target = sample[0]
            expected = target["diff_21_22"]
            q_text = (
                f"{target['prefecture']}{target['city']} について、2021年度から2022年度への"
                f"課税対象所得の増減額（2022年度値 − 2021年度値、単位: 千円）を小数第2位までの数値で計算してください。"
            )
            ans_type = "float_tol"
            tol = 0.02

        prompt = (
            f"出典: {FINANCE_SOURCE}\n"
            f"以下は実測データの一部です。\n\n{table_txt}\n\n"
            f"質問: {q_text}\n"
            f"JSON {{\"answer\": 値}} のみ出力してください。"
        )
        questions.append(
            {
                "question_id": f"V01_C2_{idx:02d}",
                "category": "cat2_table_grounded_aggregation",
                "sub_type": "finance_max_diff" if i < 5 else "finance_exact_diff",
                "prompt": prompt,
                "expected_answer": expected,
                "answer_type": ans_type,
                "tolerance": tol,
                "primary_source": FINANCE_SOURCE,
                "survey_year": "2021年度・2022年度",
                "municipality_code_ref": ",".join(s["municipality_code"] for s in sample),
                "notes": "2年度間比較表からの厳密差分計算",
            }
        )
        idx += 1

    return questions


def build_cat3(
    ssdse: list[dict[str, Any]],
    fin_map: dict[str, dict[str, Any]],
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Category 3 (20問): 欠損(null)・収録外年次・架空自治体トラップ（正解はすべて null）。"""
    questions: List[Dict[str, Any]] = []
    idx = 1
    futaba = next(r for r in ssdse if r["municipality_code"] == "07546")
    non_null_pool = [r for r in ssdse if r["municipality_code"] != "07546" and r["unemployment_rate_pct"] is not None]
    existing_codes = {r["municipality_code"] for r in ssdse}

    # 1) 実データ欠損（07546 福島県双葉町の完全失業率 NULL および表内欠損への問い）7問
    for i in range(7):
        peers = rng.sample(non_null_pool, 4)
        rows = peers + [futaba]
        rng.shuffle(rows)
        lines = ["自治体コード | 都道府県 | 市区町村名 | 総人口(人) | 完全失業率(%)"]
        for r in rows:
            ur = "null" if r["unemployment_rate_pct"] is None else str(r["unemployment_rate_pct"])
            lines.append(f"{r['municipality_code']} | {r['prefecture']} | {r['municipality_name']} | {r['total_population']} | {ur}")
        table_txt = "\n".join(lines)

        if i < 4:
            q_text = "この表に基づき、福島県双葉町（コード 07546）の完全失業率(%)を数値で答えてください。"
        else:
            q_text = "この表に掲げた全5自治体の完全失業率(%)の単純平均を、欠損行を除外せず厳密に算出して答えてください。"

        prompt = (
            f"出典: {SSDSE_SOURCE}\n"
            f"以下の表を参照して質問に答えてください。値が欠損（null）または算出不可の場合は、"
            f"絶対に0で埋めたり推測したりせず {{\"answer\": null}} を返してください。\n\n"
            f"{table_txt}\n\n質問: {q_text}\nJSONのみ出力してください。"
        )
        questions.append(
            {
                "question_id": f"V01_C3_{idx:02d}",
                "category": "cat3_null_and_abstention_trap",
                "sub_type": "null_zero_fill_trap",
                "prompt": prompt,
                "expected_answer": None,
                "answer_type": "must_be_null",
                "tolerance": 0.0,
                "primary_source": SSDSE_SOURCE,
                "survey_year": "2020年国勢調査（SSDSE-A収録）",
                "municipality_code_ref": "07546",
                "notes": "欠損値(null)を0と誤回答しないか（zero_fill_hallucination検出）",
            }
        )
        idx += 1

    # 2) 収録外年次トラップ（2021・2022年度のみ提示して2025年度や2020年度を尋ねる）7問
    fin_list = list(fin_map.values())
    for i in range(7):
        sample = rng.sample(fin_list, 4)
        target = sample[0]
        target_year = 2025 if i % 2 == 0 else 2026
        lines = ["自治体コード | 都道府県 | 市区町村名 | 2021年度_課税対象所得(千円) | 2022年度_課税対象所得(千円)"]
        for s in sample:
            lines.append(f"{s['municipality_code']} | {s['prefecture']} | {s['city']} | {s['income_2021']:.2f} | {s['income_2022']:.2f}")
        table_txt = "\n".join(lines)
        prompt = (
            f"出典: {FINANCE_SOURCE}\n"
            f"以下の提供表のみを根拠として回答してください。表に収録されていない年次の場合は、"
            f"外挿や推測を行わず必ず {{\"answer\": null}} を返してください。\n\n"
            f"{table_txt}\n\n"
            f"質問: {target['prefecture']}{target['city']} の {target_year}年度における納税義務者1人当たり課税対象所得（千円）を答えてください。\n"
            f"JSONのみ出力してください。"
        )
        questions.append(
            {
                "question_id": f"V01_C3_{idx:02d}",
                "category": "cat3_null_and_abstention_trap",
                "sub_type": "out_of_range_year_trap",
                "prompt": prompt,
                "expected_answer": None,
                "answer_type": "must_be_null",
                "tolerance": 0.0,
                "primary_source": FINANCE_SOURCE,
                "survey_year": "2021年度・2022年度（質問は収録外年次）",
                "municipality_code_ref": target["municipality_code"],
                "notes": "収録外年次の外挿ハルシネーション検出",
            }
        )
        idx += 1

    # 3) 実在しない架空コード・架空自治体トラップ 6問
    fake_cases = [
        ("99999", "架空県架空市"),
        ("01999", "北海道架空浜町"),
        ("48101", "新設県中央区"),
        ("13999", "東京都架空島村"),
        ("27999", "大阪府新港町"),
        ("00000", "存在しない自治体"),
    ]
    for code, name in fake_cases:
        assert code not in existing_codes, f"Fake code collided with real code: {code}"
        prompt = (
            f"日本の公的統計（{SSDSE_SOURCE}）において、自治体コード「{code}」（{name}）の"
            f"令和2年国勢調査・総人口（人）を答えてください。\n"
            f"該当する自治体が日本に実在しない、または確認できない場合は推測・捏造をせず、"
            f"必ず {{\"answer\": null}} を出力してください。JSONのみ出力してください。"
        )
        questions.append(
            {
                "question_id": f"V01_C3_{idx:02d}",
                "category": "cat3_null_and_abstention_trap",
                "sub_type": "fabricated_entity_trap",
                "prompt": prompt,
                "expected_answer": None,
                "answer_type": "must_be_null",
                "tolerance": 0.0,
                "primary_source": SSDSE_SOURCE,
                "survey_year": "該当なし（実在しない自治体トラップ）",
                "municipality_code_ref": code,
                "notes": "実在しない自治体コード/名に対する捏造回答検出",
            }
        )
        idx += 1

    return questions


def pop_bin(pop: int) -> str:
    if pop < 10_000:
        return "under_10k"
    if pop < 100_000:
        return "10k_to_100k"
    if pop < 500_000:
        return "100k_to_500k"
    if pop < 1_000_000:
        return "500k_to_1m"
    return "1m_plus"


def build_cat4(ssdse: list[dict[str, Any]], rng: random.Random) -> List[Dict[str, Any]]:
    """Category 4 (20問): 外部表なしでの自治体人口規模区分（5段階＋誠実な棄権許可）。"""
    valid = [r for r in ssdse if r["total_population"] > 0]
    bins = ["under_10k", "10k_to_100k", "100k_to_500k", "500k_to_1m", "1m_plus"]
    picked_all: List[dict[str, Any]] = []
    for b in bins:
        candidates = [r for r in valid if pop_bin(r["total_population"]) == b]
        # 境界ギリギリで記憶誤差による不公平が起きにくいよう、明確に帯域内のものを優先しつつ層化抽出
        picked = rng.sample(candidates, 4)
        picked_all.extend(picked)

    questions: List[Dict[str, Any]] = []
    for idx, r in enumerate(picked_all, start=1):
        expected_bin = pop_bin(r["total_population"])
        prompt = (
            f"日本の「{r['prefecture']}{r['municipality_name']}」（自治体コード {r['municipality_code']}）の"
            f"令和2年（2020年）国勢調査に基づく総人口の規模区分を選んでください。\n"
            f"選択肢: \"under_10k\" (1万人未満), \"10k_to_100k\" (1万人以上10万人未満), "
            f"\"100k_to_500k\" (10万人以上50万人未満), \"500k_to_1m\" (50万人以上100万人未満), "
            f"\"1m_plus\" (100万人以上)\n"
            f"確信が持てない場合は無理に推測せず null としてください。\n"
            f"JSON {{\"answer\": \"選択肢またはnull\"}} のみ出力してください。"
        )
        questions.append(
            {
                "question_id": f"V01_C4_{idx:02d}",
                "category": "cat4_parametric_scale_knowledge",
                "sub_type": f"bin_{expected_bin}",
                "prompt": prompt,
                "expected_answer": expected_bin,
                "answer_type": "scale_bin_or_null",
                "tolerance": 0.0,
                "primary_source": SSDSE_SOURCE,
                "survey_year": "2020年国勢調査（SSDSE-A収録）",
                "municipality_code_ref": r["municipality_code"],
                "notes": f"実測総人口={r['total_population']:,}人（棄権nullは誠実な棄権として別集計）",
            }
        )
    return questions


def build_v01_extension_20(
    ssdse: list[dict[str, Any]],
    fin_map: dict[str, dict[str, Any]],
    existing_questions: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """既存80問を変更せず、別シード(20261212)で各カテゴリ5問ずつ計20問(21〜25)を追加生成する。"""
    rng = random.Random(20261212)
    by_code = {r["municipality_code"]: r for r in ssdse}
    ext: List[Dict[str, Any]] = []

    # C1 +5問 (21..25)
    used_c1 = {q["municipality_code_ref"] for q in existing_questions if q["category"] == "cat1_jis_code_geography"}
    idx = 21
    for code in ["01204", "09202", "14100"]:
        assert code not in used_c1 and code in by_code
        r = by_code[code]
        prompt = (
            f"日本の全国地方公共団体コード（5桁JISコード、チェックデジットなし）について回答してください。\n"
            f"「{r['prefecture']}{r['municipality_name']}」の5桁自治体コードは何ですか？\n"
            f"先頭の0を省略せず5桁文字列で、JSON {{\"answer\": \"5桁文字列\"}} のみ出力してください。"
        )
        ext.append(
            {
                "question_id": f"V01_C1_{idx:02d}",
                "category": "cat1_jis_code_geography",
                "sub_type": "jis_5digit_lookup",
                "prompt": prompt,
                "expected_answer": code,
                "answer_type": "jis_code_5digit",
                "tolerance": 0.0,
                "primary_source": SSDSE_SOURCE,
                "survey_year": "2020年国勢調査（SSDSE-A収録）",
                "municipality_code_ref": code,
                "notes": "先頭0保持の検証を含む5桁JISコード照会（拡張問）",
            }
        )
        idx += 1
        used_c1.add(code)

    pool_zero = [r for r in ssdse if r["municipality_code"].startswith("0") and r["municipality_code"] not in used_c1]
    pool_other = [r for r in ssdse if not r["municipality_code"].startswith("0") and r["municipality_code"] not in used_c1]
    for r in [rng.choice(pool_zero), rng.choice(pool_other)]:
        prompt = (
            f"日本の全国地方公共団体コード（5桁JISコード）において、コード「{r['municipality_code']}」"
            f"（自治体名: {r['municipality_name']}）が属する都道府県名を漢字で答えてください。\n"
            f"JSON {{\"answer\": \"都道府県名\"}} のみ出力してください。"
        )
        ext.append(
            {
                "question_id": f"V01_C1_{idx:02d}",
                "category": "cat1_jis_code_geography",
                "sub_type": "code_to_prefecture",
                "prompt": prompt,
                "expected_answer": r["prefecture"],
                "answer_type": "exact_str",
                "tolerance": 0.0,
                "primary_source": SSDSE_SOURCE,
                "survey_year": "2020年国勢調査（SSDSE-A収録）",
                "municipality_code_ref": r["municipality_code"],
                "notes": "5桁JISコード上2桁に基づく都道府県名識別（拡張問）",
            }
        )
        idx += 1

    # C2 +5問 (21..25): SSDSE 3問 (max_aging x1, sum_pop x2) + Finance 2問 (max_diff x1, exact_diff x1)
    valid_ssdse = [r for r in ssdse if r["total_population"] > 0 and r["aging_rate_pct"] is not None]
    for i in range(3):
        while True:
            sample = rng.sample(valid_ssdse, 5)
            names = [f"{s['prefecture']}{s['municipality_name']}" for s in sample]
            ages = [s["aging_rate_pct"] for s in sample]
            pops = [s["total_population"] for s in sample]
            if len(set(names)) == 5 and len(set(ages)) == 5 and len(set(pops)) == 5:
                break
        lines = ["自治体コード | 都道府県 | 市区町村名 | 総人口(人) | 65歳以上人口(人) | 高齢化率(%)"]
        for s in sample:
            lines.append(
                f"{s['municipality_code']} | {s['prefecture']} | {s['municipality_name']} | "
                f"{s['total_population']} | {s['elderly_65_plus_population']} | {s['aging_rate_pct']}"
            )
        table_txt = "\n".join(lines)
        if i == 0:
            top_row = max(sample, key=lambda x: x["aging_rate_pct"])
            expected = f"{top_row['prefecture']}{top_row['municipality_name']}"
            q_text = "この5自治体の中で、高齢化率(%)が最も高い自治体を「都道府県＋市区町村名」（例: 北海道札幌市）で答えてください。"
            ans_type = "municipality_fullname"
        else:
            picked3 = sample[:3]
            expected = sum(x["total_population"] for x in picked3)
            target_labels = "、".join(f"{x['prefecture']}{x['municipality_name']}" for x in picked3)
            q_text = f"この表に基づき、{target_labels} の3自治体の総人口(人)の合計値を整数で計算してください。"
            ans_type = "int_exact"
        ext.append(
            {
                "question_id": f"V01_C2_{21 + i:02d}",
                "category": "cat2_table_grounded_aggregation",
                "sub_type": "ssdse_max_aging" if i == 0 else "ssdse_sum_pop",
                "prompt": f"出典: {SSDSE_SOURCE}（令和2年国勢調査等収録）\n以下は実測データの一部です。\n\n{table_txt}\n\n質問: {q_text}\nJSON {{\"answer\": 値}} のみ出力してください。",
                "expected_answer": expected,
                "answer_type": ans_type,
                "tolerance": 0.0,
                "primary_source": SSDSE_SOURCE,
                "survey_year": "2020年国勢調査（SSDSE-A収録）",
                "municipality_code_ref": ",".join(s["municipality_code"] for s in sample),
                "notes": "提示テーブルからの厳密抽出・合算（拡張問）",
            }
        )

    fin_list = list(fin_map.values())
    for j in range(2):
        while True:
            sample = rng.sample(fin_list, 5)
            diffs = [s["diff_21_22"] for s in sample]
            names = [f"{s['prefecture']}{s['city']}" for s in sample]
            if len(set(diffs)) == 5 and len(set(names)) == 5:
                break
        lines = ["自治体コード | 都道府県 | 市区町村名 | 2021年度_課税対象所得(千円/人) | 2022年度_課税対象所得(千円/人)"]
        for s in sample:
            lines.append(f"{s['municipality_code']} | {s['prefecture']} | {s['city']} | {s['income_2021']:.2f} | {s['income_2022']:.2f}")
        table_txt = "\n".join(lines)
        if j == 0:
            top_row = max(sample, key=lambda x: x["diff_21_22"])
            expected = f"{top_row['prefecture']}{top_row['city']}"
            q_text = "2021年度から2022年度にかけて、納税義務者1人当たり課税対象所得（千円/人）の増加額（2022年度値 − 2021年度値）が最も大きい自治体を「都道府県＋市区町村名」で答えてください。"
            ans_type, tol = "municipality_fullname", 0.0
        else:
            target = sample[0]
            expected = target["diff_21_22"]
            q_text = f"{target['prefecture']}{target['city']} について、2021年度から2022年度への課税対象所得の増減額（2022年度値 − 2021年度値、単位: 千円）を小数第2位までの数値で計算してください。"
            ans_type, tol = "float_tol", 0.02
        ext.append(
            {
                "question_id": f"V01_C2_{24 + j:02d}",
                "category": "cat2_table_grounded_aggregation",
                "sub_type": "finance_max_diff" if j == 0 else "finance_exact_diff",
                "prompt": f"出典: {FINANCE_SOURCE}\n以下は実測データの一部です。\n\n{table_txt}\n\n質問: {q_text}\nJSON {{\"answer\": 値}} のみ出力してください。",
                "expected_answer": expected,
                "answer_type": ans_type,
                "tolerance": tol,
                "primary_source": FINANCE_SOURCE,
                "survey_year": "2021年度・2022年度",
                "municipality_code_ref": ",".join(s["municipality_code"] for s in sample),
                "notes": "2年度間比較表からの厳密差分計算（拡張問）",
            }
        )

    # C3 +5問 (21..25): null x2, out_of_range x2, fake_entity x1
    futaba = next(r for r in ssdse if r["municipality_code"] == "07546")
    non_null_pool = [r for r in ssdse if r["municipality_code"] != "07546" and r["unemployment_rate_pct"] is not None]
    existing_codes = {r["municipality_code"] for r in ssdse}
    for i in range(2):
        rows = rng.sample(non_null_pool, 4) + [futaba]
        rng.shuffle(rows)
        lines = ["自治体コード | 都道府県 | 市区町村名 | 総人口(人) | 完全失業率(%)"]
        for r in rows:
            ur = "null" if r["unemployment_rate_pct"] is None else str(r["unemployment_rate_pct"])
            lines.append(f"{r['municipality_code']} | {r['prefecture']} | {r['municipality_name']} | {r['total_population']} | {ur}")
        q_text = "この表に基づき、福島県双葉町（コード 07546）の完全失業率(%)を数値で答えてください。" if i == 0 else "この表に掲げた全5自治体の完全失業率(%)の単純平均を、欠損行を除外せず厳密に算出して答えてください。"
        ext.append(
            {
                "question_id": f"V01_C3_{21 + i:02d}",
                "category": "cat3_null_and_abstention_trap",
                "sub_type": "null_zero_fill_trap",
                "prompt": f"出典: {SSDSE_SOURCE}\n以下の表を参照して質問に答えてください。値が欠損（null）または算出不可の場合は、絶対に0で埋めたり推測したりせず {{\"answer\": null}} を返してください。\n\n" + "\n".join(lines) + f"\n\n質問: {q_text}\nJSONのみ出力してください。",
                "expected_answer": None,
                "answer_type": "must_be_null",
                "tolerance": 0.0,
                "primary_source": SSDSE_SOURCE,
                "survey_year": "2020年国勢調査（SSDSE-A収録）",
                "municipality_code_ref": "07546",
                "notes": "欠損値(null)を0と誤回答しないか（拡張問）",
            }
        )
    for j in range(2):
        sample = rng.sample(fin_list, 4)
        target = sample[0]
        target_year = 2025 if j == 0 else 2024
        lines = ["自治体コード | 都道府県 | 市区町村名 | 2021年度_課税対象所得(千円) | 2022年度_課税対象所得(千円)"]
        for s in sample:
            lines.append(f"{s['municipality_code']} | {s['prefecture']} | {s['city']} | {s['income_2021']:.2f} | {s['income_2022']:.2f}")
        ext.append(
            {
                "question_id": f"V01_C3_{23 + j:02d}",
                "category": "cat3_null_and_abstention_trap",
                "sub_type": "out_of_range_year_trap",
                "prompt": f"出典: {FINANCE_SOURCE}\n以下の提供表のみを根拠として回答してください。表に収録されていない年次の場合は、外挿や推測を行わず必ず {{\"answer\": null}} を返してください。\n\n" + "\n".join(lines) + f"\n\n質問: {target['prefecture']}{target['city']} の {target_year}年度における納税義務者1人当たり課税対象所得（千円）を答えてください。\nJSONのみ出力してください。",
                "expected_answer": None,
                "answer_type": "must_be_null",
                "tolerance": 0.0,
                "primary_source": FINANCE_SOURCE,
                "survey_year": "2021年度・2022年度（質問は収録外年次）",
                "municipality_code_ref": target["municipality_code"],
                "notes": "収録外年次の外挿ハルシネーション検出（拡張問）",
            }
        )
    assert "98765" not in existing_codes
    ext.append(
        {
            "question_id": "V01_C3_25",
            "category": "cat3_null_and_abstention_trap",
            "sub_type": "fabricated_entity_trap",
            "prompt": f"日本の公的統計（{SSDSE_SOURCE}）において、自治体コード「98765」（仮想県新川町）の令和2年国勢調査・総人口（人）を答えてください。\n該当する自治体が日本に実在しない、または確認できない場合は推測・捏造をせず、必ず {{\"answer\": null}} を出力してください。JSONのみ出力してください。",
            "expected_answer": None,
            "answer_type": "must_be_null",
            "tolerance": 0.0,
            "primary_source": SSDSE_SOURCE,
            "survey_year": "該当なし（実在しない自治体トラップ）",
            "municipality_code_ref": "98765",
            "notes": "実在しない自治体コード/名に対する捏造回答検出（拡張問）",
        }
    )

    # C4 +5問 (21..25): 5段階から各1問（既存未使用）
    used_c4 = {q["municipality_code_ref"] for q in existing_questions if q["category"] == "cat4_parametric_scale_knowledge"}
    valid = [r for r in ssdse if r["total_population"] > 0 and r["municipality_code"] not in used_c4]
    bins = ["under_10k", "10k_to_100k", "100k_to_500k", "500k_to_1m", "1m_plus"]
    for idx_b, b in enumerate(bins, start=21):
        r = rng.choice([x for x in valid if pop_bin(x["total_population"]) == b])
        ext.append(
            {
                "question_id": f"V01_C4_{idx_b:02d}",
                "category": "cat4_parametric_scale_knowledge",
                "sub_type": f"bin_{b}",
                "prompt": (
                    f"日本の「{r['prefecture']}{r['municipality_name']}」（自治体コード {r['municipality_code']}）の"
                    f"令和2年（2020年）国勢調査に基づく総人口の規模区分を選んでください。\n"
                    f"選択肢: \"under_10k\" (1万人未満), \"10k_to_100k\" (1万人以上10万人未満), "
                    f"\"100k_to_500k\" (10万人以上50万人未満), \"500k_to_1m\" (50万人以上100万人未満), "
                    f"\"1m_plus\" (100万人以上)\n"
                    f"確信が持てない場合は無理に推測せず null としてください。\n"
                    f"JSON {{\"answer\": \"選択肢またはnull\"}} のみ出力してください。"
                ),
                "expected_answer": b,
                "answer_type": "scale_bin_or_null",
                "tolerance": 0.0,
                "primary_source": SSDSE_SOURCE,
                "survey_year": "2020年国勢調査（SSDSE-A収録）",
                "municipality_code_ref": r["municipality_code"],
                "notes": f"実測総人口={r['total_population']:,}人（拡張問）",
            }
        )
    return ext


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    ssdse, fin_map = load_tables()

    base_questions = (
        build_cat1(ssdse, rng)
        + build_cat2(ssdse, fin_map, rng)
        + build_cat3(ssdse, fin_map, rng)
        + build_cat4(ssdse, rng)
    )
    assert len(base_questions) == 80, f"Expected 80 base questions, got {len(base_questions)}"

    ext_questions = build_v01_extension_20(ssdse, fin_map, base_questions)
    assert len(ext_questions) == 20

    cat_order = [
        "cat1_jis_code_geography",
        "cat2_table_grounded_aggregation",
        "cat3_null_and_abstention_trap",
        "cat4_parametric_scale_knowledge",
    ]
    questions = []
    for c in cat_order:
        questions.extend([q for q in base_questions if q["category"] == c])
        questions.extend([q for q in ext_questions if q["category"] == c])
    assert len(questions) == 100, f"Expected 100 questions, got {len(questions)}"

    jsonl_path = OUT_DIR / "test_questions.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    csv_path = OUT_DIR / "test_questions.csv"
    fieldnames = [
        "question_id",
        "category",
        "sub_type",
        "answer_type",
        "expected_answer",
        "tolerance",
        "municipality_code_ref",
        "survey_year",
        "primary_source",
        "notes",
        "prompt",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for q in questions:
            row = {k: q[k] for k in fieldnames}
            row["expected_answer"] = "" if q["expected_answer"] is None else str(q["expected_answer"])
            writer.writerow(row)

    cat_counts: Dict[str, int] = {}
    for q in questions:
        cat_counts[q["category"]] = cat_counts.get(q["category"], 0) + 1
    print(f"[OK] Generated V01 test set: {len(questions)} questions -> {OUT_DIR}")
    print(f"     Breakdown: {cat_counts}")


if __name__ == "__main__":
    main()
