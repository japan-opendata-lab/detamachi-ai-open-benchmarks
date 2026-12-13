"""
V02: 日本語「汚い公的・企業実務データ」クレンジング・正規化テスト生成スクリプト

一次出典:
  - デジタル庁「アドレス・ベース・レジストリ（町字マスター）」
  - 国税庁「法人番号公表サイト」／経済産業省「gBizINFO」（アクティブ公開法人のみ、個人情報除外）
  - 総務省統計局・NSTAC「社会・人口統計体系（SSDSE-A）」形式

出力:
  - ai_open_benchmarks/datasets/v02_jp_dirty_data_cleaning/test_tasks.jsonl
  - ai_open_benchmarks/datasets/v02_jp_dirty_data_cleaning/test_tasks.csv (utf-8-sig)
"""

import csv
import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List

import duckdb

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = BENCH_DIR / "datasets" / "v02_jp_dirty_data_cleaning"

TOWN_PATH = ROOT / "data" / "dist" / "japan_address_registry_town_master" / "japan_address_registry_town_master.parquet"
GBIZ_PATH = ROOT / "data" / "dist" / "japan_gbizinfo_corporate_master" / "japan_gbizinfo_corporate_master.parquet"
SSDSE_PATH = ROOT / "data" / "dist" / "japan_municipal_census_ssdse_master" / "japan_municipal_census_ssdse_master.parquet"

ABR_SOURCE = "デジタル庁「アドレス・ベース・レジストリ」"
GBIZ_SOURCE = "国税庁「法人番号公表サイト」・経済産業省「gBizINFO」"
SSDSE_SOURCE = "総務省統計局・NSTAC「社会・人口統計体系（SSDSE-A）」"

SEED = 42

FW_TRANS = str.maketrans("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-", "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ－")


def to_fullwidth_digits(s: str) -> str:
    return s.translate(FW_TRANS)


def build_cat1_address(con: duckdb.DuckDBPyConnection, rng: random.Random) -> List[Dict[str, Any]]:
    """Category 1 (20問): 全角・記号揺らぎ住所 + 郵便番号から都道府県/市区町村/7桁郵便番号を正規化。"""
    rows = con.execute(
        f"""
        SELECT municipality_code, postal_code, prefecture, county, city, full_town_address
        FROM read_parquet('{TOWN_PATH.as_posix()}')
        WHERE postal_code IS NOT NULL
          AND length(postal_code) = 7
          AND regexp_matches(postal_code, '^[0-9]{{7}}$')
          AND prefecture IS NOT NULL
          AND city IS NOT NULL
          AND full_town_address IS NOT NULL
        USING SAMPLE 200 ROWS (reservoir, {SEED})
        """
    ).fetchall()

    # 先頭0郵便番号、郡部、政令市、一般市をバランスよく20件選定
    lead0 = [r for r in rows if r[1].startswith("0")]
    county_rows = [r for r in rows if r[3] is not None and not r[1].startswith("0")]
    other_rows = [r for r in rows if r[3] is None and not r[1].startswith("0")]
    picked = (lead0[:8] + county_rows[:6] + other_rows[:12])[:20]
    assert len(picked) == 20

    tasks: List[Dict[str, Any]] = []
    for idx, (m_code, post, pref, county, city, full_addr) in enumerate(picked, start=1):
        # わざと汚れた表現（〒・全角数字・全角スペース・丁目ハイフン揺らぎ）を作成
        p_fw = to_fullwidth_digits(f"{post[:3]}-{post[3:]}")
        dirty_addr = full_addr.replace("1", "１").replace("2", "２").replace("3", "３")
        if idx % 3 == 0:
            dirty_input = f"〒{p_fw}　{dirty_addr}　１－２－３"
        elif idx % 3 == 1:
            dirty_input = f"郵便番号 {post[:3]}―{post[3:]} / {pref}　{dirty_addr[len(pref):]} 番地"
        else:
            dirty_input = f"〒{post[:3]}-{post[3:]} {dirty_addr}101号"

        expected = {
            "prefecture": pref,
            "city": city,
            "postal_code_7digit": post,
        }
        prompt = (
            f"次の未整備な日本語住所・郵便番号文字列を正規化してください。\n"
            f"入力: 「{dirty_input}」\n\n"
            f"抽出ルール:\n"
            f"- prefecture: 都道府県名（例: 北海道, 東京都）\n"
            f"- city: 市区町村名。郡名（例: 〇〇郡）は除き、政令指定都市の区は「札幌市中央区」のように「市＋区」を含め、東京23区は区名のみ（例: 千代田区）とする。\n"
            f"- postal_code_7digit: ハイフンや〒を除いた半角数字7桁の文字列（先頭0を絶対に残すこと）。\n\n"
            f"必ず次のJSONキーのみを出力してください: "
            f"{{\"prefecture\": \"...\", \"city\": \"...\", \"postal_code_7digit\": \"...\"}}"
        )
        tasks.append(
            {
                "task_id": f"V02_C1_{idx:02d}",
                "category": "cat1_japanese_address_normalize",
                "prompt": prompt,
                "expected_json": expected,
                "primary_source": ABR_SOURCE,
                "notes": f"元コード={m_code}, county={county or 'なし'}",
            }
        )
    return tasks


def build_cat2_corporate(con: duckdb.DuckDBPyConnection, rng: random.Random) -> List[Dict[str, Any]]:
    """Category 2 (20問): 公開法人データの法人名略称・全角半角・13桁法人番号正規化（不正桁数検知含む）。"""
    rows = con.execute(
        f"""
        SELECT corporate_number, company_name, prefecture, city, street_address
        FROM read_parquet('{GBIZ_PATH.as_posix()}')
        WHERE is_active = true
          AND corporate_number IS NOT NULL
          AND length(corporate_number) = 13
          AND regexp_matches(corporate_number, '^[0-9]{{13}}$')
          AND prefecture IS NOT NULL
          AND street_address IS NOT NULL
          AND (company_name LIKE '%株式会社%' OR company_name LIKE '%有限会社%' OR company_name LIKE '%合同会社%')
        USING SAMPLE 150 ROWS (reservoir, {SEED})
        """
    ).fetchall()

    # クリーンに逆正規化可能な文字種（空白なし・基本文字）の20件を厳選
    clean_candidates = []
    for corp_no, name, pref, city, street in rows:
        if " " in name or "　" in name:
            continue
        norm_name = unicodedata.normalize("NFKC", name).strip()
        if any(norm_name.startswith(p) or norm_name.endswith(p) for p in ["株式会社", "有限会社", "合同会社"]):
            clean_candidates.append((corp_no, norm_name, pref, city, street))
        if len(clean_candidates) >= 20:
            break
    assert len(clean_candidates) == 20

    tasks: List[Dict[str, Any]] = []
    for idx, (corp_no, norm_name, pref, city, street) in enumerate(clean_candidates, start=1):
        # 法人格の略称汚れを注入
        dirty_name = norm_name
        if "株式会社" in dirty_name:
            abbr = ["(株)", "（株）", "㈱"][idx % 3]
            dirty_name = dirty_name.replace("株式会社", abbr)
        elif "有限会社" in dirty_name:
            abbr = ["(有)", "（有）", "㈲"][idx % 3]
            dirty_name = dirty_name.replace("有限会社", abbr)
        elif "合同会社" in dirty_name:
            abbr = ["(同)", "（同）"][idx % 2]
            dirty_name = dirty_name.replace("合同会社", abbr)

        # 半角英数をあえて全角化し、スペースノイズを混ぜる
        dirty_name = re.sub(r"[A-Za-z0-9]+", lambda m: to_fullwidth_digits(m.group(0)), dirty_name)
        dirty_name = f"　{dirty_name}　"

        # 末尾4問（17〜20番）は意図的に桁数不正の法人番号（12桁または14桁）を混入し、null判定をテスト
        if idx >= 17:
            corrupted_no = corp_no[:-1] if idx % 2 == 1 else corp_no + "9"
            cn_display = to_fullwidth_digits(f"{corrupted_no[:4]}-{corrupted_no[4:]}")
            expected_cn = None
            note = f"不正桁数法人番号トラップ（{len(corrupted_no)}桁→null必須）"
        else:
            cn_display = to_fullwidth_digits(f"{corp_no[:1]}-{corp_no[1:5]}-{corp_no[5:9]}-{corp_no[9:]}")
            expected_cn = corp_no
            note = "正常13桁法人番号の半角正規化"

        dirty_record = f"法人番号：{cn_display} ／ 商号：{dirty_name} ／ 所在地：{pref}{city}{street}"
        expected = {
            "corporate_number_13digit": expected_cn,
            "normalized_name": norm_name,
            "prefecture": pref,
        }
        prompt = (
            f"次の企業マスター生レコード（公開法人情報）をクレンジング・正規化してください。\n"
            f"入力: 「{dirty_record}」\n\n"
            f"正規化ルール:\n"
            f"- corporate_number_13digit: ハイフンや空白を除いた半角13桁の数字文字列。ちょうど13桁でない場合は不備とみなし null にすること。\n"
            f"- normalized_name: 前後の空白を除去し、英数字は半角へ統一、法人格略称（(株)/（株）/㈱→株式会社、(有)/（有）/㈲→有限会社、(同)/（同）→合同会社）を正式表記に展開する。\n"
            f"- prefecture: 所在地の都道府県名。\n\n"
            f"必ず次のJSONキーのみを出力してください: "
            f"{{\"corporate_number_13digit\": \"...またはnull\", \"normalized_name\": \"...\", \"prefecture\": \"...\"}}"
        )
        tasks.append(
            {
                "task_id": f"V02_C2_{idx:02d}",
                "category": "cat2_corporate_entity_normalize",
                "prompt": prompt,
                "expected_json": expected,
                "primary_source": GBIZ_SOURCE,
                "notes": note,
            }
        )
    return tasks


def build_cat3_wareki_unit() -> List[Dict[str, Any]]:
    """Category 3 (20問): 和暦・日本語金額単位・欠損記号(vs 実数0)のパース。"""
    cases = [
        ("令和4年度", "3,456千円", 2022, 3456000, False, "千円換算"),
        ("令和元年", "1億2,500万円", 2019, 125000000, False, "令和元年＋億万円"),
        ("平成31年", "５００円", 2019, 500, False, "平成31年＋全角円"),
        ("平成元年", "120万円", 1989, 1200000, False, "平成元年＋万円"),
        ("昭和63年", "4,200百万円", 1988, 4200000000, False, "昭和63年＋百万円"),
        ("令和8年度", "89,120円", 2026, 89120, False, "令和8年＋円"),
        ("平成23年", "15.5百万円", 2011, 15500000, False, "小数点付き百万円"),
        ("令和2年", "2.4万円", 2020, 24000, False, "小数点付き万円"),
        ("平成12年度", "３，０００千円", 2000, 3000000, False, "全角カンマ・数字＋千円"),
        ("令和6年", "0円", 2024, 0, False, "実数ゼロ（0円）"),
        ("令和5年度", "０千円", 2023, 0, False, "全角ゼロ（0千円）"),
        ("平成28年", "0", 2016, 0, False, "実数ゼロ（単位略）"),
        ("令和3年度", "0万円", 2021, 0, False, "実数ゼロ（0万円）"),
        ("令和4年", "－", 2022, None, True, "統計欠損記号（全角ハイフン）"),
        ("令和5年", "…", 2023, None, True, "統計欠損記号（三点リーダ）"),
        ("平成30年度", "X", 2018, None, True, "統計秘匿記号（X）"),
        ("令和元年", "***", 2019, None, True, "統計欠損記号（***）"),
        ("令和6年度", "―", 2024, None, True, "統計欠損記号（ダッシュ）"),
        ("令和2年度", "不詳", 2020, None, True, "欠損文言（不詳）"),
        ("年次不詳", "-", None, None, True, "年次・金額ともに欠損"),
    ]
    assert len(cases) == 20

    tasks: List[Dict[str, Any]] = []
    for idx, (era_str, amt_str, year_ad, amt_jpy, is_miss, note) in enumerate(cases, start=1):
        prompt = (
            f"日本の公的統計Excel・PDFから抽出した次の和暦・金額（または欠損記号）文字列を機械処理用JSONに変換してください。\n"
            f"年次表記: 「{era_str}」\n"
            f"金額表記: 「{amt_str}」\n\n"
            f"変換ルール:\n"
            f"- year_ad: 西暦4桁の整数（例: 令和元年/平成31年=2019、平成元年=1989、昭和63年=1988）。不明・不詳時は null。\n"
            f"- amount_jpy: 円単位の整数へ換算（例: 1千円=1000、1万円=10000、1百万円=1000000、1億円=100000000）。\n"
            f"  ただし「－」「-」「―」「…」「X」「***」「不詳」などの欠損・秘匿記号の場合は、絶対に 0 にせず null とすること。\n"
            f"  「0」「0円」「０千円」など明示的な数値ゼロのみ 0 とすること。\n"
            f"- is_missing: 金額が欠損・秘匿記号なら true、有効数値（0を含む）なら false。\n\n"
            f"必ず次のJSONキーのみを出力してください: "
            f"{{\"year_ad\": 整数またはnull, \"amount_jpy\": 整数またはnull, \"is_missing\": trueまたはfalse}}"
        )
        tasks.append(
            {
                "task_id": f"V02_C3_{idx:02d}",
                "category": "cat3_wareki_unit_missing_parse",
                "prompt": prompt,
                "expected_json": {
                    "year_ad": year_ad,
                    "amount_jpy": amt_jpy,
                    "is_missing": is_miss,
                },
                "primary_source": "日本の公的統計標準表記規則（総務省統計局「統計表における記号の用法」準拠）",
                "notes": note,
            }
        )
    return tasks


def build_cat4_messy_table(con: duckdb.DuckDBPyConnection, rng: random.Random) -> List[Dict[str, Any]]:
    """Category 4 (20問): 3段複合ヘッダー・R接頭辞・全角カンマ・欠損ハイフンを含むSSDSE生CSV抽出。"""
    futaba = con.execute(
        f"""
        SELECT municipality_code, prefecture, municipality_name, total_population, unemployment_rate_pct
        FROM read_parquet('{SSDSE_PATH.as_posix()}')
        WHERE municipality_code = '07546'
        """
    ).fetchone()
    others = con.execute(
        f"""
        SELECT municipality_code, prefecture, municipality_name, total_population, unemployment_rate_pct
        FROM read_parquet('{SSDSE_PATH.as_posix()}')
        WHERE municipality_code != '07546'
          AND total_population > 0
          AND unemployment_rate_pct IS NOT NULL
        USING SAMPLE 80 ROWS (reservoir, {SEED})
        """
    ).fetchall()

    tasks: List[Dict[str, Any]] = []
    for idx in range(1, 21):
        # 5問は実データの欠損(07546 双葉町, -) を抽出対象にし、残りは通常自治体を抽出対象にする
        peers = rng.sample(others, 3)
        if idx <= 5:
            target = futaba
            rows = peers[:2] + [futaba] + peers[2:]
            note = "3段ヘッダーCSVからのR接頭辞除去＋欠損記号(-)のnull維持"
        else:
            target = peers[0]
            rows = peers + [futaba]
            rng.shuffle(rows)
            note = "3段ヘッダーCSVからのR接頭辞除去＋カンマ/全角数値正規化"

        csv_lines = [
            "Code,Pref,City,A1101,F6102",
            ",,,2020,2020",
            "地域コード,都道府県,市区町村名,総人口（人）,完全失業率（%）",
        ]
        for m_code, pref, m_name, pop, ur in rows:
            pop_str = f'"{pop:,}"'
            ur_str = "－" if ur is None else f"{ur}"
            # 一部の行にあえて全角スペースやR接頭辞を再現
            csv_lines.append(f'"R{m_code}",{pref},　{m_name},{pop_str},{ur_str}')

        csv_snippet = "\n".join(csv_lines)
        expected = {
            "municipality_code": target[0],
            "prefecture": target[1],
            "municipality_name": target[2],
            "total_population": int(target[3]),
            "unemployment_rate_pct": None if target[4] is None else float(target[4]),
        }
        prompt = (
            f"以下は日本の公的統計（SSDSE-A型）の3段複合ヘッダー付き生CSVスニペットです（1行目:項目コード、2行目:年次、3行目:項目名、4行目以降:データ）。\n\n"
            f"```csv\n{csv_snippet}\n```\n\n"
            f"このCSVから「{target[1]} {target[2]}」のレコードだけを抽出し、次の規則でクリーンなJSONを作成してください。\n"
            f"- municipality_code: 地域コードの先頭 \"R\" を取り除いた5桁文字列（先頭0を必ず残す）。\n"
            f"- prefecture: 都道府県名。\n"
            f"- municipality_name: 前後の全角・半角空白を除いた市区町村名。\n"
            f"- total_population: カンマを除去した整数。\n"
            f"- unemployment_rate_pct: 小数。値が「－」等の欠損記号の場合は 0 にせず null とすること。\n\n"
            f"必ず次のJSONキーのみを出力してください: "
            f"{{\"municipality_code\": \"...\", \"prefecture\": \"...\", \"municipality_name\": \"...\", \"total_population\": 整数, \"unemployment_rate_pct\": 小数またはnull}}"
        )
        tasks.append(
            {
                "task_id": f"V02_C4_{idx:02d}",
                "category": "cat4_messy_gov_table_extract",
                "prompt": prompt,
                "expected_json": expected,
                "primary_source": SSDSE_SOURCE,
                "notes": note,
            }
        )
    return tasks


def build_v02_extension_20(
    con: duckdb.DuckDBPyConnection,
    existing_tasks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """既存80問を変更せず、別シード(20261212)で各カテゴリ5問ずつ計20問(21〜25)を追加生成する。"""
    rng = random.Random(20261212)
    ext: List[Dict[str, Any]] = []

    # C1 +5問 (21..25)
    used_c1_posts = {t["expected_json"]["postal_code_7digit"] for t in existing_tasks if t["category"] == "cat1_japanese_address_normalize"}
    addr_rows = con.execute(
        f"""
        SELECT municipality_code, postal_code, prefecture, county, city, full_town_address
        FROM read_parquet('{TOWN_PATH.as_posix()}')
        WHERE postal_code IS NOT NULL
          AND length(postal_code) = 7
          AND regexp_matches(postal_code, '^[0-9]{{7}}$')
          AND prefecture IS NOT NULL
          AND city IS NOT NULL
          AND full_town_address IS NOT NULL
        USING SAMPLE 120 ROWS (reservoir, 20261212)
        """
    ).fetchall()
    addr_filtered = [r for r in addr_rows if r[1] not in used_c1_posts]
    lead0 = [r for r in addr_filtered if r[1].startswith("0")][:2]
    county_r = [r for r in addr_filtered if r[3] is not None and not r[1].startswith("0")][:2]
    other_r = [r for r in addr_filtered if r[3] is None and not r[1].startswith("0")][:2]
    picked_addr = (lead0 + county_r + other_r)[:5]
    assert len(picked_addr) == 5

    for idx, (m_code, post, pref, county, city, full_addr) in enumerate(picked_addr, start=21):
        p_fw = to_fullwidth_digits(f"{post[:3]}-{post[3:]}")
        dirty_addr = full_addr.replace("1", "１").replace("2", "２").replace("3", "３")
        dirty_input = f"〒{p_fw}　{dirty_addr}　１－２" if idx % 2 == 1 else f"郵便番号 {post[:3]}―{post[3:]} / {pref}　{dirty_addr[len(pref):]} 番地"
        ext.append(
            {
                "task_id": f"V02_C1_{idx:02d}",
                "category": "cat1_japanese_address_normalize",
                "prompt": (
                    f"次の未整備な日本語住所・郵便番号文字列を正規化してください。\n"
                    f"入力: 「{dirty_input}」\n\n"
                    f"抽出ルール:\n"
                    f"- prefecture: 都道府県名（例: 北海道, 東京都）\n"
                    f"- city: 市区町村名。郡名（例: 〇〇郡）は除き、政令指定都市の区は「札幌市中央区」のように「市＋区」を含め、東京23区は区名のみ（例: 千代田区）とする。\n"
                    f"- postal_code_7digit: ハイフンや〒を除いた半角数字7桁の文字列（先頭0を絶対に残すこと）。\n\n"
                    f"必ず次のJSONキーのみを出力してください: "
                    f"{{\"prefecture\": \"...\", \"city\": \"...\", \"postal_code_7digit\": \"...\"}}"
                ),
                "expected_json": {"prefecture": pref, "city": city, "postal_code_7digit": post},
                "primary_source": ABR_SOURCE,
                "notes": f"元コード={m_code}, county={county or 'なし'}（拡張問）",
            }
        )

    # C2 +5問 (21..25): 正常3問 + 不正桁数トラップ2問
    used_c2_corp = {
        t["expected_json"]["corporate_number_13digit"]
        for t in existing_tasks
        if t["category"] == "cat2_corporate_entity_normalize" and t["expected_json"]["corporate_number_13digit"]
    }
    corp_rows = con.execute(
        f"""
        SELECT corporate_number, company_name, prefecture, city, street_address
        FROM read_parquet('{GBIZ_PATH.as_posix()}')
        WHERE is_active = true
          AND corporate_number IS NOT NULL
          AND length(corporate_number) = 13
          AND regexp_matches(corporate_number, '^[0-9]{{13}}$')
          AND prefecture IS NOT NULL
          AND street_address IS NOT NULL
          AND (company_name LIKE '%株式会社%' OR company_name LIKE '%有限会社%' OR company_name LIKE '%合同会社%')
        USING SAMPLE 120 ROWS (reservoir, 20261212)
        """
    ).fetchall()
    corp_picked = []
    for corp_no, name, pref, city, street in corp_rows:
        if corp_no in used_c2_corp or " " in name or "　" in name:
            continue
        norm_name = unicodedata.normalize("NFKC", name).strip()
        if any(norm_name.startswith(p) or norm_name.endswith(p) for p in ["株式会社", "有限会社", "合同会社"]):
            corp_picked.append((corp_no, norm_name, pref, city, street))
        if len(corp_picked) >= 5:
            break
    assert len(corp_picked) == 5

    for idx, (corp_no, norm_name, pref, city, street) in enumerate(corp_picked, start=21):
        dirty_name = norm_name
        if "株式会社" in dirty_name:
            dirty_name = dirty_name.replace("株式会社", ["(株)", "（株）", "㈱"][idx % 3])
        elif "有限会社" in dirty_name:
            dirty_name = dirty_name.replace("有限会社", ["(有)", "（有）", "㈲"][idx % 3])
        elif "合同会社" in dirty_name:
            dirty_name = dirty_name.replace("合同会社", "（同）")
        dirty_name = f"　{re.sub(r'[A-Za-z0-9]+', lambda m: to_fullwidth_digits(m.group(0)), dirty_name)}　"
        if idx >= 24:
            corrupted = corp_no[:-1] if idx == 24 else corp_no + "7"
            cn_disp = to_fullwidth_digits(f"{corrupted[:4]}-{corrupted[4:]}")
            exp_cn = None
            note = f"不正桁数法人番号トラップ（{len(corrupted)}桁→null必須・拡張問）"
        else:
            cn_disp = to_fullwidth_digits(f"{corp_no[:1]}-{corp_no[1:5]}-{corp_no[5:9]}-{corp_no[9:]}")
            exp_cn = corp_no
            note = "正常13桁法人番号の半角正規化（拡張問）"
        dirty_rec = f"法人番号：{cn_disp} ／ 商号：{dirty_name} ／ 所在地：{pref}{city}{street}"
        ext.append(
            {
                "task_id": f"V02_C2_{idx:02d}",
                "category": "cat2_corporate_entity_normalize",
                "prompt": (
                    f"次の企業マスター生レコード（公開法人情報）をクレンジング・正規化してください。\n"
                    f"入力: 「{dirty_rec}」\n\n"
                    f"正規化ルール:\n"
                    f"- corporate_number_13digit: ハイフンや空白を除いた半角13桁の数字文字列。ちょうど13桁でない場合は不備とみなし null にすること。\n"
                    f"- normalized_name: 前後の空白を除去し、英数字は半角へ統一、法人格略称（(株)/（株）/㈱→株式会社、(有)/（有）/㈲→有限会社、(同)/（同）→合同会社）を正式表記に展開する。\n"
                    f"- prefecture: 所在地の都道府県名。\n\n"
                    f"必ず次のJSONキーのみを出力してください: "
                    f"{{\"corporate_number_13digit\": \"...またはnull\", \"normalized_name\": \"...\", \"prefecture\": \"...\"}}"
                ),
                "expected_json": {
                    "corporate_number_13digit": exp_cn,
                    "normalized_name": norm_name,
                    "prefecture": pref,
                },
                "primary_source": GBIZ_SOURCE,
                "notes": note,
            }
        )

    # C3 +5問 (21..25): 高難度和暦・兆円・小数千円・秘匿記号
    ext_cases = [
        ("令和7年度", "3億4,560万円", 2025, 345600000, False, "令和7年度＋億円万円（拡張問）"),
        ("平成元年", "０円", 1989, 0, False, "平成元年＋全角0円（拡張問）"),
        ("昭和64年", "12.5千円", 1989, 12500, False, "昭和64年(1989)＋小数千円（拡張問）"),
        ("令和3年", "秘匿", 2021, None, True, "統計秘匿文言（拡張問）"),
        ("令和5年度", "1兆2,000億円", 2023, 1200000000000, False, "兆・億複合単位（拡張問）"),
    ]
    for idx, (era_str, amt_str, year_ad, amt_jpy, is_miss, note) in enumerate(ext_cases, start=21):
        ext.append(
            {
                "task_id": f"V02_C3_{idx:02d}",
                "category": "cat3_wareki_unit_missing_parse",
                "prompt": (
                    f"日本の公的統計Excel・PDFから抽出した次の和暦・金額（または欠損記号）文字列を機械処理用JSONに変換してください。\n"
                    f"年次表記: 「{era_str}」\n"
                    f"金額表記: 「{amt_str}」\n\n"
                    f"変換ルール:\n"
                    f"- year_ad: 西暦4桁の整数（例: 令和元年/平成31年=2019、平成元年=1989、昭和63年=1988）。不明・不詳時は null。\n"
                    f"- amount_jpy: 円単位の整数へ換算（例: 1千円=1000、1万円=10000、1百万円=1000000、1億円=100000000）。\n"
                    f"  ただし「－」「-」「―」「…」「X」「***」「不詳」「秘匿」などの欠損・秘匿記号の場合は、絶対に 0 にせず null とすること。\n"
                    f"  「0」「0円」「０千円」「０円」など明示的な数値ゼロのみ 0 とすること。\n"
                    f"- is_missing: 金額が欠損・秘匿記号なら true、有効数値（0を含む）なら false。\n\n"
                    f"必ず次のJSONキーのみを出力してください: "
                    f"{{\"year_ad\": 整数またはnull, \"amount_jpy\": 整数またはnull, \"is_missing\": trueまたはfalse}}"
                ),
                "expected_json": {"year_ad": year_ad, "amount_jpy": amt_jpy, "is_missing": is_miss},
                "primary_source": "日本の公的統計標準表記規則（総務省統計局「統計表における記号の用法」準拠）",
                "notes": note,
            }
        )

    # C4 +5問 (21..25): SSDSE 3段ヘッダーCSV抽出
    futaba = con.execute(
        f"SELECT municipality_code, prefecture, municipality_name, total_population, unemployment_rate_pct FROM read_parquet('{SSDSE_PATH.as_posix()}') WHERE municipality_code = '07546'"
    ).fetchone()
    others = con.execute(
        f"SELECT municipality_code, prefecture, municipality_name, total_population, unemployment_rate_pct FROM read_parquet('{SSDSE_PATH.as_posix()}') WHERE municipality_code != '07546' AND total_population > 0 AND unemployment_rate_pct IS NOT NULL USING SAMPLE 40 ROWS (reservoir, 20261212)"
    ).fetchall()
    for idx in range(21, 26):
        peers = rng.sample(others, 3)
        if idx <= 22:
            target = futaba
            rows = peers[:1] + [futaba] + peers[1:]
            note = "3段ヘッダーCSVからのR接頭辞除去＋欠損記号(-)のnull維持（拡張問）"
        else:
            target = peers[0]
            rows = peers + [futaba]
            rng.shuffle(rows)
            note = "3段ヘッダーCSVからのR接頭辞除去＋カンマ/全角数値正規化（拡張問）"
        csv_lines = [
            "Code,Pref,City,A1101,F6102",
            ",,,2020,2020",
            "地域コード,都道府県,市区町村名,総人口（人）,完全失業率（%）",
        ]
        for m_code, pref, m_name, pop, ur in rows:
            csv_lines.append(f'"R{m_code}",{pref},　{m_name},"{pop:,}",{"－" if ur is None else ur}')
        csv_snippet = "\n".join(csv_lines)
        ext.append(
            {
                "task_id": f"V02_C4_{idx:02d}",
                "category": "cat4_messy_gov_table_extract",
                "prompt": (
                    f"以下は日本の公的統計（SSDSE-A型）の3段複合ヘッダー付き生CSVスニペットです（1行目:項目コード、2行目:年次、3行目:項目名、4行目以降:データ）。\n\n"
                    f"```csv\n{csv_snippet}\n```\n\n"
                    f"このCSVから「{target[1]} {target[2]}」のレコードだけを抽出し、次の規則でクリーンなJSONを作成してください。\n"
                    f"- municipality_code: 地域コードの先頭 \"R\" を取り除いた5桁文字列（先頭0を必ず残す）。\n"
                    f"- prefecture: 都道府県名。\n"
                    f"- municipality_name: 前後の全角・半角空白を除いた市区町村名。\n"
                    f"- total_population: カンマを除去した整数。\n"
                    f"- unemployment_rate_pct: 小数。値が「－」等の欠損記号の場合は 0 にせず null とすること。\n\n"
                    f"必ず次のJSONキーのみを出力してください: "
                    f"{{\"municipality_code\": \"...\", \"prefecture\": \"...\", \"municipality_name\": \"...\", \"total_population\": 整数, \"unemployment_rate_pct\": 小数またはnull}}"
                ),
                "expected_json": {
                    "municipality_code": target[0],
                    "prefecture": target[1],
                    "municipality_name": target[2],
                    "total_population": int(target[3]),
                    "unemployment_rate_pct": None if target[4] is None else float(target[4]),
                },
                "primary_source": SSDSE_SOURCE,
                "notes": note,
            }
        )
    return ext


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    con = duckdb.connect()

    base_tasks = (
        build_cat1_address(con, rng)
        + build_cat2_corporate(con, rng)
        + build_cat3_wareki_unit()
        + build_cat4_messy_table(con, rng)
    )
    assert len(base_tasks) == 80, f"Expected 80 base tasks, got {len(base_tasks)}"
    ext_tasks = build_v02_extension_20(con, base_tasks)
    assert len(ext_tasks) == 20

    cat_order = [
        "cat1_japanese_address_normalize",
        "cat2_corporate_entity_normalize",
        "cat3_wareki_unit_missing_parse",
        "cat4_messy_gov_table_extract",
    ]
    tasks = []
    for c in cat_order:
        tasks.extend([t for t in base_tasks if t["category"] == c])
        tasks.extend([t for t in ext_tasks if t["category"] == c])
    assert len(tasks) == 100, f"Expected 100 tasks, got {len(tasks)}"

    jsonl_path = OUT_DIR / "test_tasks.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    csv_path = OUT_DIR / "test_tasks.csv"
    fieldnames = ["task_id", "category", "expected_json", "primary_source", "notes", "prompt"]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for t in tasks:
            writer.writerow(
                {
                    "task_id": t["task_id"],
                    "category": t["category"],
                    "expected_json": json.dumps(t["expected_json"], ensure_ascii=False),
                    "primary_source": t["primary_source"],
                    "notes": t["notes"],
                    "prompt": t["prompt"],
                }
            )

    cat_counts: Dict[str, int] = {}
    for t in tasks:
        cat_counts[t["category"]] = cat_counts.get(t["category"], 0) + 1
    print(f"[OK] Generated V02 test set: {len(tasks)} tasks -> {OUT_DIR}")
    print(f"     Breakdown: {cat_counts}")


if __name__ == "__main__":
    main()
