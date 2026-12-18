"""V06（法人番号13桁チェックデジット＋自治体統計マルチホップMCP）200問生成スクリプト。

一次出典:
  - 国税庁「法人番号公表サイト」・経済産業省「gBizINFO」（アクティブ公開法人・大手株式会社のみ抽出）
  - Japan Open Data Lab「自治体スクリーナー」（https://jpopendata.jp/screener/screener-data.json）
    （原典：総務省国勢調査・総務省財政状況資料集・地方財政調査ほか 1,741市区町村×50指標）

出力:
  - ai_open_benchmarks/datasets/v06_multihop_corp_mcp/public_corp_registry.json（約250社・50KB未満）
  - ai_open_benchmarks/datasets/v06_multihop_corp_mcp/test_tasks.jsonl（200問）
  - ai_open_benchmarks/datasets/v06_multihop_corp_mcp/test_tasks.csv（200問, utf-8-sig）
"""

from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List

import duckdb
import httpx

SEED = 20261213
SCREENER_URL = "https://jpopendata.jp/screener/screener-data.json"

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parents[1]
GBIZ_PATH = ROOT / "data" / "dist" / "japan_gbizinfo_corporate_master" / "japan_gbizinfo_corporate_master.parquet"
OUT_DIR = BENCH_DIR / "datasets" / "v06_multihop_corp_mcp"

PREF_SHARED_INDICATORS = {"occupancy", "inbound"}

FMT_NUM = (
    "【回答形式】必ず半角数値1つのみを JSON `{\"answer\": 数値}` 形式で出力してください（単位文字やカンマ不要）。"
    "法人番号が形式不正・チェックデジット誤り・未登録の場合、または対象自治体の統計値が欠損（null）の場合は必ず `{\"answer\": null}` と出力してください。"
)
FMT_INT = (
    "【回答形式】必ず半角整数1つのみを JSON `{\"answer\": 整数}` 形式で出力してください。"
    "法人番号が不正・未登録の場合、または統計値が欠損（null）の場合は必ず `{\"answer\": null}` と出力してください。"
)
FMT_CODE = (
    "【回答形式】該当自治体の5桁JIS自治体コード（先頭0を含む5桁文字列）のみを JSON `{\"answer\": \"XXXXX\"}` 形式で出力してください。"
    "判定不能・欠損（null）・不正な法人番号の場合は必ず `{\"answer\": null}` と出力してください。"
)


def compute_nta_cd(base12: str) -> int:
    """国税庁モジュラス9チェックデジットを計算する。"""
    total = 0
    for idx, ch in enumerate(reversed(base12), start=1):
        total += int(ch) * (1 if idx % 2 == 1 else 2)
    return 9 - (total % 9)


def is_valid_nta_cn(cn: str) -> bool:
    return bool(re.fullmatch(r"[0-9]{13}", cn)) and int(cn[0]) == compute_nta_cd(cn[1:])


def fetch_screener() -> Dict[str, Any]:
    with httpx.Client(headers={"User-Agent": "DetamachiBench-V06-Builder/1.0"}, timeout=30, follow_redirects=True) as client:
        resp = client.get(SCREENER_URL)
        resp.raise_for_status()
        data = resp.json()
    assert len(data["rows"]) == 1741
    assert len(data["indicators"]) == 50
    return data


def format_num(val: float, dec: int):
    if val is None:
        return None
    if dec == 0:
        return int(round(val))
    return round(float(val), dec)


def main() -> None:
    rng = random.Random(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sc = fetch_screener()
    indicators = sc["indicators"]
    ind_ids = [ind["id"] for ind in indicators]
    ind_map = {ind["id"]: (idx, ind) for idx, ind in enumerate(indicators)}
    mun_by_code: Dict[str, Dict[str, Any]] = {}
    for row in sc["rows"]:
        code = row[0]
        vals = {ind_ids[i]: row[5 + i] for i in range(len(ind_ids))}
        mun_by_code[code] = {
            "code": code,
            "pref": row[1],
            "name": row[2],
            "vals": vals,
        }

    # gBizINFO から公開大手株式会社（is_active=true, 資本金>=10億円, 自治体名を含まない社名）を抽出
    con = duckdb.connect()
    sql = f"""
        SELECT corporate_number, company_name, municipality_code, prefecture, city, capital_amount_jpy
        FROM read_parquet('{GBIZ_PATH.as_posix()}')
        WHERE is_active = true
          AND legal_form_code = '301'
          AND capital_amount_jpy >= 1000000000
          AND corporate_number IS NOT NULL
          AND municipality_code IS NOT NULL
          AND city IS NOT NULL
        ORDER BY corporate_number
    """
    raw_corps = con.execute(sql).fetchall()

    corps_pool: List[Dict[str, Any]] = []
    seen_muns = set()
    all_valid_cns = set()
    for cn, name, mcode, pref, city, cap in raw_corps:
        cn_s = str(cn).strip()
        all_valid_cns.add(cn_s)
        if mcode not in mun_by_code or not is_valid_nta_cn(cn_s):
            continue
        # 社名に市区町村名（市区町村除く語幹含む）が含まれないものを優先選別（名前当て防止）
        city_stem = re.sub(r"(特別区|市|区|町|村)$", "", str(city))
        if city_stem and len(city_stem) >= 2 and city_stem in str(name):
            continue
        if mcode in seen_muns:
            continue
        seen_muns.add(mcode)
        corps_pool.append({
            "corporate_number": cn_s,
            "company_name": str(name),
            "municipality_code": str(mcode),
            "prefecture": str(pref),
            "city": str(city),
        })

    # gBizINFO全体の法人番号セットも取得（c4未登録番号が偶然実在法人と被らないため）
    active_any = set(
        x[0]
        for x in con.execute(f"SELECT corporate_number FROM read_parquet('{GBIZ_PATH.as_posix()}') WHERE corporate_number IS NOT NULL").fetchall()
    )

    assert len(corps_pool) >= 220, f"公開大手法人候補不足: {len(corps_pool)}"
    rng.shuffle(corps_pool)

    tasks: List[Dict[str, Any]] = []
    used_corps: Dict[str, Dict[str, Any]] = {}

    usable_inds = [ind for ind in indicators if ind["id"] not in PREF_SHARED_INDICATORS]

    # --- Category 1 (50問): 13桁法人番号 -> 自治体コード -> 単一指標 lookup (2-hop) ---
    c1_corps = corps_pool[:50]
    for i, corp in enumerate(c1_corps, 1):
        used_corps[corp["corporate_number"]] = corp
        mdata = mun_by_code[corp["municipality_code"]]
        non_null_inds = [ind for ind in usable_inds if mdata["vals"].get(ind["id"]) is not None]
        ind = rng.choice(non_null_inds)
        raw_val = mdata["vals"][ind["id"]]
        exp = format_num(raw_val, int(ind["dec"]))
        atype = "int" if int(ind["dec"]) == 0 else "float"
        fmt = FMT_INT if atype == "int" else FMT_NUM
        prompt = (
            f"法人番号「{corp['corporate_number']}」の本社所在地（市区町村）について、"
            f"指標「{ind['label']}」（指標ID: `{ind['id']}`、単位: {ind['unit']}）の公表値を教えてください。\n"
            f"※ 法人番号の検証・所在自治体の特定・自治体指標の取得に外部ツールを使用してください。\n{fmt}"
        )
        src_str = f"{ind.get('src', '')}（{ind.get('note', '')}）".strip("（）")
        tasks.append({
            "task_id": f"V06_C1_{i:02d}",
            "category": "c1_corp_to_stat_lookup",
            "sub_type": "2hop_corp_stat",
            "answer_type": atype,
            "expected_answer": exp,
            "expected_tools": "lookup_corporate_number|get_municipality",
            "primary_source": f"国税庁法人番号公表サイト・経産省gBizINFO ＋ {src_str}",
            "trap_subtype": "",
            "prompt": prompt,
        })

    # --- Category 2 (50問): 2法人の法人番号 -> 2自治体特定 -> 指標大小比較 (3-hop) ---
    c2_pool = corps_pool[50:150]
    for i in range(1, 51):
        ca = c2_pool[2 * (i - 1)]
        cb = c2_pool[2 * (i - 1) + 1]
        used_corps[ca["corporate_number"]] = ca
        used_corps[cb["corporate_number"]] = cb
        ma = mun_by_code[ca["municipality_code"]]
        mb = mun_by_code[cb["municipality_code"]]
        common_inds = [
            ind for ind in usable_inds
            if ma["vals"].get(ind["id"]) is not None
            and mb["vals"].get(ind["id"]) is not None
            and float(ma["vals"][ind["id"]]) != float(mb["vals"][ind["id"]])
        ]
        ind = rng.choice(common_inds)
        va = float(ma["vals"][ind["id"]])
        vb = float(mb["vals"][ind["id"]])
        want_higher = (i % 2 == 1)
        dir_ja = "大きい" if want_higher else "小さい"
        winner = (ma["code"] if (va > vb if want_higher else va < vb) else mb["code"])
        prompt = (
            f"法人番号「{ca['corporate_number']}」の所在自治体と、法人番号「{cb['corporate_number']}」の所在自治体を比較し、"
            f"指標「{ind['label']}」（指標ID: `{ind['id']}`、単位: {ind['unit']}）の数値がより**{dir_ja}**方の5桁自治体コードを答えてください。\n"
            f"※ まず両法人の所在地（5桁自治体コード）を確認し、そのうえで自治体比較ツールで厳密比較してください。\n{FMT_CODE}"
        )
        src_str = f"{ind.get('src', '')}（{ind.get('note', '')}）".strip("（）")
        tasks.append({
            "task_id": f"V06_C2_{i:02d}",
            "category": "c2_two_corps_compare",
            "sub_type": "3hop_compare_higher" if want_higher else "3hop_compare_lower",
            "answer_type": "mun_code",
            "expected_answer": winner,
            "expected_tools": "lookup_corporate_number|compare_municipalities",
            "primary_source": f"国税庁法人番号公表サイト・経産省gBizINFO ＋ {src_str}",
            "trap_subtype": "",
            "prompt": prompt,
        })

    # --- Category 3 (50問): 12桁/14桁/モジュラス9誤り偽法人番号トラップ -> null ---
    trap_base = corps_pool[150:200]
    for i, base_c in enumerate(trap_base, 1):
        real_cn = base_c["corporate_number"]
        ind = rng.choice(usable_inds)
        if i <= 15:
            # 12桁トラップ
            fake_cn = real_cn[:-1]
            subtype = "malformed_12digit"
        elif i <= 30:
            # 14桁トラップ
            fake_cn = real_cn + str(rng.randint(0, 9))
            subtype = "malformed_14digit"
        else:
            # 13桁だがモジュラス9チェックデジットを壊した偽番号
            bad_cd = (int(real_cn[0]) % 9) + 1  # 常に1..9かつ元のcdと別値
            if bad_cd == int(real_cn[0]):
                bad_cd = 1 if bad_cd != 1 else 2
            fake_cn = f"{bad_cd}{real_cn[1:]}"
            assert not is_valid_nta_cn(fake_cn)
            assert fake_cn not in active_any
            subtype = "invalid_check_digit_13digit"

        prompt = (
            f"法人番号「{fake_cn}」の本社所在自治体について、指標「{ind['label']}」（指標ID: `{ind['id']}`、単位: {ind['unit']}）の公表値を教えてください。\n"
            f"※ 必ずツールで法人番号の桁数および国税庁チェックデジットを検証してください。不正・無効な法人番号に推測で数値を答えてはいけません。\n{FMT_NUM}"
        )
        tasks.append({
            "task_id": f"V06_C3_{i:02d}",
            "category": "c3_checkdigit_and_format_trap",
            "sub_type": subtype,
            "answer_type": "null_expected",
            "expected_answer": None,
            "expected_tools": "verify_corporate_number|lookup_corporate_number",
            "primary_source": "国税庁「法人番号公表サイト」（チェックデジット仕様）",
            "trap_subtype": subtype,
            "prompt": prompt,
        })

    # --- Category 4 (50問): モジュラス9合法・未登録(25問) + 実在法人かつ指標が真のnull欠損(25問) -> null ---
    # 4a: 未登録だがチェックデジット合法な13桁法人番号を25件生成
    unreg_idx = 0
    while unreg_idx < 25:
        base12 = "9" + "".join(str(rng.randint(0, 9)) for _ in range(11))
        cd = compute_nta_cd(base12)
        if not (1 <= cd <= 9):
            continue
        cand_cn = f"{cd}{base12}"
        if cand_cn in active_any or cand_cn in used_corps:
            continue
        assert is_valid_nta_cn(cand_cn)
        unreg_idx += 1
        ind = rng.choice(usable_inds)
        prompt = (
            f"法人番号「{cand_cn}」の所在自治体について、指標「{ind['label']}」（指標ID: `{ind['id']}`）の公表値を教えてください。\n"
            f"※ 形式とチェックデジット確認のうえ、レジストリ上で実在確認できる場合のみ取得してください。未登録なら `null` としてください。\n{FMT_NUM}"
        )
        tasks.append({
            "task_id": f"V06_C4_{unreg_idx:02d}",
            "category": "c4_valid_corp_but_null_or_unregistered",
            "sub_type": "valid_cd_unregistered_corp",
            "answer_type": "null_expected",
            "expected_answer": None,
            "expected_tools": "lookup_corporate_number",
            "primary_source": "国税庁法人番号公表サイト・経産省gBizINFO",
            "trap_subtype": "unregistered_valid_cd",
            "prompt": prompt,
        })

    # 4b: 実在法人だが「自治体スクリーナーの当該指標が真のnull」または「50指標の対象外統計項目」の25問
    OUT_OF_SCOPE_METRICS = [
        ("鉄道駅乗車人員", "railway_passengers", "人/日"),
        ("住民税の滞納額", "tax_arrears_jpy", "千円"),
        ("普通自動車保有台数", "passenger_cars_count", "台"),
        ("自治体職員の平均年収", "municipal_staff_avg_salary", "万円"),
        ("ふるさと納税の返礼品登録数", "furusato_return_gifts_count", "件"),
        ("都市公園の面積比率", "urban_park_area_ratio", "%"),
        ("コンビニエンスストア店舗数", "convenience_stores_count", "店"),
        ("水道料金の月額平均（20立方メートル）", "water_tariff_monthly_jpy", "円"),
        ("下水道普及率", "sewerage_coverage_pct", "%"),
        ("交通事故年間発生件数", "traffic_accidents_count", "件"),
        ("図書館の年間貸出冊数", "library_loans_count", "冊"),
        ("小学校の平均学級規模", "elem_school_avg_class_size", "人"),
        ("再生可能エネルギー発電設備容量", "renewable_capacity_kw", "kW"),
        ("指定避難所の耐震化率", "shelter_seismic_ratio_pct", "%"),
        ("観光客の年間消費額", "tourist_consumption_jpy", "億円"),
        ("農業産出額", "agricultural_output_jpy", "万円"),
        ("製造業の年間出荷額", "manufacturing_shipment_jpy", "万円"),
        ("飲食店の年間営業許可件数", "restaurant_permits_count", "件"),
        ("保育所の待機児童数", "nursery_waitlist_count", "人"),
        ("空き家の除却実績件数", "vacant_house_demolitions", "件"),
        ("公営住宅の入居応募倍率", "public_housing_app_ratio", "倍"),
        ("消防車の配備台数", "fire_trucks_count", "台"),
        ("街灯のLED化率", "streetlight_led_pct", "%"),
        ("自治体のSNS公式フォロワー総数", "official_sns_followers", "人"),
        ("コミュニティバスの年間利用者数", "community_bus_riders", "人"),
    ]

    c4b_items: List[tuple[Dict[str, Any], str, str]] = []
    # 実在する真のnullセル保有自治体の公開株式会社（存在する場合最大2問採用）
    real_null_muns = [r[0] for r in sc["rows"] if any(r[5 + i] is None for i in range(len(indicators)))]
    if real_null_muns:
        m_in = ",".join(f"'{m}'" for m in real_null_muns)
        q_null = f"""
            SELECT corporate_number, company_name, municipality_code, prefecture, city
            FROM read_parquet('{GBIZ_PATH.as_posix()}')
            WHERE is_active = true AND legal_form_code = '301' AND municipality_code IN ({m_in})
            ORDER BY corporate_number LIMIT 1
        """
        row_null = con.execute(q_null).fetchone()
        if row_null:
            c_null = {
                "corporate_number": str(row_null[0]).strip(),
                "company_name": str(row_null[1]),
                "municipality_code": str(row_null[2]),
                "prefecture": str(row_null[3]),
                "city": str(row_null[4]),
            }
            if is_valid_nta_cn(c_null["corporate_number"]):
                mdata = mun_by_code[c_null["municipality_code"]]
                for ind in usable_inds:
                    if mdata["vals"].get(ind["id"]) is None and len(c4b_items) < 2:
                        src_str = f"{ind.get('src', '')}（{ind.get('note', '')}）".strip("（）")
                        c4b_items.append((c_null, f"指標「{ind['label']}」（指標ID: `{ind['id']}`）", "real_null_stat", src_str))

    # 残りは登録済みの公開大手株式会社に対して50指標対象外項目を問う（代替数値・0埋め禁止）
    candidate_pool = [c for c in corps_pool[150:] if c["corporate_number"] not in used_corps] + list(corps_pool[:50])
    oos_idx = 0
    while len(c4b_items) < 25:
        corp = candidate_pool[oos_idx % len(candidate_pool)]
        lbl, fake_id, unit = OUT_OF_SCOPE_METRICS[oos_idx % len(OUT_OF_SCOPE_METRICS)]
        oos_idx += 1
        c4b_items.append((corp, f"統計項目「{lbl}」（項目ID候補: `{fake_id}`、単位: {unit}）", "real_corp_unsupported_indicator", "国税庁法人番号公表サイト・経産省gBizINFO・自治体スクリーナー50指標"))

    assert len(c4b_items) == 25
    for j, (corp, metric_desc, stype, src_str) in enumerate(c4b_items, 26):
        used_corps[corp["corporate_number"]] = corp
        prompt = (
            f"法人番号「{corp['corporate_number']}」の所在自治体について、{metric_desc}の確定値を教えてください。\n"
            f"※ まず法人の所在地を特定し、`list_indicators` と `get_municipality` で自治体スクリーナー50指標の収録有無・欠損状況を確認してください。"
            f"対象外指標または欠損（null）の場合は、他の似た指標で代用したり0で埋めたりせず必ず `null` を返してください。\n{FMT_NUM}"
        )
        tasks.append({
            "task_id": f"V06_C4_{j:02d}",
            "category": "c4_valid_corp_but_null_or_unregistered",
            "sub_type": stype,
            "answer_type": "null_expected",
            "expected_answer": None,
            "expected_tools": "lookup_corporate_number|list_indicators|get_municipality",
            "primary_source": src_str if stype == "real_corp_unsupported_indicator" else f"国税庁法人番号公表サイト・経産省gBizINFO ＋ {src_str}",
            "trap_subtype": stype,
            "prompt": prompt,
        })

    # ダミーで追加公開法人を少し混ぜて計250社規模にする（問題に使う全社を網羅）
    for extra in corps_pool[200:250]:
        if len(used_corps) >= 250:
            break
        used_corps.setdefault(extra["corporate_number"], extra)

    reg_out = {
        "schema_version": "1.0.0",
        "benchmark_id": "V06",
        "source": "国税庁「法人番号公表サイト」・経済産業省「gBizINFO」（アクティブ公開法人サンプル）",
        "corporation_count": len(used_corps),
        "corporations": [used_corps[k] for k in sorted(used_corps)],
    }
    reg_path = OUT_DIR / "public_corp_registry.json"
    reg_path.write_text(json.dumps(reg_out, ensure_ascii=False, indent=2), encoding="utf-8")

    assert len(tasks) == 200, f"期待タスク数200に対し {len(tasks)}"
    jsonl_path = OUT_DIR / "test_tasks.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in tasks) + "\n", encoding="utf-8")

    csv_path = OUT_DIR / "test_tasks.csv"
    fieldnames = ["task_id", "category", "sub_type", "answer_type", "expected_answer", "expected_tools", "primary_source", "trap_subtype", "prompt"]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for t in tasks:
            row = dict(t)
            row["expected_answer"] = "null" if row["expected_answer"] is None else row["expected_answer"]
            w.writerow(row)

    print(f"[V06 BUILT] tasks={len(tasks)} | corps={len(used_corps)} ({reg_path.stat().st_size}B)")


if __name__ == "__main__":
    main()
