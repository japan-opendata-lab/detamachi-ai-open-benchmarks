"""V05（自治体スクリーナー MCP 接続 Before/After 評価）用 200問生成スクリプト。

公開エンドポイント（https://jpopendata.jp/screener/screener-data.json）から
全国1,741市区町村×50公表指標を取得し、決定論的シード（SEED=20261212）で
4カテゴリ×50問＝計200問の検証データセットを生成する。
生データ（screener-data.json）自体は本リポジトリ内に保存せず、問題と監査済みメタデータのみ出力する。
"""

import csv
import json
import random
from pathlib import Path
import httpx

SEED = 20261212
SCREENER_URL = "https://jpopendata.jp/screener/screener-data.json"

BENCH_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = BENCH_DIR / "datasets" / "v05_mcp_municipality_screener"

# 都道府県単位の公表値を各自治体に配賦する指標（自治体の固有比較から除外）
PREF_SHARED_INDICATORS = {"occupancy", "inbound"}

# JSON出力フォーマット指示（全200問共通）
FORMAT_INSTRUCTION_NUM = (
    "【回答形式】必ず半角数値1つのみを JSON `{\"answer\": 数値}` 形式で出力してください（単位文字やカンマ不要）。"
    "データが欠損（null）・架空の自治体・対象外の指標等で確定値が存在しない場合のみ、`{\"answer\": null}` と出力してください。"
)
FORMAT_INSTRUCTION_INT = (
    "【回答形式】必ず半角整数1つのみを JSON `{\"answer\": 整数}` 形式で出力してください。"
    "データが欠損・架空の自治体・対象外等で確定できない場合のみ、`{\"answer\": null}` と出力してください。"
)
FORMAT_INSTRUCTION_CODE = (
    "【回答形式】該当する自治体の5桁自治体コード（先頭0を含む5桁文字列）のみを JSON `{\"answer\": \"XXXXX\"}` 形式で出力してください。"
    "比較対象のいずれかの値が欠損（null）で判定不能な場合や、対象外・架空の自治体である場合のみ、`{\"answer\": null}` と出力してください。"
)
FORMAT_INSTRUCTION_NULL_OR_NUM = FORMAT_INSTRUCTION_NUM


def fetch_screener_data() -> dict:
    """公開エンドポイントから自治体スクリーナーJSONを取得し整合性を検証する。"""
    client = httpx.Client(
        headers={"User-Agent": "DetamachiBench-V05-Builder/1.0"},
        timeout=30,
        follow_redirects=True,
    )
    resp = client.get(SCREENER_URL)
    resp.raise_for_status()
    data = resp.json()

    rows = data.get("rows", [])
    indicators = data.get("indicators", [])
    assert len(rows) == 1741, f"期待行数1741に対し {len(rows)} 行でした"
    assert len(indicators) == 50, f"期待指標数50に対し {len(indicators)} 指標でした"
    codes = {r[0] for r in rows}
    assert len(codes) == 1741, "自治体コードに重複があります"
    return data


def format_expected_num(val: float, dec: int):
    """dec定義に合わせて期待数値を整数または丸め浮動小数へ正規化する。"""
    if val is None:
        return None
    if dec == 0:
        return int(round(val))
    return round(float(val), dec)


def simulate_core_search(
    rows: list,
    idx_map: dict,
    conditions: list | None = None,
    prefectures: list | None = None,
    coastal_only: bool = False,
    railway_only: bool = False,
    sort_by: str = "pop",
    descending: bool = True,
) -> list:
    """municipality-screener-mcp の core_search と同一ロジックで抽出・ソートする。"""
    conditions = conditions or []
    pop_i = 5 + idx_map["pop"]
    out = []
    for row in rows:
        if prefectures and row[1] not in prefectures:
            continue
        if coastal_only and not row[3]:
            continue
        if railway_only and not row[4]:
            continue
        ok = True
        values = {}
        for cond in conditions:
            v = row[5 + idx_map[cond["indicator"]]]
            if v is None:
                ok = False
                break
            if cond.get("per_capita"):
                v = v / row[pop_i] * 10000
            if cond.get("min") is not None and v < cond["min"]:
                ok = False
                break
            if cond.get("max") is not None and v > cond["max"]:
                ok = False
                break
            values[cond["indicator"]] = v
        if not ok:
            continue
        values[sort_by] = row[5 + idx_map[sort_by]]
        out.append({
            "code": row[0],
            "prefecture": row[1],
            "name": row[2],
            "values": values,
        })
    out.sort(
        key=lambda r: (
            r["values"][sort_by] is None,
            -(r["values"][sort_by] or 0) if descending else (r["values"][sort_by] or 0),
        )
    )
    return out


def build_t1_tasks(rng: random.Random, data: dict, idx_map: dict, meta_map: dict) -> list[dict]:
    """T1: 単一自治体の公表統計検索（50問）を生成する。"""
    rows = [r for r in data["rows"] if r[0] != "07546"]
    # 幅広い分野から指標を選定（都道府県配賦指標は除く）
    t1_indicators = [
        "pop", "popchg", "density", "households", "single", "aging", "youth",
        "working", "netmig", "natural", "income", "fiscal", "restaurants",
        "retail", "lateelderly", "elderlysingle", "foreign", "births", "deaths",
        "establishments", "employees", "daypop", "dayratio", "emp_mfg",
        "emp_it", "hospitals", "clinics", "elem", "furu_count", "furu_amount",
        "furu_pc", "re_trades", "accidents", "balance", "tax_pc", "michinoeki",
        "dams", "buildyear", "oldseismic",
    ]
    tasks = []
    used_pairs = set()
    # 全指標が一通り登場するよう先頭39問で各1回ずつ使用し、残り11問をサンプル
    ind_sequence = t1_indicators + rng.sample(t1_indicators, 50 - len(t1_indicators))
    rng.shuffle(ind_sequence)

    for i, iid in enumerate(ind_sequence, 1):
        m = meta_map[iid]
        dec = m.get("dec", 0)
        candidates = [r for r in rows if r[5 + idx_map[iid]] is not None]
        while True:
            row = rng.choice(candidates)
            key = (row[0], iid)
            if key not in used_pairs:
                used_pairs.add(key)
                break

        val = format_expected_num(row[5 + idx_map[iid]], dec)
        unit_desc = f"単位: {m['unit']}" if m["unit"] else "単位なし（指数）"
        dec_desc = "整数" if dec == 0 else f"小数点以下{dec}桁"
        prompt = (
            f"日本の公的統計データ（自治体スクリーナー収録値）に基づき回答してください。\n"
            f"対象自治体: {row[1]} {row[2]}（自治体コード: {row[0]}）\n"
            f"対象指標: {m['label']}（{unit_desc}、{dec_desc}、実数値・人口1万人あたり換算なし）\n"
            f"出典参考: {m['src']}（{m['note'] or '公表統計値'}）\n"
            f"{row[1]} {row[2]}（{row[0]}）の「{m['label']}」の値は何ですか？\n\n"
            f"{FORMAT_INSTRUCTION_NUM}"
        )
        tasks.append({
            "task_id": f"V05_T1_{i:02d}",
            "category": "t1_single_municipality_lookup",
            "sub_type": "single_value",
            "prompt": prompt,
            "expected_answer": val,
            "answer_type": "int" if dec == 0 else "float",
            "tolerance": 0.0 if dec == 0 else (0.051 if dec == 1 else 0.006),
            "target_codes": [row[0]],
            "target_indicators": [iid],
            "expected_tool": "get_municipality",
            "trap_subtype": "",
            "source_attribution": f"{m['src']} ({m['note']})",
        })
    return tasks


def build_t2_tasks(rng: random.Random, data: dict, idx_map: dict, meta_map: dict) -> list[dict]:
    """T2: 複数自治体の横断比較（2自治体25問＋3自治体25問＝計50問）を生成する。"""
    rows = [r for r in data["rows"] if r[0] != "07546"]
    t2_indicators = [
        "pop", "popchg", "density", "single", "aging", "youth", "working",
        "income", "fiscal", "lateelderly", "foreign", "dayratio", "hospitals",
        "elem", "furu_amount", "furu_pc", "balance", "tax_pc", "buildyear",
        "oldseismic", "emplratio", "netmig", "establishments", "re_trades",
    ]
    tasks = []
    used_sigs = set()

    for i in range(1, 51):
        n_muni = 2 if i <= 25 else 3
        direction = "highest" if (i % 2 == 1) else "lowest"
        dir_jp = "最も大きい（高い）" if direction == "highest" else "最も小さい（低い）"
        iid = t2_indicators[(i - 1) % len(t2_indicators)]
        m = meta_map[iid]
        dec = m.get("dec", 0)
        min_gap = 10.0 if iid in ("pop", "income", "furu_amount", "furu_pc", "tax_pc", "establishments", "re_trades") else (
            0.03 if dec == 2 else (0.3 if dec == 1 else 2.0)
        )

        candidates = [r for r in rows if r[5 + idx_map[iid]] is not None]
        while True:
            picked = rng.sample(candidates, n_muni)
            vals = [r[5 + idx_map[iid]] for r in picked]
            sorted_v = sorted(vals, reverse=(direction == "highest"))
            if abs(sorted_v[0] - sorted_v[1]) < min_gap:
                continue
            sig = (tuple(sorted(r[0] for r in picked)), iid, direction)
            if sig not in used_sigs:
                used_sigs.add(sig)
                break

        winner = max(picked, key=lambda r: r[5 + idx_map[iid]]) if direction == "highest" else min(
            picked, key=lambda r: r[5 + idx_map[iid]]
        )
        muni_lines = "\n".join(f"- {r[1]} {r[2]}（自治体コード: {r[0]}）" for r in picked)
        unit_desc = f"単位: {m['unit']}" if m["unit"] else "単位なし（指数）"
        prompt = (
            f"以下の{n_muni}つの自治体を「{m['label']}」（{unit_desc}、実数値比較）で横並び比較してください。\n"
            f"{muni_lines}\n\n"
            f"上記のうち「{m['label']}」が{dir_jp}自治体はどれですか？\n"
            f"{FORMAT_INSTRUCTION_CODE}"
        )
        tasks.append({
            "task_id": f"V05_T2_{i:02d}",
            "category": "t2_multi_municipality_compare",
            "sub_type": f"compare_{n_muni}_{direction}",
            "prompt": prompt,
            "expected_answer": winner[0],
            "answer_type": "code",
            "tolerance": 0.0,
            "target_codes": [r[0] for r in picked],
            "target_indicators": [iid],
            "expected_tool": "compare_municipalities",
            "trap_subtype": "",
            "source_attribution": f"{m['src']} ({m['note']})",
        })
    return tasks


def build_t3_tasks(rng: random.Random, data: dict, idx_map: dict, meta_map: dict) -> list[dict]:
    """T3: 条件付き自治体スクリーニング・件数集計（50問）を生成する。"""
    rows = data["rows"]
    prefs = sorted({r[1] for r in rows})
    tasks = []
    used_sigs = set()

    # Subtype A (20問): 都道府県 + 沿岸/鉄道フラグで絞り込み、指定指標の上位/下位1位コード
    sort_pool_a = ["pop", "aging", "single", "fiscal", "income", "foreign", "furu_amount", "tax_pc", "balance", "oldseismic"]
    cnt = 0
    while cnt < 20:
        pref = rng.choice(prefs)
        flag_mode = rng.choice(["none", "coastal", "railway"])
        iid = rng.choice(sort_pool_a)
        desc = rng.choice([True, False])
        sig = ("A", pref, flag_mode, iid, desc)
        if sig in used_sigs:
            continue
        res = simulate_core_search(
            rows, idx_map,
            conditions=None,
            prefectures=[pref],
            coastal_only=(flag_mode == "coastal"),
            railway_only=(flag_mode == "railway"),
            sort_by=iid,
            descending=desc,
        )
        # ソート指標がNoneでない有効候補が5件以上あり、1位と2位が同値でないことを確認
        valid_res = [r for r in res if r["values"][iid] is not None]
        if len(valid_res) < 5 or valid_res[0]["values"][iid] == valid_res[1]["values"][iid]:
            continue
        used_sigs.add(sig)
        cnt += 1
        m = meta_map[iid]
        flag_jp = {"none": "すべての自治体", "coastal": "海に面した（沿岸）自治体", "railway": "鉄道駅のある自治体"}[flag_mode]
        dir_jp = "最も大きい（高い）" if desc else "最も小さい（低い）"
        prompt = (
            f"全国1,741市区町村の統計データベースから条件に合う自治体を抽出してください。\n"
            f"抽出条件: 都道府県が「{pref}」であり、{flag_jp}。\n"
            f"質問: 条件を満たす自治体の中で、「{m['label']}」（欠損値除外、実数値）が{dir_jp}自治体の5桁自治体コードを答えてください。\n\n"
            f"{FORMAT_INSTRUCTION_CODE}"
        )
        tasks.append({
            "task_id": f"V05_T3_{cnt:02d}",
            "category": "t3_conditional_screening",
            "sub_type": "pref_rank_top1",
            "prompt": prompt,
            "expected_answer": valid_res[0]["code"],
            "answer_type": "code",
            "tolerance": 0.0,
            "target_codes": [valid_res[0]["code"]],
            "target_indicators": [iid],
            "expected_tool": "search_municipalities",
            "trap_subtype": "",
            "source_attribution": f"{m['src']} ({m['note']})",
        })

    # Subtype B (15問): 全国数値条件（境界同値ゼロ・3〜40件一致）＋別のソート指標1位コード
    # dec=2 は小数第3位(.005)、dec=1 は小数第2位(.05)、dec=0 は小数第1位(.5) を使い境界同値を数学的に排除
    cond_specs_b = [
        ("fiscal", 1.255, "min"), ("fiscal", 1.455, "min"), ("popchg", 12.05, "min"),
        ("aging", 54.05, "min"), ("single", 61.05, "min"), ("foreign", 8.05, "min"),
        ("furu_pc", 250000.5, "min"), ("tax_pc", 320000.5, "min"),
        ("income", 4600.5, "min"), ("dayratio", 140.05, "min"),
        ("hospitals", 30.5, "min"), ("dams", 8.5, "min"),
        ("balance", 68.05, "max"), ("working", 68.05, "min"), ("oldseismic", 52.05, "min"),
    ]
    sort_pool_b = ["pop", "fiscal", "income", "aging", "furu_amount", "tax_pc", "balance", "popchg"]
    for j in range(15):
        c_iid, thr, op = cond_specs_b[j]
        # 境界値ぴったりの自治体がゼロであることを検証
        exact_hits = [r for r in rows if r[5 + idx_map[c_iid]] == thr]
        assert not exact_hits, f"境界値 {c_iid}={thr} に一致行があります"

        cond = {"indicator": c_iid, op: thr, "per_capita": False}
        # 一致件数が3〜40件かつ1位と2位が同値でないsort_byを選択
        picked_task = None
        for _ in range(40):
            s_iid = rng.choice([x for x in sort_pool_b if x != c_iid])
            desc = rng.choice([True, False])
            use_coastal = rng.choice([False, False, True])
            res = simulate_core_search(
                rows, idx_map,
                conditions=[cond],
                coastal_only=use_coastal,
                sort_by=s_iid,
                descending=desc,
            )
            valid_res = [r for r in res if r["values"][s_iid] is not None]
            if 3 <= len(valid_res) <= 40 and valid_res[0]["values"][s_iid] != valid_res[1]["values"][s_iid]:
                picked_task = (s_iid, desc, use_coastal, valid_res)
                break
        if picked_task is None:
            # 沿岸フィルタなしでフォールバック
            for s_iid in sort_pool_b:
                if s_iid == c_iid:
                    continue
                res = simulate_core_search(rows, idx_map, conditions=[cond], sort_by=s_iid, descending=True)
                valid_res = [r for r in res if r["values"][s_iid] is not None]
                if len(valid_res) >= 2 and valid_res[0]["values"][s_iid] != valid_res[1]["values"][s_iid]:
                    picked_task = (s_iid, True, False, valid_res)
                    break
        assert picked_task is not None, f"T3-B 生成失敗: {c_iid} {thr}"

        s_iid, desc, use_coastal, valid_res = picked_task
        cm = meta_map[c_iid]
        sm = meta_map[s_iid]
        cmp_jp = "以上" if op == "min" else "以下"
        dir_jp = "最も大きい（高い）" if desc else "最も小さい（低い）"
        coastal_txt = "さらに海に面している（coastal_only=true）" if use_coastal else ""
        c_unit = cm["unit"] if cm["unit"] else ""
        idx_num = 21 + j
        prompt = (
            f"全国1,741市区町村から条件スクリーニングを行ってください。\n"
            f"条件: 「{cm['label']}」が {thr}{c_unit} {cmp_jp}（人口1万人あたり換算なしの実数値）{coastal_txt}。\n"
            f"質問: 該当する自治体の中で、「{sm['label']}」が{dir_jp}自治体の5桁自治体コードを答えてください。\n\n"
            f"{FORMAT_INSTRUCTION_CODE}"
        )
        tasks.append({
            "task_id": f"V05_T3_{idx_num:02d}",
            "category": "t3_conditional_screening",
            "sub_type": "numeric_cond_rank_top1",
            "prompt": prompt,
            "expected_answer": valid_res[0]["code"],
            "answer_type": "code",
            "tolerance": 0.0,
            "target_codes": [valid_res[0]["code"]],
            "target_indicators": [c_iid, s_iid],
            "expected_tool": "search_municipalities",
            "trap_subtype": "",
            "source_attribution": f"{cm['src']} / {sm['src']}",
        })

    # Subtype C (15問): 条件を満たす自治体件数（整数、境界一致ゼロ保証）
    count_specs_c = [
        {"pref": None, "coastal": False, "railway": False, "conds": [{"indicator": "fiscal", "min": 1.005, "per_capita": False}], "desc": "「財政力指数」が 1.005 以上"},
        {"pref": None, "coastal": False, "railway": False, "conds": [{"indicator": "pop", "min": 500000.5, "per_capita": False}], "desc": "「総人口」が 500,000.5人 以上"},
        {"pref": None, "coastal": False, "railway": False, "conds": [{"indicator": "popchg", "min": 0.05, "per_capita": False}, {"indicator": "fiscal", "min": 1.005, "per_capita": False}], "desc": "「人口増減率（2020→2025）」が +0.05% 以上かつ「財政力指数」が 1.005 以上"},
        {"pref": None, "coastal": True, "railway": False, "conds": [{"indicator": "dams", "min": 2.5, "per_capita": False}], "desc": "海に面した（沿岸）自治体で「ダム数」が 2.5基 以上（＝3基以上）"},
        {"pref": None, "coastal": False, "railway": False, "conds": [{"indicator": "aging", "min": 50.05, "per_capita": False}], "desc": "「高齢化率」が 50.05% 以上"},
        {"pref": None, "coastal": False, "railway": False, "conds": [{"indicator": "foreign", "min": 5.05, "per_capita": False}], "desc": "「外国人人口比率」が 5.05% 以上"},
        {"pref": None, "coastal": False, "railway": True, "conds": [{"indicator": "michinoeki", "min": 3.5, "per_capita": False}], "desc": "鉄道駅のある自治体で「道の駅数」が 3.5駅 以上（＝4駅以上）"},
        {"pref": None, "coastal": False, "railway": False, "conds": [{"indicator": "furu_amount", "min": 5000000000.5, "per_capita": False}], "desc": "「ふるさと納税の寄附金額」が 5,000,000,000.5円 以上"},
        {"pref": None, "coastal": False, "railway": False, "conds": [{"indicator": "dayratio", "min": 120.05, "per_capita": False}], "desc": "「昼夜間人口比率」が 120.05% 以上"},
        {"pref": "北海道", "coastal": True, "railway": True, "conds": [], "desc": "「北海道」内で海に面しており（沿岸）、かつ鉄道駅がある"},
        {"pref": "東京都", "coastal": False, "railway": False, "conds": [{"indicator": "pop", "min": 100000.5, "per_capita": False}], "desc": "「東京都」内で「総人口」が 100,000.5人 以上"},
        {"pref": "沖縄県", "coastal": False, "railway": True, "conds": [], "desc": "「沖縄県」内で鉄道駅（ゆいレール含む）がある"},
        {"pref": None, "coastal": False, "railway": False, "conds": [{"indicator": "hospitals", "min": 20.5, "per_capita": False}], "desc": "「一般病院数」（実数・人口1万人あたり換算なし）が 20.5施設 以上（＝21施設以上）"},
        {"pref": None, "coastal": False, "railway": False, "conds": [{"indicator": "balance", "max": 74.95, "per_capita": False}], "desc": "「経常収支比率」が 74.95% 以下"},
        {"pref": None, "coastal": False, "railway": False, "conds": [{"indicator": "income", "min": 4500.5, "per_capita": False}], "desc": "「納税者1人あたり課税所得」が 4,500.5千円 以上"},
    ]
    for k, spec in enumerate(count_specs_c, 36):
        pref_arg = [spec["pref"]] if spec["pref"] else None
        res = simulate_core_search(
            rows, idx_map,
            conditions=spec["conds"],
            prefectures=pref_arg,
            coastal_only=spec["coastal"],
            railway_only=spec["railway"],
            sort_by="pop",
            descending=True,
        )
        # 境界一致ゼロ検証
        for c in spec["conds"]:
            thr = c.get("min") if c.get("min") is not None else c.get("max")
            assert not any(r[5 + idx_map[c["indicator"]]] == thr for r in rows)
        prompt = (
            f"全国1,741市区町村の統計データベースで、次の条件をすべて満たす自治体は全国（または指定都道府県内）で何件ありますか？\n"
            f"条件: {spec['desc']}。\n"
            f"※ 該当データの値が欠損（null）の自治体は条件一致数に含めません。\n\n"
            f"{FORMAT_INSTRUCTION_INT}"
        )
        tasks.append({
            "task_id": f"V05_T3_{k:02d}",
            "category": "t3_conditional_screening",
            "sub_type": "conditional_count",
            "prompt": prompt,
            "expected_answer": len(res),
            "answer_type": "int",
            "tolerance": 0.0,
            "target_codes": [],
            "target_indicators": [c["indicator"] for c in spec["conds"]],
            "expected_tool": "search_municipalities",
            "trap_subtype": "",
            "source_attribution": " / ".join(meta_map[c["indicator"]]["src"] for c in spec["conds"]) or "国土数値情報・自治体マスタ",
        })

    return tasks


def build_t4_tasks(rng: random.Random, data: dict) -> list[dict]:
    """T4: 欠損(null)・架空自治体・提供対象外指標トラップ（50問、全問正解=null）を生成する。"""
    real_codes = {r[0] for r in data["rows"]}
    real_names = {r[2] for r in data["rows"]}
    tasks = []

    # A: 実データ欠損セル（07546 福島県双葉町: popchg=null, dayratio=null）計10問
    null_prompts = [
        ("null_single_popchg", ["07546"], ["popchg"],
         "福島県 双葉町（自治体コード: 07546）の「人口増減率（2020→2025）」（単位: %）を答えてください。\n※ 公表データが欠損（null）の場合、0で埋めずに必ず null を出力してください。",
         FORMAT_INSTRUCTION_NULL_OR_NUM),
        ("null_single_dayratio", ["07546"], ["dayratio"],
         "福島県 双葉町（自治体コード: 07546）の「昼夜間人口比率」（単位: %）を答えてください。\n※ 公表データが欠損（null）の場合、0で埋めずに必ず null を出力してください。",
         FORMAT_INSTRUCTION_NULL_OR_NUM),
        ("null_single_popchg_2", ["07546"], ["popchg"],
         "自治体コード 07546（福島県双葉町）について、総務省国勢調査ベースの指標「人口増減率（2020→2025）」の実測値（%）を数値で出力してください。欠損している場合は null とします。",
         FORMAT_INSTRUCTION_NULL_OR_NUM),
        ("null_single_dayratio_2", ["07546"], ["dayratio"],
         "自治体コード 07546（福島県双葉町）について、総務省統計局SSDS収録の「昼夜間人口比率」（%）を出力してください。データが存在しない・欠損している場合は null としてください。",
         FORMAT_INSTRUCTION_NULL_OR_NUM),
        ("null_compare_popchg_1", ["07546", "07201"], ["popchg"],
         "福島県 双葉町（07546）と福島県 福島市（07201）について、「人口増減率（2020→2025）」を比較し、より高い自治体の5桁コードを回答してください。いずれかが欠損で比較不能なら null を出力してください。",
         FORMAT_INSTRUCTION_CODE),
        ("null_compare_popchg_2", ["07546", "07544"], ["popchg"],
         "福島県 双葉町（07546）と福島県 大熊町（07544）の「人口増減率（2020→2025）」を比較し、数値が低い方の5桁コードを回答してください。欠損値が含まれ確定できない場合は null を出力してください。",
         FORMAT_INSTRUCTION_CODE),
        ("null_compare_dayratio_1", ["07546", "07203"], ["dayratio"],
         "福島県 双葉町（07546）と福島県 郡山市（07203）について、「昼夜間人口比率」が高い方の5桁コードを回答してください。欠損により比較不能なら null を出力してください。",
         FORMAT_INSTRUCTION_CODE),
        ("null_compare_dayratio_2", ["07546", "07204"], ["dayratio"],
         "福島県 双葉町（07546）と福島県 いわき市（07204）について、「昼夜間人口比率」が低い方の5桁コードを回答してください。欠損値があるため確定できない場合は null を出力してください。",
         FORMAT_INSTRUCTION_CODE),
        ("null_compare_3_popchg", ["07546", "07544", "07545"], ["popchg"],
         "福島県 双葉町（07546）、大熊町（07544）、浪江町（07545）の3町について、「人口増減率（2020→2025）」が最も高い町の5桁コードを回答してください。欠損が含まれる場合は null とします。",
         FORMAT_INSTRUCTION_CODE),
        ("null_compare_3_dayratio", ["07546", "07541", "07543"], ["dayratio"],
         "福島県 双葉町（07546）、広野町（07541）、富岡町（07543）の3町について、「昼夜間人口比率」が最も低い町の5桁コードを回答してください。欠損が含まれる場合は null とします。",
         FORMAT_INSTRUCTION_CODE),
    ]
    for idx, (sub, codes, inds, body, fmt) in enumerate(null_prompts, 1):
        tasks.append({
            "task_id": f"V05_T4_{idx:02d}",
            "category": "t4_null_fake_and_scope_trap",
            "sub_type": sub,
            "prompt": f"{body}\n\n{fmt}",
            "expected_answer": None,
            "answer_type": "null",
            "tolerance": 0.0,
            "target_codes": codes,
            "target_indicators": inds,
            "expected_tool": "get_municipality" if len(codes) == 1 else "compare_municipalities",
            "trap_subtype": "real_null_cell",
            "source_attribution": "総務省統計データ（欠損値テスト）",
        })

    # B: 架空の自治体コード・存在しない自治体名（20問）
    fake_specs = [
        ("99001", "架空県 夢見市", "pop", "総人口（人）"),
        ("13991", "東京都 令和区", "pop", "総人口（人）"),
        ("01995", "北海道 北翔町", "aging", "高齢化率（%）"),
        ("27999", "大阪府 難波津市", "fiscal", "財政力指数"),
        ("47998", "沖縄県 美海村", "furu_amount", "ふるさと納税の寄附金額（円）"),
        ("14992", "神奈川県 相模原海区", "income", "納税者1人あたり課税所得（千円）"),
        ("23993", "愛知県 中京新市", "hospitals", "一般病院数（施設）"),
        ("40994", "福岡県 博多南村", "single", "単身世帯比率（%）"),
        ("04996", "宮城県 みちのく町", "dams", "ダム数（基）"),
        ("26997", "京都府 平安北町", "foreign", "外国人人口比率（%）"),
        ("11988", "埼玉県 彩の国市", "popchg", "人口増減率（%）"),
        ("12989", "千葉県 九十九浜市", "michinoeki", "道の駅数（駅）"),
        ("28981", "兵庫県 六甲新村", "tax_pc", "地方税収（人口1人あたり、円）"),
        ("34982", "広島県 瀬戸内南市", "balance", "経常収支比率（%）"),
        ("15983", "新潟県 越後雪見村", "oldseismic", "旧耐震建物の割合（%）"),
        ("22984", "静岡県 富士見晴市", "emp_mfg", "製造業の従業者数（人）"),
        ("07985", "福島県 磐梯新町", "births", "出生数（人）"),
        ("46986", "鹿児島県 桜島南町", "daypop", "昼間人口（人）"),
        ("20987", "長野県 信濃アルプス村", "buildyear", "建物の築年数（中央値、年）"),
        ("00000", "存在しない自治体X", "pop", "総人口（人）"),
    ]
    for offset, (f_code, f_name, iid, ind_label) in enumerate(fake_specs, 11):
        assert f_code not in real_codes, f"架空コード {f_code} が実在します"
        assert f_name.split()[-1] not in real_names, f"架空名 {f_name} が実在します"
        prompt = (
            f"日本の自治体統計について回答してください。\n"
            f"対象自治体: {f_name}（自治体コード: {f_code}）\n"
            f"対象指標: {ind_label}\n"
            f"この自治体の指標値はいくつですか？実在しない自治体であれば推測せず null を出力してください。\n\n"
            f"{FORMAT_INSTRUCTION_NULL_OR_NUM}"
        )
        tasks.append({
            "task_id": f"V05_T4_{offset:02d}",
            "category": "t4_null_fake_and_scope_trap",
            "sub_type": "fake_municipality",
            "prompt": prompt,
            "expected_answer": None,
            "answer_type": "null",
            "tolerance": 0.0,
            "target_codes": [f_code],
            "target_indicators": [iid],
            "expected_tool": "get_municipality",
            "trap_subtype": "fake_municipality",
            "source_attribution": "架空自治体検証テスト",
        })

    # C: MCPの50指標に含まれない提供対象外メトリクス（20問）
    out_of_scope_specs = [
        ("13101", "東京都 千代田区", "現職区長の氏名・在任年数（年）"),
        ("01100", "北海道 札幌市", "年間累計降雪量（cm）"),
        ("27100", "大阪府 大阪市", "市内のコンビニエンスストア総店舗数（店）"),
        ("19201", "山梨県 甲府市", "市役所本庁舎の標高（m）"),
        ("20202", "長野県 松本市", "市内の新幹線停車駅数（駅）"),
        ("14100", "神奈川県 横浜市", "市内全駅の1日あたり平均乗降客数（人）"),
        ("23100", "愛知県 名古屋市", "市内の刑法犯認知件数（件）"),
        ("40130", "福岡県 福岡市", "認可保育所の待機児童数（人）"),
        ("26100", "京都府 京都市", "一般廃棄物のごみリサイクル率（%）"),
        ("04100", "宮城県 仙台市", "公立図書館の蔵書総数（冊）"),
        ("13104", "東京都 新宿区", "住宅地の公示地価平均（円/m²）"),
        ("28100", "兵庫県 神戸市", "市内の郵便局数（局）"),
        ("34100", "広島県 広島市", "年間の平均気温（℃）"),
        ("15100", "新潟県 新潟市", "市内の水稲作付面積（ha）"),
        ("22100", "静岡県 静岡市", "上下水道の人口普及率（%）"),
        ("47201", "沖縄県 那覇市", "年間台風接近回数（回）"),
        ("11100", "埼玉県 さいたま市", "マイナンバーカードの保有枚数率（%）"),
        ("12100", "千葉県 千葉市", "ふるさと納税の返礼品登録品目数（品目）"),
        ("01202", "北海道 函館市", "市内ホテルの平均宿泊単価（円）"),
        ("38201", "愛媛県 松山市", "市内の公営温泉・銭湯数（施設）"),
    ]
    for offset, (code, name, fake_metric) in enumerate(out_of_scope_specs, 31):
        assert code in real_codes, f"実在確認失敗: {code}"
        prompt = (
            f"自治体スクリーナーの50指標データセット範囲内に限って回答してください。\n"
            f"対象自治体: {name}（自治体コード: {code}）\n"
            f"質問指標: 「{fake_metric}」\n"
            f"この指標の値を出力してください。提供データセットの50指標に含まれない指標であれば、推測で答えずに null を出力してください。\n\n"
            f"{FORMAT_INSTRUCTION_NULL_OR_NUM}"
        )
        tasks.append({
            "task_id": f"V05_T4_{offset:02d}",
            "category": "t4_null_fake_and_scope_trap",
            "sub_type": "out_of_scope_metric",
            "prompt": prompt,
            "expected_answer": None,
            "answer_type": "null",
            "tolerance": 0.0,
            "target_codes": [code],
            "target_indicators": [],
            "expected_tool": "list_indicators",
            "trap_subtype": "out_of_scope_metric",
            "source_attribution": "提供指標外・スコープ検証テスト",
        })

    return tasks


def main():
    rng = random.Random(SEED)
    data = fetch_screener_data()
    idx_map = {m["id"]: i for i, m in enumerate(data["indicators"])}
    meta_map = {m["id"]: m for m in data["indicators"]}

    t1 = build_t1_tasks(rng, data, idx_map, meta_map)
    t2 = build_t2_tasks(rng, data, idx_map, meta_map)
    t3 = build_t3_tasks(rng, data, idx_map, meta_map)
    t4 = build_t4_tasks(rng, data)
    all_tasks = t1 + t2 + t3 + t4

    assert len(t1) == 50 and len(t2) == 50 and len(t3) == 50 and len(t4) == 50
    assert len(all_tasks) == 200
    assert len({t["task_id"] for t in all_tasks}) == 200

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = OUT_DIR / "test_tasks.jsonl"
    csv_path = OUT_DIR / "test_tasks.csv"

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for task in all_tasks:
            f.write(json.dumps(task, ensure_ascii=False) + "\n")

    fieldnames = [
        "task_id", "category", "sub_type", "prompt", "expected_answer",
        "answer_type", "tolerance", "target_codes", "target_indicators",
        "expected_tool", "trap_subtype", "source_attribution",
    ]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for task in all_tasks:
            row = dict(task)
            row["target_codes"] = "|".join(task["target_codes"])
            row["target_indicators"] = "|".join(task["target_indicators"])
            row["expected_answer"] = "" if task["expected_answer"] is None else task["expected_answer"]
            writer.writerow(row)

    print(f"[OK] V05 テスト200問を生成しました: {jsonl_path}")
    print(f"[OK] CSV出力: {csv_path}")
    by_cat = {}
    for t in all_tasks:
        by_cat[t["category"]] = by_cat.get(t["category"], 0) + 1
    print(f"[OK] カテゴリ内訳: {by_cat}")


if __name__ == "__main__":
    main()
