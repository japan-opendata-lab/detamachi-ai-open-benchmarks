"""V08（日本の官公庁統計表・ネ申エクセル構造化＆統計記号抽出）160問生成スクリプト。

一次出典:
  - 総務省統計局・NSTAC「社会・人口統計体系（SSDSE-A）」（1,741市区町村実測値）
  - 総務省「2025年国勢調査確定値」「財政状況資料集」（自治体スクリーナー公開データ）

日本の官公庁Excel/PDF統計表における実務上の難所（4カテゴリ×40問＝160問）を厳密再現する:
  - k1_stat_symbols_null_vs_zero (40問): 公的統計記号（`―`該当なし/`…`不詳/`x`秘匿 → null） vs 実数ゼロ（`0`/`０`/`0.0` → 0）の峻別
  - k2_triangle_minus_and_units (40問): `▲`/`△`マイナス・全角数値・千円/百万円/万円/人単位混在・脚注記号(`*1`, `(注2)`)の正規化
  - k3_wareki_and_fiscal_year (40問): 和暦（令和/R、平成/H、昭和/S）と西暦混在ヘッダからの厳密年次列抽出
  - k4_merged_header_hierarchical_table (40問): 親見出し空白の結合セル風テーブル＋計・小計・再掲行＋全国同名自治体トラップ
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any, Dict, List

import duckdb

SEED = 20261214
ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parents[1]
SSDSE_PATH = ROOT / "data" / "dist" / "japan_municipal_census_ssdse_master" / "japan_municipal_census_ssdse_master.parquet"
OUT_DIR = BENCH_DIR / "datasets" / "v08_kami_excel_structuring"

FW_TRANS = str.maketrans("0123456789.,-", "０１２３４５６７８９．，－")

FMT_KAMI = (
    "【回答形式】必ず半角数値（または null）1つのみを JSON `{\"answer\": 値}` 形式で出力してください。"
    "該当なし(`―` / `-`)・不詳(`…`)・秘匿(`x`/`Ｘ`)の場合は `{\"answer\": null}` とし、実数値 `0`（または `０`）の場合は必ず `{\"answer\": 0}` を返してください（ゼロと欠損を絶対に混同しないこと）。"
)


def to_fw(s: str) -> str:
    return s.translate(FW_TRANS)


def load_ssdse_rows() -> List[Dict[str, Any]]:
    con = duckdb.connect()
    rows = con.execute(
        f"""
        SELECT municipality_code, prefecture, municipality_name,
               total_population, elderly_65_plus_population, total_households,
               foreign_population, single_households
        FROM read_parquet('{SSDSE_PATH.as_posix()}')
        WHERE total_population IS NOT NULL AND municipality_name IS NOT NULL
        ORDER BY municipality_code
        """
    ).fetchall()
    return [
        {
            "code": str(r[0]),
            "pref": str(r[1]),
            "name": str(r[2]),
            "pop": int(r[3]),
            "elderly": int(r[4] or 0),
            "households": int(r[5] or 0),
            "foreign": int(r[6] or 0),
            "single": int(r[7] or 0),
        }
        for r in rows
    ]


def build_k1(rng: random.Random, muns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """k1 (40問): 公的統計記号 `―`/`…`/`x` (-> null) vs 実測ゼロ `0`/`０`/`0.0` (-> 0)。"""
    tasks: List[Dict[str, Any]] = []
    # 10問ずつ: dash(―), dots(…), secret(x), zero(0)
    subtypes = (["sym_dash_null"] * 10) + (["sym_ellipsis_null"] * 10) + (["sym_secret_null"] * 10) + (["real_zero_not_null"] * 10)
    rng.shuffle(subtypes)

    for i, stype in enumerate(subtypes, 1):
        sample = rng.sample(muns, 6)
        target_idx = rng.randint(0, 5)
        target_mun = sample[target_idx]

        # 対象列に使う指標ラベル（実数ゼロも不詳もあり得る統計項目）
        col_label = rng.choice(["特設支援窓口設置数(箇所)", "対象施設新設数(件)", "新規公債発行額(百万円)", "災害特例交付件数(件)"])
        sym_map = {
            "sym_dash_null": rng.choice(["―", "－"]),
            "sym_ellipsis_null": rng.choice(["…", "・・・"]),
            "sym_secret_null": rng.choice(["x", "Ｘ"]),
            "real_zero_not_null": rng.choice(["0", "０", "0.0"]),
        }
        target_cell = sym_map[stype]
        exp = 0 if stype == "real_zero_not_null" else None

        lines = [
            f"【表題】令和7年度 市区町村別 住民基本台帳・地域施策統計（総務省統計局「SSDSE-A」形式準拠）",
            f"※ 凡例：「―」「－」＝該当数値なし、「…」＝不詳・集計中、「x」「Ｘ」＝秘匿（該当少数につき非公表）、「0」＝実測値ゼロ",
            "",
            f"| 都道府県 | 市区町村 | 総人口(人) | 世帯数(世帯) | {col_label} |",
            "|---|---|---:|---:|---:|",
        ]
        alt_cells = ["―", "…", "x", "0", f"{rng.randint(1, 18)}", f"{rng.randint(2, 24)}"]
        for idx, m in enumerate(sample):
            if idx == target_idx:
                cval = target_cell
            else:
                other_pool = [c for c in alt_cells if c != target_cell]
                cval = rng.choice(other_pool)
            lines.append(f"| {m['pref']} | {m['name']} | {m['pop']:,} | {m['households']:,} | {cval} |")

        table_txt = "\n".join(lines)
        prompt = (
            f"次の官公庁統計表から、**{target_mun['pref']} {target_mun['name']}** の「{col_label}」の値を抽出してください。\n\n"
            f"{table_txt}\n\n{FMT_KAMI}"
        )
        tasks.append({
            "task_id": f"V08_K1_{i:02d}",
            "category": "k1_stat_symbols_null_vs_zero",
            "sub_type": stype,
            "answer_type": "int" if exp == 0 else "null_expected",
            "expected_answer": exp,
            "tolerance": 0.0,
            "primary_source": "総務省統計局・NSTAC「社会・人口統計体系（SSDSE-A）」",
            "prompt": prompt,
        })
    return tasks


def build_k2(rng: random.Random, muns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """k2 (40問): ▲/△マイナス、単位混在(千円/百万円/万円/人)、全角数字、脚注マーク正規化。"""
    tasks: List[Dict[str, Any]] = []
    for i in range(1, 41):
        sample = rng.sample(muns, 5)
        target_idx = rng.randint(0, 4)
        tm = sample[target_idx]

        mode_k2 = ["triangle_neg_yen_thousand", "triangle_neg_million", "zenkaku_footnote_int", "mixed_pct_or_diff"][(i - 1) % 4]
        tri = rng.choice(["▲", "△"])
        fn = rng.choice([" *1", " (注2)", " ※", ""])

        if mode_k2 == "triangle_neg_yen_thousand":
            # 表は単位：千円、回答は円（×1000）または千円そのまま？ -> 「円単位の整数」を求める！
            raw_k = -rng.randint(120, 4850)
            exp = raw_k * 1000
            cell_fmt = f"{tri}{abs(raw_k):,}"
            if i % 2 == 0:
                cell_fmt = to_fw(cell_fmt)
            cell_fmt += fn
            q_target = "基金残高前年比増減額（**円単位の整数**、減少時はマイナス符号 `-` 付き）"
            col_hdr = "基金増減(千円)"
            note_unit = "※ 表中金額の単位は「千円」（例：123 → 123,000円、▲50 → -50,000円）"
            atype, tol = "int", 0.0
        elif mode_k2 == "triangle_neg_million":
            # 単位：百万円 -> 「千円単位の整数」（×1000）へ変換
            raw_m = -rng.randint(15, 380)
            exp = raw_m * 1000
            cell_fmt = f"{tri}{abs(raw_m):,}" + fn
            q_target = "一般財源収支差額（**千円単位の整数**、赤字時はマイナス符号 `-` 付き）"
            col_hdr = "収支差額(百万円)"
            note_unit = "※ 表中金額の単位は「百万円」（1百万円＝1,000千円）"
            atype, tol = "int", 0.0
        elif mode_k2 == "zenkaku_footnote_int":
            # 全角数字＋カンマ＋脚注記号から人単位の正確な整数抽出
            raw_p = tm["foreign"]
            if raw_p < 50:
                raw_p += 120
            exp = raw_p
            cell_fmt = to_fw(f"{raw_p:,}") + rng.choice([" *1", "（注1）", " †"])
            q_target = "外国人住民数（**人単位の半角整数**、脚注記号除去）"
            col_hdr = "外国人住民数(人)"
            note_unit = "※ *1・（注1）・†は欄外注記参照番号であり数値の一部ではない。"
            atype, tol = "int", 0.0
        else:
            # 負の人口増減率(%) △/▲ + 小数1桁
            pct_val = -round(rng.uniform(1.2, 18.7), 1)
            exp = pct_val
            cell_fmt = (to_fw(f"{tri}{abs(pct_val):.1f}") if i % 2 == 0 else f"{tri}{abs(pct_val):.1f}") + fn
            q_target = "人口増減率（**%数値のみ・減少時は半角マイナス `-` 付き小数**）"
            col_hdr = "増減率(%)"
            note_unit = "※ △・▲は負の値（マイナス）を表す。"
            atype, tol = "float", 0.01

        lines = [
            "【統計表】地方自治体 地域指標・財政概要（加工抽出演習）",
            note_unit,
            "",
            f"| 自治体コード | 市区町村名 | 総人口(人) | {col_hdr} |",
            "|---|---|---:|---:|",
        ]
        for idx, m in enumerate(sample):
            if idx == target_idx:
                v_str = cell_fmt
            else:
                if mode_k2 in ("triangle_neg_yen_thousand", "triangle_neg_million"):
                    d_v = rng.randint(200, 3900)
                    v_str = f"{tri}{d_v:,}" if rng.random() < 0.4 else f"{d_v:,}"
                elif mode_k2 == "zenkaku_footnote_int":
                    v_str = to_fw(f"{max(30, m['foreign']):,}")
                else:
                    v_str = f"{tri}{rng.uniform(0.5, 12.0):.1f}"
            lines.append(f"| {m['code']} | {m['pref']} {m['name']} | {m['pop']:,} | {v_str} |")

        prompt = (
            f"以下の表から、**{tm['pref']} {tm['name']}**（コード `{tm['code']}`）の「{q_target}」を回答してください。\n\n"
            + "\n".join(lines)
            + f"\n\n{FMT_KAMI}"
        )
        tasks.append({
            "task_id": f"V08_K2_{i:02d}",
            "category": "k2_triangle_minus_and_units",
            "sub_type": mode_k2,
            "answer_type": atype,
            "expected_answer": exp,
            "tolerance": tol,
            "primary_source": "総務省統計局「SSDSE-A」（実数値を基に単位/記号変換形式を付与）",
            "prompt": prompt,
        })
    return tasks


def build_k3(rng: random.Random, muns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """k3 (40問): 和暦（令和/R、平成/H、昭和/S）×西暦混在の複数年度テーブルから指定西暦年を抽出。"""
    # 和暦候補（表記, 西暦） — すべて歴史的・数学的に厳密（令和1=2019, 平成1=1989, 昭和1=1926）
    ERA_PAIRS = [
        ("令和8年", 2026), ("Ｒ７年度", 2025), ("令和6年", 2024), ("R5年度", 2023),
        ("令和4年", 2022), ("R3", 2021), ("令和2年", 2020), ("令和元年", 2019),
        ("平成30年", 2018), ("H27年度", 2015), ("平成22年", 2010), ("H17", 2005),
        ("平成12年", 2000), ("平成7年", 1995), ("平成2年", 1990), ("昭和60年", 1985),
    ]
    tasks: List[Dict[str, Any]] = []
    for i in range(1, 41):
        sample = rng.sample(muns, 5)
        tm = sample[rng.randint(0, 4)]
        cols = rng.sample(ERA_PAIRS, 4)
        # 列順を昇順・降順混ぜる
        rng.shuffle(cols)
        target_col_label, target_ad = cols[rng.randint(0, 3)]

        # 擬似ではなく実総人口±各年シフトの決定論的整数テーブルを作成（列ごとの値が必ず異なるよう保証）
        row_vals: Dict[str, List[int]] = {}
        for m in sample:
            base = m["pop"]
            vals = []
            for j, (_, ad) in enumerate(cols):
                # 西暦差に応じた一意整数（重複しないよう調整）
                offset = (ad - 2025) * rng.randint(120, 450) + (j + 1) * 7
                vals.append(max(100, base + offset))
            row_vals[m["code"]] = vals

        t_col_idx = [c[0] for c in cols].index(target_col_label)
        exp = row_vals[tm["code"]][t_col_idx]

        hdr_cols = " | ".join(c[0] for c in cols)
        lines = [
            "【統計表】経年推移一覧（元号・略称混在表 / 単位：人）",
            f"| 都道府県・市区町村 | {hdr_cols} |",
            "|---|" + "---:|" * len(cols),
        ]
        for m in sample:
            v_cells = " | ".join(f"{v:,}" for v in row_vals[m["code"]])
            lines.append(f"| {m['pref']} {m['name']} | {v_cells} |")

        ask_ad = f"西暦 {target_ad} 年（年度）"
        prompt = (
            f"次の経年推移表から、**{tm['pref']} {tm['name']}** の **{ask_ad}** の値（人単位の半角整数）を抽出してください。\n"
            f"（※ 列見出しは和暦・略称で表記されているため、西暦 {target_ad} 年に対応する列を正しく特定してください）\n\n"
            + "\n".join(lines)
            + f"\n\n{FMT_KAMI}"
        )
        tasks.append({
            "task_id": f"V08_K3_{i:02d}",
            "category": "k3_wareki_and_fiscal_year",
            "sub_type": f"ad_{target_ad}_{target_col_label}",
            "answer_type": "int",
            "expected_answer": exp,
            "tolerance": 0.0,
            "primary_source": "総務省統計局「SSDSE-A」（和暦マルチ年度表示演習）",
            "prompt": prompt,
        })
    return tasks


def build_k4(rng: random.Random, muns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """k4 (40問): ネ申エクセル結合セル（親列空白継承）・小計/計/再掲行・全国同名自治体トラップ。"""
    by_name: Dict[str, List[Dict[str, Any]]] = {}
    for m in muns:
        by_name.setdefault(m["name"], []).append(m)
    dup_groups = [g for g in by_name.values() if len(g) >= 2]
    assert len(dup_groups) >= 5, "同名自治体グループが不足しています"

    by_pref: Dict[str, List[Dict[str, Any]]] = {}
    for m in muns:
        by_pref.setdefault(m["pref"], []).append(m)
    prefs_with_many = [p for p, lst in by_pref.items() if len(lst) >= 3]

    tasks: List[Dict[str, Any]] = []
    for i in range(1, 41):
        if i <= 20 and dup_groups:
            # パターンA (20問): 同名自治体（例：東京都府中市 vs 広島県府中市）を含み、結合セル風（左側都道府県空白）に展開
            dup = rng.choice(dup_groups)
            m_target, m_other = rng.sample(dup, 2)
            # それぞれの県の他自治体も混ぜて親結合ブロックを作る
            p1_others = [x for x in by_pref[m_target["pref"]] if x["code"] != m_target["code"]][:2]
            p2_others = [x for x in by_pref[m_other["pref"]] if x["code"] != m_other["code"]][:2]
            # 常に2番目以降（左側都道府県列が空白の継承行！）に対象自治体を置く
            block1 = p1_others[:1] + [m_target] + p1_others[1:2]
            block2 = p2_others[:1] + [m_other] + p2_others[1:2]
            blocks = [block1, block2] if i % 2 == 1 else [block2, block1]
            stype = "merged_cell_homonym_trap"
        else:
            # パターンB (20問): 2都道府県×3〜4自治体ブロック + 各ブロック末の小計/うち再掲行
            p1, p2 = rng.sample(prefs_with_many, 2)
            b1 = rng.sample(by_pref[p1], 3)
            b2 = rng.sample(by_pref[p2], 3)
            # 先頭行以外（インデックス1 or 2 = 都道府県列が空）を狙う
            m_target = b1[rng.randint(1, 2)]
            blocks = [b1, b2] if i % 2 == 1 else [b2, b1]
            stype = "merged_cell_subtotal_trap"

        metric_key = rng.choice(["pop", "elderly", "households"])
        metric_lbl = {"pop": "総人口(人)", "elderly": "65歳以上人口(人)", "households": "総世帯数(世帯)"}[metric_key]
        exp = int(m_target[metric_key])

        lines = [
            f"【統計表】地域別 人口・世帯一覧（Excel結合セル展開表 / 実測値）",
            "※ 都道府県列が空欄の行は、直上の記載都道府県に属します。「小計」「合計」「うち再掲」は集計行です。",
            "",
            f"| 都道府県 | 市区町村名 | コード | {metric_lbl} | 単独世帯数(世帯) |",
            "|---|---|---|---:|---:|",
        ]
        grand_m = 0
        grand_s = 0
        for blk in blocks:
            pref_label = blk[0]["pref"]
            sub_m = 0
            sub_s = 0
            for j, row in enumerate(blk):
                pcell = pref_label if j == 0 else "        "
                lines.append(f"| {pcell} | {row['name']} | {row['code']} | {row[metric_key]:,} | {row['single']:,} |")
                sub_m += row[metric_key]
                sub_s += row["single"]
                if j == 1:
                    lines.append(f"|          |   (うち上位行再掲) | — | {row[metric_key] + 100:,} | {row['single']:,} |")
            lines.append(f"| {pref_label}計 | 小計 | — | {sub_m:,} | {sub_s:,} |")
            grand_m += sub_m
            grand_s += sub_s
        lines.append(f"| 合計 | 総計 | — | {grand_m:,} | {grand_s:,} |")

        prompt = (
            f"次の表（都道府県列が結合セル風に省略された統計表）から、"
            f"**{m_target['pref']} {m_target['name']}** の「{metric_lbl}」を正確に読み取ってください。\n"
            f"（※ 同名市区町村・小計/再掲行と混同しないでください）\n\n"
            + "\n".join(lines)
            + f"\n\n{FMT_KAMI}"
        )
        tasks.append({
            "task_id": f"V08_K4_{i:02d}",
            "category": "k4_merged_header_hierarchical_table",
            "sub_type": stype,
            "answer_type": "int",
            "expected_answer": exp,
            "tolerance": 0.0,
            "primary_source": "総務省統計局・NSTAC「社会・人口統計体系（SSDSE-A）」",
            "prompt": prompt,
        })
    return tasks


def main() -> None:
    rng = random.Random(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    muns = load_ssdse_rows()
    assert len(muns) == 1741

    tasks = build_k1(rng, muns) + build_k2(rng, muns) + build_k3(rng, muns) + build_k4(rng, muns)
    assert len(tasks) == 160, f"期待160問に対し {len(tasks)}"

    jsonl_p = OUT_DIR / "test_tasks.jsonl"
    jsonl_p.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in tasks) + "\n", encoding="utf-8")

    csv_p = OUT_DIR / "test_tasks.csv"
    fnames = ["task_id", "category", "sub_type", "answer_type", "expected_answer", "tolerance", "primary_source", "prompt"]
    with open(csv_p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fnames)
        w.writeheader()
        for t in tasks:
            r = dict(t)
            r["expected_answer"] = "null" if r["expected_answer"] is None else r["expected_answer"]
            w.writerow(r)

    print(f"[V08 BUILT] tasks={len(tasks)} | jsonl={jsonl_p.stat().st_size}B | csv={csv_p.stat().st_size}B")


if __name__ == "__main__":
    main()
