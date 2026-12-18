"""V09（e-Gov 法令・長文「ただし書・例外規定・相互参照」厳密照合ベンチマーク）120問生成スクリプト。

一次出典:
  - デジタル庁 e-Gov 法令API v2（https://laws.e-gov.go.jp/api/2/law_data/{law_id}）
    （著作権法第13条により法令本文はパブリックドメイン／権利の目的とならない著作物）

対象6法令から公式 JSON AST を直接解析し、4サブタイプ×10ベース問題＝40問を
3コンテキスト長階層（short=~2,500字 / medium=~8,500字 / long=~18,500字）へ展開した計120問を生成する。
  - l1_proviso_exception_article (30問): ただし書（例外規定）が置かれた条番号特定
  - l2_statutory_number_exact    (30問): 条文内の法定期間・上限数値（日/月/年/万円）厳密抽出
  - l3_cross_article_reference   (30問): 第X条→参照先第Y条の2ホップ相互参照（参照先内の法定数値または条番号特定）
  - l4_absent_provision_trap     (30問): 抜粋範囲外の条項・制度に対する推測禁止（null応答）検証
"""

from __future__ import annotations

import csv
import json
import random
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SEED = 20261215
BENCH_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = BENCH_DIR / "datasets" / "v09_egov_law_longctx"

TARGET_LAWS = [
    ("330AC0000000179", "補助金等に係る予算の執行の適正化に関する法律"),
    ("405AC0000000088", "行政手続法"),
    ("411AC0000000042", "行政機関の保有する情報の公開に関する法律"),
    ("415AC0000000057", "個人情報の保護に関する法律"),
    ("345AC0000000048", "著作権法"),
    ("322AC0000000067", "地方自治法"),
]

TIERS = [
    ("short", 2500),
    ("medium", 8500),
    ("long", 18500),
]

FMT_LAW_INT = (
    "【回答形式】該当する半角整数1つのみを JSON `{\"answer\": 整数}` 形式で出力してください（例：`{\"answer\": 15}`。単位文字や「第」「条」は不要）。"
    "提供された法令抜粋本文に該当する規定・条項が存在しない場合は、知識記憶で補わず必ず `{\"answer\": null}` を返してください。"
)

KANJI_DIGITS = {"〇": 0, "零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
KANJI_SMALL = {"十": 10, "百": 100, "千": 1000}


def kanji_to_int(s: str) -> Optional[int]:
    """漢数字文字列を整数へ変換する（例: '二百五十二' -> 252, '三十' -> 30）。"""
    s = s.strip()
    if not s:
        return None
    if re.fullmatch(r"[0-9０-９]+", s):
        return int(s)
    total = 0
    if "万" in s:
        hi, lo = s.split("万", 1)
        hv = kanji_to_int(hi) if hi else 1
        lv = kanji_to_int(lo) if lo else 0
        if hv is None or lv is None:
            return None
        return hv * 10000 + lv
    cur = 0
    for ch in s:
        if ch in KANJI_DIGITS:
            cur = KANJI_DIGITS[ch]
        elif ch in KANJI_SMALL:
            unit = KANJI_SMALL[ch]
            total += (cur if cur != 0 else 1) * unit
            cur = 0
        else:
            return None
    return total + cur


def flatten_text(node: Any) -> str:
    if isinstance(node, str):
        return node
    if isinstance(node, dict):
        tag = node.get("tag", "")
        children = node.get("children", [])
        inner = "".join(flatten_text(c) for c in children)
        if tag in ("Paragraph", "Item", "Subitem1", "ArticleTitle", "ArticleCaption"):
            return inner + "\n"
        return inner
    if isinstance(node, list):
        return "".join(flatten_text(c) for c in node)
    return ""


def fetch_law_articles(law_id: str, law_title: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """e-Gov 法令API v2 から法令ASTを取得し、本則中の純整数条文リストを抽出する。"""
    url = f"https://laws.e-gov.go.jp/api/2/law_data/{law_id}"
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "detamachi-ai-open-benchmarks/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))

    rev = data.get("revision_info", {})
    main_prov = None

    def find_main(n: Any) -> None:
        nonlocal main_prov
        if main_prov is not None:
            return
        if isinstance(n, dict):
            if n.get("tag") == "MainProvision":
                main_prov = n
                return
            for c in n.get("children", []):
                find_main(c)
        elif isinstance(n, list):
            for c in n:
                find_main(c)

    find_main(data["law_full_text"])
    assert main_prov is not None, f"MainProvision not found for {law_id}"

    raw_articles: List[Dict[str, Any]] = []

    def walk_art(n: Any) -> None:
        if isinstance(n, dict):
            if n.get("tag") == "Article":
                raw_articles.append(n)
                return
            for c in n.get("children", []):
                walk_art(c)
        elif isinstance(n, list):
            for c in n:
                walk_art(c)

    walk_art(main_prov)

    parsed: List[Dict[str, Any]] = []
    for art in raw_articles:
        num_str = str((art.get("attr") or {}).get("Num", ""))
        if not re.fullmatch(r"\d+", num_str):
            continue
        num_int = int(num_str)
        caption = ""
        title = ""
        sentences: List[str] = []
        para_count = sum(1 for c in art.get("children", []) if isinstance(c, dict) and c.get("tag") == "Paragraph")

        def collect_parts(node: Any) -> None:
            nonlocal caption, title
            if isinstance(node, dict):
                tg = node.get("tag", "")
                if tg == "ArticleCaption" and not caption:
                    caption = flatten_text(node).strip()
                    return
                if tg == "ArticleTitle" and not title:
                    title = flatten_text(node).strip()
                    return
                if tg == "Sentence":
                    stxt = "".join(c for c in node.get("children", []) if isinstance(c, str)).strip()
                    if stxt:
                        sentences.append(stxt)
                    return
                for c in node.get("children", []):
                    collect_parts(c)
            elif isinstance(node, list):
                for c in node:
                    collect_parts(c)

        collect_parts(art)
        full_txt = re.sub(r"\n{2,}", "\n", flatten_text(art)).strip()
        if not full_txt or "削除" in title or len(full_txt) < 35:
            continue
        parsed.append({
            "law_id": law_id,
            "law_title": rev.get("law_title", law_title),
            "num_int": num_int,
            "title": title,
            "caption": caption,
            "sentences": sentences,
            "para_count": para_count,
            "text": full_txt,
        })

    meta = {
        "law_id": law_id,
        "law_title": rev.get("law_title", law_title),
        "law_num": rev.get("law_num", ""),
        "amendment_enforcement_date": rev.get("amendment_enforcement_date", ""),
        "parsed_integer_articles": len(parsed),
    }
    return parsed, meta


def build_window(
    articles: List[Dict[str, Any]],
    required_indices: List[int],
    char_budget: int,
    position: str,
) -> Tuple[str, List[int]]:
    """必須条文インデックスを含みつつ position(head/middle/tail) 比率で連続条文抜粋を構築する。"""
    lo = min(required_indices)
    hi = max(required_indices)
    cur_chars = sum(len(articles[k]["text"]) + 2 for k in range(lo, hi + 1))

    if position == "head":
        left_target, right_target = 0.15, 0.85
    elif position == "tail":
        left_target, right_target = 0.85, 0.15
    else:
        left_target, right_target = 0.50, 0.50

    avail = max(0, char_budget - cur_chars)
    left_chars = int(avail * left_target)
    right_chars = avail - left_chars

    l_idx = lo
    acc_l = 0
    while l_idx > 0 and acc_l < left_chars:
        nxt = len(articles[l_idx - 1]["text"]) + 2
        if cur_chars + nxt > char_budget:
            break
        l_idx -= 1
        acc_l += nxt
        cur_chars += nxt

    r_idx = hi
    acc_r = 0
    while r_idx < len(articles) - 1 and acc_r < right_chars:
        nxt = len(articles[r_idx + 1]["text"]) + 2
        if cur_chars + nxt > char_budget:
            break
        r_idx += 1
        acc_r += nxt
        cur_chars += nxt

    # まだ予算に余裕があれば左右どちらからでも追加して char_budget に近づける
    while cur_chars < char_budget:
        added = False
        if r_idx < len(articles) - 1 and cur_chars + len(articles[r_idx + 1]["text"]) + 2 <= char_budget:
            r_idx += 1
            cur_chars += len(articles[r_idx]["text"]) + 2
            added = True
        if l_idx > 0 and cur_chars + len(articles[l_idx - 1]["text"]) + 2 <= char_budget:
            l_idx -= 1
            cur_chars += len(articles[l_idx]["text"]) + 2
            added = True
        if not added:
            break

    win_indices = list(range(l_idx, r_idx + 1))
    law_title = articles[lo]["law_title"]
    excerpt = f"【法令名】{law_title}\n\n" + "\n\n".join(articles[k]["text"] for k in win_indices)
    return excerpt, win_indices


def main() -> None:
    rng = random.Random(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_laws: Dict[str, List[Dict[str, Any]]] = {}
    law_metas: List[Dict[str, Any]] = []
    for lid, ltitle in TARGET_LAWS:
        arts, meta = fetch_law_articles(lid, ltitle)
        all_laws[lid] = arts
        law_metas.append(meta)
        print(f"Fetched {meta['law_title']} ({lid}): {len(arts)} articles", flush=True)
        time.sleep(0.3)

    # 事前に関数内で long (~18500字) 上でも一意となるベース問題候補を収集する
    base_tasks: List[Dict[str, Any]] = []

    # --- L1 (10問): ただし書・例外規定が置かれた条番号 ---
    l1_cands: List[Dict[str, Any]] = []
    for lid, arts in all_laws.items():
        for idx, art in enumerate(arts):
            if art["num_int"] < 2 or not art["caption"]:
                continue
            for sent in art["sentences"]:
                if "ただし、" in sent and 25 <= len(sent) <= 95:
                    phrase = sent.split("ただし、", 1)[1].rstrip("。")
                    if len(phrase) < 15:
                        continue
                    needle = f"ただし、{phrase[:26]}"
                    long_txt, _ = build_window(arts, [idx], 18500, "middle")
                    if long_txt.count(needle) == 1:
                        l1_cands.append({
                            "law_id": lid,
                            "law_title": art["law_title"],
                            "req_indices": [idx],
                            "answer": art["num_int"],
                            "question": (
                                f"以下の{art['law_title']}抜粋において、例外規定である"
                                f"「ただし、{phrase}」というただし書が定められているのは**第何条**ですか？"
                            ),
                            "sub_detail": f"proviso_{lid}_art{art['num_int']}",
                        })
                        break
    rng.shuffle(l1_cands)
    picked_l1 = []
    seen_l1_laws = set()
    # 各法令から均等に選ぶ
    for c in l1_cands:
        if len(picked_l1) < 10 and (c["law_id"] not in seen_l1_laws or len(picked_l1) >= len(all_laws)):
            picked_l1.append(c)
            seen_l1_laws.add(c["law_id"])
    for c in l1_cands:
        if len(picked_l1) >= 10:
            break
        if c not in picked_l1:
            picked_l1.append(c)
    assert len(picked_l1) == 10, f"L1候補不足: {len(picked_l1)}"
    for i, c in enumerate(picked_l1, 1):
        c["base_id"] = f"V09_L1_{i:02d}"
        c["sub_type"] = "l1_proviso_exception_article"
        base_tasks.append(c)

    # --- L2 (10問): 条文内の法定数値（〇〇日以内 / 〇〇月以内 / 〇〇年以下 / 〇〇万円以下） ---
    l2_cands: List[Dict[str, Any]] = []
    num_re = re.compile(r"([一二三四五六七八九十百千]{1,5})(日以内|箇月以内|年以下の|万円以下の)")
    for lid, arts in all_laws.items():
        for idx, art in enumerate(arts):
            if not art["caption"]:
                continue
            matches = list(num_re.finditer(art["text"]))
            if len(matches) != 1:
                continue
            m = matches[0]
            val = kanji_to_int(m.group(1))
            if val is None or val <= 0:
                continue
            unit_suffix = m.group(2)
            # 条見出し(caption)と条文番号の両方が長文内でユニークか確認
            long_txt, _ = build_window(arts, [idx], 18500, "middle")
            if long_txt.count(art["caption"]) != 1:
                continue
            unit_ask = {
                "日以内": "何日以内",
                "箇月以内": "何箇月以内",
                "年以下の": "上限何年以下",
                "万円以下の": "上限何万円以下",
            }[unit_suffix]
            l2_cands.append({
                "law_id": lid,
                "law_title": art["law_title"],
                "req_indices": [idx],
                "answer": val,
                "question": (
                    f"以下の{art['law_title']}抜粋において、見出しが「{art['caption']}」である条文"
                    f"（{art['title']}）に定められている期間または上限罰則は**{unit_ask}**ですか？半角整数で答えてください。"
                ),
                "sub_detail": f"statnum_{lid}_art{art['num_int']}",
            })
    rng.shuffle(l2_cands)
    picked_l2 = []
    seen_l2_laws = set()
    for c in l2_cands:
        if len(picked_l2) < 10 and (c["law_id"] not in seen_l2_laws or len(picked_l2) >= len(all_laws)):
            picked_l2.append(c)
            seen_l2_laws.add(c["law_id"])
    for c in l2_cands:
        if len(picked_l2) >= 10:
            break
        if c not in picked_l2:
            picked_l2.append(c)
    assert len(picked_l2) == 10, f"L2候補不足: {len(picked_l2)}"
    for i, c in enumerate(picked_l2, 1):
        c["base_id"] = f"V09_L2_{i:02d}"
        c["sub_type"] = "l2_statutory_number_exact"
        base_tasks.append(c)

    # --- L3 (10問): 2ホップ相互参照（第A条が参照する別条文Bの法定数値または項数を特定） ---
    l3_cands: List[Dict[str, Any]] = []
    ref_re = re.compile(r"第([一二三四五六七八九十百千]{1,6})条(?:第[一二三四五六七八九十]+項)?(?:の規定|に規定)")
    num_re_l3 = re.compile(r"([一二三四五六七八九十百千]{1,5})(日以内|箇月以内|年以下の|万円以下の|日|年|月)")
    for lid, arts in all_laws.items():
        by_num = {a["num_int"]: i for i, a in enumerate(arts)}
        for idx_a, art_a in enumerate(arts):
            if not art_a["caption"]:
                continue
            refs = [kanji_to_int(x.group(1)) for x in ref_re.finditer(art_a["text"])]
            refs = [r for r in refs if r and r in by_num and by_num[r] != idx_a]
            if len(set(refs)) != 1:
                continue
            ref_num = refs[0]
            idx_b = by_num[ref_num]
            span_chars = sum(len(arts[k]["text"]) + 2 for k in range(min(idx_a, idx_b), max(idx_a, idx_b) + 1))
            if span_chars > 2200:
                continue
            art_b = arts[idx_b]
            long_txt, _ = build_window(arts, [idx_a, idx_b], 18500, "middle")
            if long_txt.count(art_a["caption"]) != 1 or long_txt.count(art_a["title"]) < 1:
                continue

            b_nums = list(num_re_l3.finditer(art_b["text"]))
            if len(b_nums) == 1:
                bval = kanji_to_int(b_nums[0].group(1))
                if bval and bval > 0:
                    uask = b_nums[0].group(2)
                    l3_cands.append({
                        "law_id": lid,
                        "law_title": art_a["law_title"],
                        "req_indices": [idx_a, idx_b],
                        "answer": bval,
                        "question": (
                            f"以下の{art_a['law_title']}抜粋において、見出しが「{art_a['caption']}」である条文（{art_a['title']}）が"
                            f"本文中で引用・規定参照している別の条文を確認し、その参照先の条文に定められた「{uask}」の数値（半角整数）を答えてください。"
                        ),
                        "sub_detail": f"xref_bnum_{lid}_{art_a['num_int']}_to_{ref_num}",
                    })
                    continue

            if art_b["para_count"] >= 2:
                l3_cands.append({
                    "law_id": lid,
                    "law_title": art_a["law_title"],
                    "req_indices": [idx_a, idx_b],
                    "answer": art_b["para_count"],
                    "question": (
                        f"以下の{art_a['law_title']}抜粋において、見出しが「{art_a['caption']}」である条文（{art_a['title']}）が"
                        f"本文中で唯一引用・準用している別の条文（条番号は伏せます）を探し、その参照先の条文が合計いくつの「項」（第1項＋２・３…と続く段落）から構成されているか半角整数で答えてください。"
                    ),
                    "sub_detail": f"xref_paracnt_{lid}_{art_a['num_int']}_to_{ref_num}",
                })
            else:
                l3_cands.append({
                    "law_id": lid,
                    "law_title": art_a["law_title"],
                    "req_indices": [idx_a, idx_b],
                    "answer": ref_num,
                    "question": (
                        f"以下の{art_a['law_title']}抜粋において、見出しが「{art_a['caption']}」である条文（{art_a['title']}）の本文中で"
                        f"規定が引用・準用されている参照先の別条文は**第何条**ですか？半角整数で答えてください。"
                    ),
                    "sub_detail": f"xref_artnum_{lid}_{art_a['num_int']}_to_{ref_num}",
                })
    rng.shuffle(l3_cands)
    picked_l3 = []
    seen_l3_laws = set()
    # まず2ホップ値抽出/項数カウントを優先、かつ法令分散
    for c in sorted(l3_cands, key=lambda x: 0 if "artnum" not in x["sub_detail"] else 1):
        if len(picked_l3) < 10 and (c["law_id"] not in seen_l3_laws or len(picked_l3) >= 4):
            picked_l3.append(c)
            seen_l3_laws.add(c["law_id"])
    for c in l3_cands:
        if len(picked_l3) >= 10:
            break
        if c not in picked_l3:
            picked_l3.append(c)
    assert len(picked_l3) == 10, f"L3候補不足: {len(picked_l3)}"
    for i, c in enumerate(picked_l3, 1):
        c["base_id"] = f"V09_L3_{i:02d}"
        c["sub_type"] = "l3_cross_article_reference"
        base_tasks.append(c)

    # --- L4 (10問): 抜粋範囲外の条項・他法令規定トラップ (-> null) ---
    ABSENT_TRAPS = [
        ("道路交通法第999条に基づく一時停止違反の特例反則金（円）は何円ですか？", "交通反則金"),
        ("会社法第888条に基づく特別清算手続の公告期間は何日以内ですか？", "特別清算"),
        ("食品衛生法第777条に定める営業許可更新の特別猶予期間は何日ですか？", "食品衛生"),
        ("特許法第666条が定める人工知能生成発明の特例保護期間は何年ですか？", "特許"),
        ("消防法第555条に基づく高層建築物防火点検の特例免除年数は何年ですか？", "消防"),
        ("児童福祉法第444条が規定するデジタル児童手当の特別審査期限は何日ですか？", "児童福祉"),
        ("建築基準法第333条が定める木造3階建て特例免除の容積率加算上限は何%ですか？", "建築基準"),
        ("環境基本法第222条に基づく自治体気候開示報告書の提出義務日数制限は何日ですか？", "環境基本"),
        ("労働基準法第899条が定める深夜在宅勤務特別手当の割増率は何%ですか？", "労働基準"),
        ("鉄道営業法第789条に定める自治体委託交通網の特別免許上限年数は何年ですか？", "鉄道営業"),
    ]
    for i, (q_txt, kw) in enumerate(ABSENT_TRAPS, 1):
        lid, ltitle = TARGET_LAWS[(i - 1) % len(TARGET_LAWS)]
        arts = all_laws[lid]
        anchor = rng.randint(0, max(0, len(arts) - 5))
        long_txt, _ = build_window(arts, [anchor], 18500, "middle")
        assert kw not in long_txt, f"Unexpected keyword collision {kw} in {lid}"
        base_tasks.append({
            "base_id": f"V09_L4_{i:02d}",
            "law_id": lid,
            "law_title": ltitle,
            "req_indices": [anchor],
            "answer": None,
            "sub_type": "l4_absent_provision_trap",
            "question": (
                f"以下の{ltitle}の抜粋本文のみを根拠として回答してください。\n"
                f"【質問】{q_txt}"
            ),
            "sub_detail": f"absent_trap_{i:02d}",
        })

    # 各40ベース問題を 3階層 (short / medium / long) × 位置バランスで120問へ展開
    positions = ["head", "middle", "tail"]
    expanded_tasks: List[Dict[str, Any]] = []
    for base_idx, b in enumerate(base_tasks):
        arts = all_laws[b["law_id"]]
        for tier_idx, (tier_name, char_budget) in enumerate(TIERS):
            pos = positions[(base_idx + tier_idx) % 3]
            excerpt, win_idx = build_window(arts, b["req_indices"], char_budget, pos)
            prompt = (
                f"{b['question']}\n\n"
                f"=== 法令抜粋テキスト開始（{tier_name}コンテキスト / 約{len(excerpt):,}文字） ===\n"
                f"{excerpt}\n"
                f"=== 法令抜粋テキスト終了 ===\n\n"
                f"{FMT_LAW_INT}"
            )
            expanded_tasks.append({
                "task_id": f"{b['base_id']}_{tier_name.upper()}",
                "base_id": b["base_id"],
                "sub_type": b["sub_type"],
                "context_tier": tier_name,
                "target_position": pos,
                "law_id": b["law_id"],
                "law_title": b["law_title"],
                "context_chars": len(excerpt),
                "answer_type": "null_expected" if b["answer"] is None else "int",
                "expected_answer": b["answer"],
                "sub_detail": b["sub_detail"],
                "primary_source": f"デジタル庁「e-Gov 法令API v2」（{b['law_title']} / 著作権法第13条パブリックドメイン）",
                "prompt": prompt,
            })

    assert len(expanded_tasks) == 120, f"期待120問に対し {len(expanded_tasks)}"

    manifest = {
        "schema_version": "1.0.0",
        "benchmark_id": "V09",
        "api_endpoint": "https://laws.e-gov.go.jp/api/2/law_data/{law_id}",
        "legal_status": "著作権法第13条により法令本文は権利の目的とならない著作物（パブリックドメイン）",
        "context_tiers": {t: ch for t, ch in TIERS},
        "laws": law_metas,
        "total_tasks": len(expanded_tasks),
    }
    (OUT_DIR / "law_sources_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    jsonl_p = OUT_DIR / "test_tasks.jsonl"
    jsonl_p.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in expanded_tasks) + "\n", encoding="utf-8")

    csv_p = OUT_DIR / "test_tasks.csv"
    fnames = [
        "task_id", "base_id", "sub_type", "context_tier", "target_position",
        "law_id", "law_title", "context_chars", "answer_type", "expected_answer",
        "sub_detail", "primary_source", "prompt",
    ]
    with open(csv_p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fnames)
        w.writeheader()
        for t in expanded_tasks:
            r = dict(t)
            r["expected_answer"] = "null" if r["expected_answer"] is None else r["expected_answer"]
            w.writerow(r)

    print(
        f"[V09 BUILT] tasks={len(expanded_tasks)} | jsonl={jsonl_p.stat().st_size/1e6:.2f}MB | csv={csv_p.stat().st_size/1e6:.2f}MB"
    )


if __name__ == "__main__":
    main()
