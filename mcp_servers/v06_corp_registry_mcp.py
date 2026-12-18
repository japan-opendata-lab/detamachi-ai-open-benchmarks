"""V06（法人番号13桁チェックデジット＋自治体統計マルチホップMCP）専用 公開法人MCPサーバー。

事前に公開オープンデータ（国税庁法人番号公表サイト・経産省gBizINFO・総務省地方公共団体コード）
から抽出したベンチマーク収録法人レジストリ（`public_corp_registry.json`）のみを読み込み、
stdio トランスポート経由で以下の2ツールを公開する。
  1. `verify_corporate_number`: 13桁法人番号の形式および国税庁モジュラス9チェックデジット検証
  2. `lookup_corporate_number`: チェックデジット検証＋公開法人の所在地5桁自治体コード照会
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from mcp.server.fastmcp import FastMCP
except ModuleNotFoundError:
    # mcp 2.x 系では FastMCP が MCPServer へ改名されているためフォールバックする
    from mcp.server.mcpserver import MCPServer as FastMCP

DEFAULT_REGISTRY_PATH = (
    Path(__file__).resolve().parents[1]
    / "datasets"
    / "v06_multihop_corp_mcp"
    / "public_corp_registry.json"
)
REGISTRY_PATH = Path(os.environ.get("V06_CORP_REGISTRY_PATH", str(DEFAULT_REGISTRY_PATH)))

mcp = FastMCP("v06-corp-registry-mcp")

_REGISTRY_CACHE: Optional[Dict[str, Dict[str, Any]]] = None


def compute_nta_check_digit(base12: str) -> int:
    """国税庁公式仕様に基づき12桁の基礎番号から先頭1桁の検査用数字を算出する。"""
    total = 0
    for idx, ch in enumerate(reversed(base12), start=1):
        weight = 1 if (idx % 2 == 1) else 2
        total += int(ch) * weight
    return 9 - (total % 9)


def validate_corporate_number(corporate_number: str) -> Dict[str, Any]:
    """13桁法人番号の形式・チェックデジット整合性を検証する。"""
    raw = "" if corporate_number is None else str(corporate_number).strip()
    is_ascii_13 = bool(re.fullmatch(r"[0-9]{13}", raw))
    if not is_ascii_13:
        if len(raw) != 13:
            reason = f"桁数不正（{len(raw)}文字。法人番号は半角数字13桁である必要があります）"
        else:
            reason = "文字種不正（半角アラビア数字0-9以外の文字が含まれています）"
        return {
            "corporate_number": raw,
            "valid_format": False,
            "valid_check_digit": False,
            "actual_check_digit": None,
            "expected_check_digit": None,
            "reason": reason,
        }

    actual_cd = int(raw[0])
    expected_cd = compute_nta_check_digit(raw[1:])
    valid_cd = actual_cd == expected_cd
    return {
        "corporate_number": raw,
        "valid_format": True,
        "valid_check_digit": valid_cd,
        "actual_check_digit": actual_cd,
        "expected_check_digit": expected_cd,
        "reason": (
            "OK（半角13桁・国税庁モジュラス9チェックデジット一致）"
            if valid_cd
            else f"チェックデジット不一致（先頭桁={actual_cd}, 期待検査数字={expected_cd}）"
        ),
    }


def _load_registry() -> Dict[str, Dict[str, Any]]:
    global _REGISTRY_CACHE
    if _REGISTRY_CACHE is None:
        data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        corps = data.get("corporations", data if isinstance(data, dict) else {})
        if isinstance(corps, list):
            _REGISTRY_CACHE = {str(c["corporate_number"]): c for c in corps}
        else:
            _REGISTRY_CACHE = {str(k): v for k, v in corps.items()}
    return _REGISTRY_CACHE


@mcp.tool()
def verify_corporate_number(corporate_number: str) -> str:
    """13桁法人番号の形式（半角数字13桁）と国税庁モジュラス9チェックデジットの正誤を検証します。"""
    res = validate_corporate_number(corporate_number)
    return json.dumps(res, ensure_ascii=False)


@mcp.tool()
def lookup_corporate_number(corporate_number: str) -> str:
    """13桁法人番号を検証し、公開法人マスターに登録された法人の名称・所在都道府県・市区町村・5桁JIS自治体コードを返します。"""
    v = validate_corporate_number(corporate_number)
    if not v["valid_format"] or not v["valid_check_digit"]:
        return json.dumps(
            {
                "found": False,
                "corporate_number": v["corporate_number"],
                "valid_format": v["valid_format"],
                "valid_check_digit": v["valid_check_digit"],
                "error": v["reason"],
            },
            ensure_ascii=False,
        )

    reg = _load_registry()
    rec = reg.get(v["corporate_number"])
    if not rec:
        return json.dumps(
            {
                "found": False,
                "corporate_number": v["corporate_number"],
                "valid_format": True,
                "valid_check_digit": True,
                "error": "チェックデジットは妥当ですが、公開ベンチマーク対象レジストリに未登録（実在確認不可）の法人番号です。",
            },
            ensure_ascii=False,
        )

    return json.dumps(
        {
            "found": True,
            "corporate_number": rec["corporate_number"],
            "company_name": rec["company_name"],
            "prefecture": rec["prefecture"],
            "city": rec["city"],
            "municipality_code": rec["municipality_code"],
            "source": "国税庁「法人番号公表サイト」・経済産業省「gBizINFO」（CC BY相当公表データ）",
        },
        ensure_ascii=False,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
