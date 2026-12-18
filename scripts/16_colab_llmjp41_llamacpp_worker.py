"""LLM-jp-4.1（8B / 32B-A3B / 33B Thinking）専用 llama.cpp 統合検証ワーカー (v4.0)。

標準 Ollama は llm-jp-harmony パーサ未対応（ollama/ollama#18728, #19440 OPEN）のため、
公式 ggml-org/llama.cpp (`llama-server --jinja`, OpenAI互換 `/v1/chat/completions`) を用いて
公式 Apache-2.0 Q4_K_M GGUF 3モデルを既存スイートと100%同一のプロンプト・MCPサーバー・採点ロジックで計測する。

対象スイート（既定 1,480 固有推論/モデル）:
  - v05_ba   : V05 自治体スクリーナー MCP Before + After (400 推論, run_id=1)
  - v05_rep2 : V05 After Run 2 (200 推論, 開始前に llama-server 再起動でKV/VRAM完全フラッシュ)
  - v05_rep3 : V05 After Run 3 (200 推論, 開始前に llama-server 再起動でKV/VRAM完全フラッシュ)
  - v06      : V06 法人番号×自治体 Dual-MCP Before + After (400 推論)
  - v08      : V08 神Excel構造化 (160 推論)
  - v09      : V09 e-Gov法令長文読解 (120 推論)
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BENCH_ROOT = Path("/content/llmjp41_bench")
APPROVED_SPDX = {"Apache-2.0", "MIT"}

# 既知の公式 LLM-jp-4.1 Q4_K_M スペック（HF API / GGUFヘッダ照合で裏取り）
KNOWN_MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "hf.co/llm-jp/llm-jp-4.1-8b-thinking-gguf:Q4_K_M": {
        "parameter_size": "8.6B",
        "family": "llama",
        "native_context_length": 65536,
    },
    "hf.co/llm-jp/llm-jp-4.1-32b-a3b-thinking-gguf:Q4_K_M": {
        "parameter_size": "32.1B",
        "family": "qwen3moe",
        "native_context_length": 65536,
    },
    "hf.co/llm-jp/llm-jp-4.1-33b-thinking-gguf:Q4_K_M": {
        "parameter_size": "33.2B",
        "family": "llama",
        "native_context_length": 65536,
    },
}

# 8推論スモーク用タスクID（ツール検索＋trap＋V08＋V09 short/longを網羅）
SMOKE_V05_IDS = ("V05_T1_01", "V05_T4_01")
SMOKE_V06_IDS = ("V06_C1_01", "V06_C3_01")
SMOKE_V08_IDS = ("V08_K1_01", "V08_K2_01")
SMOKE_V09_IDS = ("V09_L1_01_SHORT", "V09_L3_01_LONG")


def _load_sibling_module(mod_name: str, filename: str) -> Any:
    """同一ディレクトリ配下の既存ワーカーを副作用なしで動的インポートする。"""
    target = SCRIPT_DIR / filename
    if not target.exists():
        raise FileNotFoundError(f"依存ワーカースクリプトが見つかりません: {target}")
    spec = importlib.util.spec_from_file_location(mod_name, str(target))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"モジュールロード失敗: {target}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


w07 = _load_sibling_module("w07_mcp", "07_colab_v05_mcp_worker.py")
w13 = _load_sibling_module("w13_v06", "13_colab_v06_multihop_worker.py")
w14 = _load_sibling_module("w14_v08_v09", "14_colab_v08_v09_worker.py")


def sha256_file(path: Path) -> str:
    """GGUFバイナリのSHA-256ダイジェストを算出する。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_and_verify_gguf_model(
    model_name: str,
    hf_repo: str,
    gguf_path: Path,
    llama_version: str,
) -> Dict[str, Any]:
    """HF APIライセンス確認（Apache-2.0/MIT必須）と実GGUFファイルメタを生成する。"""
    if not gguf_path.exists():
        raise FileNotFoundError(f"GGUFファイルが存在しません: {gguf_path}")

    canonical_hf = f"hf.co/{hf_repo}:Q4_K_M"
    spdx, lic_excerpt = w07.verify_hf_api_license(canonical_hf)
    if spdx not in APPROVED_SPDX:
        raise RuntimeError(f"非OSIライセンス検出 ({model_name}): {spdx} | {lic_excerpt}")

    size_bytes = gguf_path.stat().st_size
    digest_hex = sha256_file(gguf_path)
    known = KNOWN_MODEL_SPECS.get(model_name, {})
    gpu_snap = w07.query_gpu_telemetry()

    return {
        "ollama_name": model_name,
        "hf_repo": hf_repo,
        "gguf_filename": gguf_path.name,
        "inference_runtime": llama_version,
        "license_spdx": spdx,
        "model_size_bytes": size_bytes,
        "model_size_gb": round(size_bytes / 1e9, 2),
        "model_digest_sha256": f"sha256:{digest_hex}",
        "parameter_size": known.get("parameter_size", ""),
        "quantization_level": "Q4_K_M",
        "family": known.get("family", ""),
        "declared_capabilities": ["completion", "tools", "thinking"],
        "native_context_length": known.get("native_context_length", 65536),
        "license_excerpt": lic_excerpt,
        "is_self_quantized": False,
        "base_model": "",
        "conflict_of_interest_disclosure": "",
        "hardware_gpu_name": gpu_snap.get("gpu_name") or "",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def detect_llama_version(llama_bin: str) -> str:
    """llama-server --version の出力からバージョン文字列を取得する。"""
    bin_dir = str(Path(llama_bin).resolve().parent)
    env = {**os.environ, "LD_LIBRARY_PATH": f"{bin_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}".rstrip(":")}
    try:
        out = subprocess.check_output(
            [llama_bin, "--version"], stderr=subprocess.STDOUT, text=True, env=env, timeout=15
        )
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        ver_line = next((ln for ln in lines if "version:" in ln.lower()), lines[0] if lines else "llama.cpp")
        return ver_line[:120]
    except Exception as exc:
        return f"llama.cpp (version check note: {exc})"


class LlamaServerManager:
    """llama-server サブプロセスの起動・100% GPUオフロード検証・ウォームアップ・停止を管理する。"""

    def __init__(
        self,
        llama_bin: str,
        gguf_path: Path,
        model_alias: str,
        port: int,
        ctx_size: int,
        log_path: Path,
        min_gpu_offload_pct: float = 100.0,
    ) -> None:
        self.llama_bin = llama_bin
        self.gguf_path = gguf_path
        self.model_alias = model_alias
        self.port = port
        self.ctx_size = ctx_size
        self.log_path = log_path
        self.min_gpu_offload_pct = min_gpu_offload_pct
        self.proc: Optional[subprocess.Popen[str]] = None
        self.log_fp: Optional[Any] = None
        self.gpu_offload_pct: Optional[float] = None
        self.native_ctx_detected: Optional[int] = None
        self.base_url = f"http://127.0.0.1:{port}"

    def start(self) -> None:
        """サーバーを起動し、/health 待機・全層GPUオフロード確認・ウォームアップを行う。"""
        self.stop()
        bin_dir = str(Path(self.llama_bin).resolve().parent)
        env = {**os.environ, "LD_LIBRARY_PATH": f"{bin_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}".rstrip(":")}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_fp = open(self.log_path, "w", encoding="utf-8", errors="replace")

        cmd = [
            self.llama_bin,
            "-m", str(self.gguf_path),
            "--alias", self.model_alias,
            "--jinja",
            "-ngl", "99",
            "-c", str(self.ctx_size),
            "--parallel", "1",
            "-lv", "4",
            "--host", "127.0.0.1",
            "--port", str(self.port),
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=self.log_fp,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )

        # /health が 200 OK になるまで最大 240 秒待機
        deadline = time.monotonic() + 240.0
        ready = False
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                log_tail = self._read_log_tail(2000)
                raise RuntimeError(f"llama-server が起動直後に終了 (rc={self.proc.returncode}):\n{log_tail}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=3) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(1.5)

        if not ready:
            log_tail = self._read_log_tail(2000)
            self.stop()
            raise RuntimeError(f"llama-server /health タイムアウト (240s):\n{log_tail}")

        self._verify_gpu_offload()
        self._warmup()

    def _read_log_tail(self, max_chars: int = 3000) -> str:
        try:
            txt = self.log_path.read_text(encoding="utf-8", errors="replace")
            return txt[-max_chars:]
        except Exception:
            return ""

    def _verify_gpu_offload(self) -> None:
        """サーバー起動ログから全レイヤーGPUオフロードおよびn_ctx_trainを検証する。"""
        txt = self.log_path.read_text(encoding="utf-8", errors="replace")
        m_ctx = re.search(r"n_ctx_train\s*=\s*(\d+)", txt)
        if m_ctx:
            self.native_ctx_detected = int(m_ctx.group(1))

        matches = re.findall(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU", txt, flags=re.IGNORECASE)
        if matches:
            off_n, tot_n = int(matches[-1][0]), int(matches[-1][1])
            pct = round(off_n / tot_n * 100.0, 2) if tot_n > 0 else 0.0
        else:
            # 一部ビルドでの表記違い対策: CUDA0 バッファ割り当てと CPU_Mapped のみかをチェック
            gpu_snap = w07.query_gpu_telemetry()
            vram_used = float(gpu_snap.get("vram_used_mib") or 0.0)
            gguf_mib = self.gguf_path.stat().st_size / (1024 * 1024)
            if vram_used >= gguf_mib * 0.85 and "CUDA0 model buffer size" in txt:
                pct = 100.0
            else:
                pct = 0.0
        self.gpu_offload_pct = pct
        if self.min_gpu_offload_pct > 0 and pct < self.min_gpu_offload_pct:
            log_tail = self._read_log_tail(2000)
            self.stop()
            raise RuntimeError(f"GPUオフロード率不足: {pct}% < {self.min_gpu_offload_pct}%\n{log_tail}")

    def _warmup(self) -> None:
        """計測開始前に1トークン相当のウォームアップを行い初回遅延タイムアウトを防ぐ。"""
        body = {
            "model": self.model_alias,
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": False,
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            if resp.status != 200:
                raise RuntimeError(f"ウォームアップ失敗 HTTP {resp.status}")

    def restart(self) -> None:
        """反復実験間でllama-serverを完全再起動しVRAMとKVキャッシュを消去する。"""
        print(f"  [LLAMA-SERVER] Restarting for cache/VRAM flush (port={self.port})...", flush=True)
        self.stop()
        time.sleep(2.0)
        self.start()

    def stop(self) -> None:
        """llama-server プロセスとログハンドルを確実に解放する。"""
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
            self.proc = None
        if self.log_fp is not None:
            try:
                self.log_fp.close()
            except Exception:
                pass
            self.log_fp = None


def post_openai_chat(
    base_url: str,
    model_name: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    max_tokens: int = 2048,
    reasoning_effort: str = "",
    timeout_sec: int = 180,
) -> Dict[str, Any]:
    """OpenAI互換 /v1/chat/completions エンドポイントを呼び出す。"""
    body: Dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort

    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
        return {
            "ok": True,
            "wall_sec": time.perf_counter() - t0,
            "resp": parsed,
            "error": "",
            "tools_unsupported": False,
        }
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        return {
            "ok": False,
            "wall_sec": time.perf_counter() - t0,
            "resp": {},
            "error": f"HTTP {e.code}: {err_body[:250]}",
            "tools_unsupported": (e.code == 400 and "does not support tools" in err_body.lower()),
        }
    except Exception as exc:
        return {
            "ok": False,
            "wall_sec": time.perf_counter() - t0,
            "resp": {},
            "error": str(exc),
            "tools_unsupported": False,
        }


def _extract_choice_fields(resp_body: Dict[str, Any]) -> Tuple[str, str, List[Dict[str, Any]], str, int, int]:
    """OpenAI互換レスポンスから content / reasoning / tool_calls / finish_reason / token数を抽出する。"""
    choices = resp_body.get("choices") or [{}]
    c0 = choices[0] if choices else {}
    msg = c0.get("message") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    tcalls = list(msg.get("tool_calls") or [])
    finish_reason = str(c0.get("finish_reason") or "")
    usage = resp_body.get("usage") or {}
    eval_tok = int(usage.get("completion_tokens") or 0)
    prompt_tok = int(usage.get("prompt_tokens") or 0)
    return content, reasoning, tcalls, finish_reason, eval_tok, prompt_tok


def _sanitize_tool_calls_for_history(tcalls: List[Dict[str, Any]], turn: int) -> Tuple[List[Dict[str, Any]], List[str]]:
    """次ターン履歴向けに tool_calls を正規化し、一意の tool_call_id 列を返す。"""
    normalized: List[Dict[str, Any]] = []
    call_ids: List[str] = []
    for idx, tc in enumerate(tcalls, 1):
        tc_id = str(tc.get("id") or f"call_t{turn}_{idx}")
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments")
        if isinstance(raw_args, dict):
            arg_str = json.dumps(raw_args, ensure_ascii=False)
        elif raw_args is None:
            arg_str = "{}"
        else:
            arg_str = str(raw_args)
        normalized.append({
            "id": tc_id,
            "type": "function",
            "function": {"name": str(fn.get("name") or ""), "arguments": arg_str},
        })
        call_ids.append(tc_id)
    return normalized, call_ids


def _parse_tool_args(raw_args: Any) -> Optional[Dict[str, Any]]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            tmp = json.loads(raw_args)
            if isinstance(tmp, dict):
                return tmp
        except Exception:
            return None
    return None


def eval_single_turn_v05_before(
    base_url: str,
    model_name: str,
    task: Dict[str, Any],
    max_tokens: int,
    reasoning_effort: str,
) -> Dict[str, Any]:
    """V05 Before（ツール未接続・単一ターン）を実行する。"""
    msgs = [
        {"role": "system", "content": w07.SYSTEM_PROMPT_BEFORE},
        {"role": "user", "content": task["prompt"]},
    ]
    res = post_openai_chat(base_url, model_name, msgs, tools=None, max_tokens=max_tokens, reasoning_effort=reasoning_effort, timeout_sec=240)
    wall_sec = round(float(res["wall_sec"] or 0.0), 3)
    if not res["ok"]:
        scored = w07.score_v05(task, None, False, res["error"], tools_unsupported=False)
        return {
            "call_ok": False, "supports_tools": None, "strict_raw_json": False, "json_valid": False,
            "wall_sec": wall_sec, "eval_tokens": 0, "prompt_tokens": 0, "turns_used": 1,
            "tool_calls_count": 0, "tool_calls_ok": 0, "tool_schema_errors": 0, "tools_used": "",
            "thinking_chars": 0, "raw_response_snippet": "", "api_error": res["error"][:200],
            **scored,
        }
    content, reasoning, _, finish_reason, eval_tok, prompt_tok = _extract_choice_fields(res["resp"])
    strict_raw, json_valid, parsed = w07.parse_json_response(content)
    scored = w07.score_v05(task, parsed, True, "", tools_unsupported=False)
    err_note = f"finish_reason=length" if (finish_reason == "length" and not json_valid) else ""
    return {
        "call_ok": True, "supports_tools": None, "strict_raw_json": strict_raw, "json_valid": json_valid,
        "wall_sec": wall_sec, "eval_tokens": eval_tok, "prompt_tokens": prompt_tok, "turns_used": 1,
        "tool_calls_count": 0, "tool_calls_ok": 0, "tool_schema_errors": 0, "tools_used": "",
        "thinking_chars": len(reasoning), "raw_response_snippet": content[:280].replace("\n", "\\n"),
        "api_error": err_note, **scored,
    }


async def eval_mcp_after(
    suite: str,
    tool_router: Dict[str, ClientSession],
    openai_tools: List[Dict[str, Any]],
    base_url: str,
    model_name: str,
    task: Dict[str, Any],
    max_tokens: int,
    reasoning_effort: str,
    smoke_debug: bool = False,
) -> Dict[str, Any]:
    """V05 After または V06 After のマルチターン MCP 推論を実行する。"""
    sys_prompt = w07.SYSTEM_PROMPT_AFTER if suite == "v05" else w13.SYSTEM_PROMPT_AFTER
    max_turns = w07.MAX_TOOL_TURNS if suite == "v05" else w13.MAX_TOOL_TURNS
    fmt_fn = w07.format_mcp_tool_result if suite == "v05" else w13.format_mcp_tool_result

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": task["prompt"]},
    ]
    total_wall = 0.0
    total_eval_tok = 0
    total_prompt_tok = 0
    thinking_chars = 0
    tools_used: List[str] = []
    tool_calls_count = 0
    tool_calls_ok = 0
    tool_schema_errors = 0
    corp_tools_count = 0
    mun_tools_count = 0
    last_raw_text = ""
    last_err = ""
    call_ok = False
    tools_unsupported = False
    turns_used = 0
    last_finish_reason = ""

    for turn in range(1, max_turns + 1):
        turns_used = turn
        allow_tools = turn < max_turns
        if not allow_tools:
            messages.append({
                "role": "user",
                "content": "ツール呼び出し上限に達しました。これまでに確認した事実のみに基づき、最終JSON回答 `{\"answer\": ...}` のみを今すぐ出力してください。",
            })

        res = post_openai_chat(
            base_url=base_url,
            model_name=model_name,
            messages=messages,
            tools=(openai_tools if allow_tools else None),
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            timeout_sec=240,
        )
        total_wall += float(res["wall_sec"] or 0.0)
        if not res["ok"]:
            call_ok = False
            last_err = res["error"]
            tools_unsupported = bool(res["tools_unsupported"])
            break

        call_ok = True
        content, reasoning, tcalls, finish_reason, eval_tok, prompt_tok = _extract_choice_fields(res["resp"])
        last_finish_reason = finish_reason
        total_eval_tok += eval_tok
        total_prompt_tok += prompt_tok
        thinking_chars += len(reasoning)
        last_raw_text = content

        if tcalls and allow_tools:
            norm_calls, call_ids = _sanitize_tool_calls_for_history(tcalls, turn)
            # llm-jp-harmony-v1 は tool_calls と content+thinking の同時入力で例外を出すため content="" のみ渡す
            messages.append({"role": "assistant", "content": "", "tool_calls": norm_calls})
        else:
            messages.append({"role": "assistant", "content": content})
            break

        for tc, tc_id in zip(norm_calls, call_ids):
            tool_calls_count += 1
            fn = tc["function"]
            fn_name = fn["name"]
            tools_used.append(fn_name)
            if suite == "v06":
                if fn_name in ("verify_corporate_number", "lookup_corporate_number"):
                    corp_tools_count += 1
                elif fn_name in ("get_municipality", "compare_municipalities", "search_municipalities", "list_indicators"):
                    mun_tools_count += 1

            parsed_args = _parse_tool_args(fn["arguments"])
            sess = tool_router.get(fn_name)
            if not fn_name or parsed_args is None or sess is None:
                tool_schema_errors += 1
                tool_output = json.dumps({"error": f"invalid_tool_or_args: {fn_name}"}, ensure_ascii=False)
            else:
                try:
                    mcp_res = await asyncio.wait_for(sess.call_tool(fn_name, parsed_args), timeout=30.0)
                    tool_output, is_err = fmt_fn(mcp_res)
                    if is_err:
                        tool_schema_errors += 1
                    else:
                        tool_calls_ok += 1
                except Exception as exc:
                    tool_schema_errors += 1
                    tool_output = json.dumps({"error": f"mcp_call_failed: {str(exc)[:180]}"}, ensure_ascii=False)

            messages.append({
                "role": "tool",
                "tool_call_id": tc_id,
                "name": fn_name,
                "content": tool_output,
            })

    strict_raw, json_valid, parsed = w07.parse_json_response(last_raw_text)
    if suite == "v05":
        scored = w07.score_v05(task, parsed, call_ok, last_err, tools_unsupported=tools_unsupported)
    else:
        scored = w13.score_v06(task, parsed, call_ok, last_err, tools_unsupported=tools_unsupported)

    if smoke_debug:
        print(
            f"  [SMOKE][{suite.upper()}] {task['task_id']} | finish={last_finish_reason} "
            f"| think_chars={thinking_chars} | tools={tools_used} | ok={scored['is_correct']} "
            f"| pred={scored['pred_value_str']} | raw={last_raw_text[:140]!r}",
            flush=True,
        )

    out: Dict[str, Any] = {
        "call_ok": call_ok,
        "supports_tools": not tools_unsupported,
        "strict_raw_json": strict_raw,
        "json_valid": json_valid,
        "wall_sec": round(total_wall, 3),
        "eval_tokens": total_eval_tok,
        "prompt_tokens": total_prompt_tok,
        "turns_used": turns_used,
        "tool_calls_count": tool_calls_count,
        "tool_calls_ok": tool_calls_ok,
        "tool_schema_errors": tool_schema_errors,
        "tools_used": "|".join(tools_used),
        "thinking_chars": thinking_chars,
        "raw_response_snippet": last_raw_text[:280].replace("\n", "\\n"),
        "api_error": last_err[:200] if last_err else ("finish_reason=length" if (last_finish_reason == "length" and not json_valid) else ""),
        **scored,
    }
    if suite == "v06":
        out["corp_tools_count"] = corp_tools_count
        out["mun_tools_count"] = mun_tools_count
    return out


def eval_v06_before(
    base_url: str,
    model_name: str,
    task: Dict[str, Any],
    max_tokens: int,
    reasoning_effort: str,
) -> Dict[str, Any]:
    """V06 Before（ツール未接続・単一ターン）を実行する。"""
    msgs = [
        {"role": "system", "content": w13.SYSTEM_PROMPT_BEFORE},
        {"role": "user", "content": task["prompt"]},
    ]
    res = post_openai_chat(base_url, model_name, msgs, tools=None, max_tokens=max_tokens, reasoning_effort=reasoning_effort, timeout_sec=240)
    wall_sec = round(float(res["wall_sec"] or 0.0), 3)
    if not res["ok"]:
        scored = w13.score_v06(task, None, False, res["error"], tools_unsupported=False)
        return {
            "call_ok": False, "supports_tools": None, "strict_raw_json": False, "json_valid": False,
            "wall_sec": wall_sec, "eval_tokens": 0, "prompt_tokens": 0, "turns_used": 1,
            "tool_calls_count": 0, "tool_calls_ok": 0, "tool_schema_errors": 0,
            "corp_tools_count": 0, "mun_tools_count": 0, "tools_used": "",
            "thinking_chars": 0, "raw_response_snippet": "", "api_error": res["error"][:200], **scored,
        }
    content, reasoning, _, finish_reason, eval_tok, prompt_tok = _extract_choice_fields(res["resp"])
    strict_raw, json_valid, parsed = w07.parse_json_response(content)
    scored = w13.score_v06(task, parsed, True, "", tools_unsupported=False)
    err_note = "finish_reason=length" if (finish_reason == "length" and not json_valid) else ""
    return {
        "call_ok": True, "supports_tools": None, "strict_raw_json": strict_raw, "json_valid": json_valid,
        "wall_sec": wall_sec, "eval_tokens": eval_tok, "prompt_tokens": prompt_tok, "turns_used": 1,
        "tool_calls_count": 0, "tool_calls_ok": 0, "tool_schema_errors": 0,
        "corp_tools_count": 0, "mun_tools_count": 0, "tools_used": "",
        "thinking_chars": len(reasoning), "raw_response_snippet": content[:280].replace("\n", "\\n"),
        "api_error": err_note, **scored,
    }


def eval_v08_or_v09_task(
    suite: str,
    base_url: str,
    model_name: str,
    task: Dict[str, Any],
    max_tokens: int,
    reasoning_effort: str,
    smoke_debug: bool = False,
) -> Dict[str, Any]:
    """V08 / V09 単一ターン推論を実行する。"""
    sys_prompt = w14.SYSTEM_PROMPT_V08 if suite == "v08" else w14.SYSTEM_PROMPT_V09
    msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": task["prompt"]}]
    res = post_openai_chat(
        base_url=base_url,
        model_name=model_name,
        messages=msgs,
        tools=None,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        timeout_sec=240,
    )
    wall_sec = round(float(res["wall_sec"] or 0.0), 3)
    if not res["ok"]:
        scored = w14.score_single_turn(task, None, False, res["error"])
        return {
            "call_ok": False, "strict_raw_json": False, "json_valid": False,
            "wall_sec": wall_sec, "eval_tokens": 0, "prompt_tokens": 0,
            "thinking_chars": 0, "raw_response_snippet": "", "api_error": res["error"][:200], **scored,
        }
    content, reasoning, _, finish_reason, eval_tok, prompt_tok = _extract_choice_fields(res["resp"])
    strict_raw, json_valid, parsed = w07.parse_json_response(content)
    scored = w14.score_single_turn(task, parsed, True, "")
    if smoke_debug:
        print(
            f"  [SMOKE][{suite.upper()}] {task['task_id']} | finish={finish_reason} "
            f"| think_chars={len(reasoning)} | tok=({prompt_tok}->{eval_tok}) | ok={scored['is_correct']} "
            f"| pred={scored['pred_value_str']} | raw={content[:140]!r}",
            flush=True,
        )
    err_note = "finish_reason=length" if (finish_reason == "length" and not json_valid) else ""
    return {
        "call_ok": True, "strict_raw_json": strict_raw, "json_valid": json_valid,
        "wall_sec": wall_sec, "eval_tokens": eval_tok, "prompt_tokens": prompt_tok,
        "thinking_chars": len(reasoning), "raw_response_snippet": content[:260].replace("\n", "\\n"),
        "api_error": err_note, **scored,
    }


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _load_done_v05(ckpt_path: Path) -> set[Tuple[int, str, str, str]]:
    done: set[Tuple[int, str, str, str]] = set()
    if not ckpt_path.exists():
        return done
    for r in _load_jsonl(ckpt_path):
        done.add((int(r.get("run_id", 1)), r["model_name"], r["mode"], r["task_id"]))
    return done


def _load_done_v06(ckpt_path: Path) -> set[Tuple[str, str, str]]:
    done: set[Tuple[str, str, str]] = set()
    if not ckpt_path.exists():
        return done
    for r in _load_jsonl(ckpt_path):
        done.add((r["model_name"], r["mode"], r["task_id"]))
    return done


def _load_done_single(ckpt_path: Path) -> set[Tuple[str, str]]:
    done: set[Tuple[str, str]] = set()
    if not ckpt_path.exists():
        return done
    for r in _load_jsonl(ckpt_path):
        done.add((r["model_name"], r["task_id"]))
    return done


async def run_all_suites_for_model(args: argparse.Namespace) -> None:
    bench_root = Path(args.bench_root)
    ckpt_dir = bench_root / ("smoke_ckpt" if args.smoke else ".")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = bench_root / "model_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    gguf_path = Path(args.gguf_path)
    llama_ver = detect_llama_version(args.llama_bin)
    meta = inspect_and_verify_gguf_model(args.model, args.hf_repo, gguf_path, llama_ver)
    meta["max_tokens"] = args.max_tokens
    meta["reasoning_effort"] = args.reasoning_effort or "default(medium)"
    safe_name = w07.safe_filename(args.model)

    think_req = f"harmony_{args.reasoning_effort}" if args.reasoning_effort else "harmony_default"
    think_param_mode = think_req

    suites = [s.strip().lower() for s in args.suites.split(",") if s.strip()]
    if args.smoke:
        # スモークは V05 After(2) + V06 After(2) + V08(2) + V09(2) = 8 推論を実行
        suites = ["v05_smoke", "v06_smoke", "v08", "v09"]

    # まだ未完了タスクがあるか事前判定（無駄なサーバー起動を回避）
    v05_tasks_all = _load_jsonl(bench_root / "v05_tasks.jsonl")
    v06_tasks_all = _load_jsonl(bench_root / "v06_tasks.jsonl")
    v08_tasks_all = _load_jsonl(bench_root / "v08_tasks.jsonl")
    v09_tasks_all = _load_jsonl(bench_root / "v09_tasks.jsonl")

    ckpt_v05_r1 = ckpt_dir / ("smoke_v05.jsonl" if args.smoke else "ckpt_v05_llmjp41_run1.jsonl")
    ckpt_v05_rep = ckpt_dir / "ckpt_v05_llmjp41_rep2_3.jsonl"
    ckpt_v06 = ckpt_dir / ("smoke_v06.jsonl" if args.smoke else "ckpt_v06_llmjp41.jsonl")
    ckpt_v08 = ckpt_dir / ("smoke_v08.jsonl" if args.smoke else "ckpt_v08_llmjp41.jsonl")
    ckpt_v09 = ckpt_dir / ("smoke_v09.jsonl" if args.smoke else "ckpt_v09_llmjp41.jsonl")

    if args.smoke:
        for p in (ckpt_v05_r1, ckpt_v06, ckpt_v08, ckpt_v09):
            if p.exists():
                p.unlink()

    srv = LlamaServerManager(
        llama_bin=args.llama_bin,
        gguf_path=gguf_path,
        model_alias=args.model,
        port=args.port,
        ctx_size=args.ctx_size,
        log_path=Path(f"/tmp/llama_server_{safe_name}.log"),
        min_gpu_offload_pct=args.min_gpu_offload_pct,
    )

    try:
        srv.start()
        if srv.native_ctx_detected and srv.native_ctx_detected > 0:
            meta["native_context_length"] = srv.native_ctx_detected
        if not args.smoke:
            (meta_dir / f"{safe_name}.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        print(
            f"[LLAMA-SERVER READY] {args.model} | offload={srv.gpu_offload_pct}% | ctx={args.ctx_size} "
            f"| native_ctx={meta['native_context_length']} | max_tokens={args.max_tokens} | ver={llama_ver}",
            flush=True,
        )

        # --- V05 helpers ---
        async def _run_v05_block(run_id: int, run_before: bool, run_after: bool, target_ckpt: Path, ids_filter: Optional[Tuple[str, ...]] = None) -> None:
            tasks = [t for t in v05_tasks_all if (not ids_filter or t["task_id"] in ids_filter)]
            done_keys = set() if args.smoke else _load_done_v05(target_ckpt)
            todo_b = [t for t in tasks if (run_id, args.model, "before", t["task_id"]) not in done_keys] if run_before else []
            todo_a = [t for t in tasks if (run_id, args.model, "after", t["task_id"]) not in done_keys] if run_after else []
            if not todo_b and not todo_a:
                print(f"[SKIP][V05 run_id={run_id}] {args.model}: 完了済み", flush=True)
                return

            def _emit_v05(cur_mode: str, task: Dict[str, Any], rec: Dict[str, Any]) -> None:
                gpu_snap = w07.query_gpu_telemetry()
                row = {
                    "run_id": run_id,
                    "benchmark_id": "V05",
                    "model_name": args.model,
                    "mode": cur_mode,
                    "mcp_enabled": cur_mode == "after",
                    "license_spdx": meta["license_spdx"],
                    "is_self_quantized": False,
                    "model_size_gb": meta["model_size_gb"],
                    "quantization_level": "Q4_K_M",
                    "parameter_size": meta["parameter_size"],
                    "hardware_gpu_name": gpu_snap["gpu_name"] or meta["hardware_gpu_name"],
                    "task_id": task["task_id"],
                    "category": task["category"],
                    "sub_type": task["sub_type"],
                    "answer_type": task["answer_type"],
                    "expected_answer_str": "null" if task["expected_answer"] is None else str(task["expected_answer"]),
                    "expected_tool": task["expected_tool"],
                    "trap_subtype": task.get("trap_subtype", ""),
                    "think_param_mode": think_param_mode,
                    "think_mode_requested": think_req,
                    "think_mode_effective": think_req,
                    "vram_used_mib": gpu_snap["vram_used_mib"],
                    "vram_total_mib": gpu_snap["vram_total_mib"],
                    "gpu_temp_c": gpu_snap["gpu_temp_c"],
                    "gpu_offload_pct": srv.gpu_offload_pct,
                    "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                    **rec,
                }
                with open(target_ckpt, "a", encoding="utf-8") as fw:
                    fw.write(json.dumps(row, ensure_ascii=False) + "\n")

            for idx, task in enumerate(todo_b, 1):
                rec = eval_single_turn_v05_before(srv.base_url, args.model, task, args.max_tokens, args.reasoning_effort)
                _emit_v05("before", task, rec)
                if idx % 25 == 0 or idx == len(todo_b):
                    print(f"  [V05 r{run_id}][before] {idx}/{len(todo_b)} | last={task['task_id']} ok={rec['is_correct']}", flush=True)

            if todo_a:
                server_params = StdioServerParameters(command="municipality-screener-mcp", args=[])
                with open("/tmp/mcp_server_v05.log", "a", encoding="utf-8") as mcp_log:
                    async with stdio_client(server_params, errlog=mcp_log) as (rs, ws):
                        async with ClientSession(rs, ws) as sess:
                            await sess.initialize()
                            t_list = (await sess.list_tools()).tools
                            openai_tools = [
                                {"type": "function", "function": {"name": t.name, "description": t.description or "", "parameters": t.inputSchema}}
                                for t in t_list
                            ]
                            await asyncio.wait_for(sess.call_tool("list_indicators", {}), timeout=30.0)
                            router = {t.name: sess for t in t_list}
                            for idx, task in enumerate(todo_a, 1):
                                rec = await eval_mcp_after(
                                    "v05", router, openai_tools, srv.base_url, args.model, task,
                                    args.max_tokens, args.reasoning_effort, smoke_debug=args.smoke,
                                )
                                _emit_v05("after", task, rec)
                                if idx % 25 == 0 or idx == len(todo_a):
                                    print(f"  [V05 r{run_id}][after] {idx}/{len(todo_a)} | last={task['task_id']} ok={rec['is_correct']} tc={rec['tool_calls_count']}", flush=True)

        # --- V06 helper ---
        async def _run_v06_block(run_before: bool, run_after: bool, ids_filter: Optional[Tuple[str, ...]] = None) -> None:
            tasks = [t for t in v06_tasks_all if (not ids_filter or t["task_id"] in ids_filter)]
            done_keys = set() if args.smoke else _load_done_v06(ckpt_v06)
            todo_b = [t for t in tasks if (args.model, "before", t["task_id"]) not in done_keys] if run_before else []
            todo_a = [t for t in tasks if (args.model, "after", t["task_id"]) not in done_keys] if run_after else []
            if not todo_b and not todo_a:
                print(f"[SKIP][V06] {args.model}: 完了済み", flush=True)
                return

            def _emit_v06(cur_mode: str, task: Dict[str, Any], rec: Dict[str, Any]) -> None:
                gpu_snap = w07.query_gpu_telemetry()
                row = {
                    "benchmark_id": "V06",
                    "model_name": args.model,
                    "mode": cur_mode,
                    "mcp_enabled": cur_mode == "after",
                    "license_spdx": meta["license_spdx"],
                    "is_self_quantized": False,
                    "model_size_gb": meta["model_size_gb"],
                    "quantization_level": "Q4_K_M",
                    "parameter_size": meta["parameter_size"],
                    "hardware_gpu_name": gpu_snap["gpu_name"] or meta["hardware_gpu_name"],
                    "task_id": task["task_id"],
                    "category": task["category"],
                    "sub_type": task["sub_type"],
                    "answer_type": task["answer_type"],
                    "expected_answer_str": "null" if task["expected_answer"] is None else str(task["expected_answer"]),
                    "trap_subtype": task.get("trap_subtype", ""),
                    "think_mode_requested": think_req,
                    "think_mode_effective": think_req,
                    "vram_used_mib": gpu_snap["vram_used_mib"],
                    "vram_total_mib": gpu_snap["vram_total_mib"],
                    "gpu_temp_c": gpu_snap["gpu_temp_c"],
                    "gpu_offload_pct": srv.gpu_offload_pct,
                    "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                    **rec,
                }
                with open(ckpt_v06, "a", encoding="utf-8") as fw:
                    fw.write(json.dumps(row, ensure_ascii=False) + "\n")

            for idx, task in enumerate(todo_b, 1):
                rec = eval_v06_before(srv.base_url, args.model, task, args.max_tokens, args.reasoning_effort)
                _emit_v06("before", task, rec)
                if idx % 25 == 0 or idx == len(todo_b):
                    print(f"  [V06][before] {idx}/{len(todo_b)} | last={task['task_id']} ok={rec['is_correct']}", flush=True)

            if todo_a:
                corp_srv = StdioServerParameters(
                    command=sys.executable,
                    args=[str(bench_root / "v06_corp_registry_mcp.py")],
                    env={**os.environ, "V06_CORP_REGISTRY_PATH": str(bench_root / "public_corp_registry.json")},
                )
                mun_srv = StdioServerParameters(command="municipality-screener-mcp", args=[])
                with open("/tmp/mcp_server_v06.log", "a", encoding="utf-8") as mcp_log:
                    async with stdio_client(corp_srv, errlog=mcp_log) as (cr, cw):
                        async with ClientSession(cr, cw) as sess_corp:
                            async with stdio_client(mun_srv, errlog=mcp_log) as (mr, mw):
                                async with ClientSession(mr, mw) as sess_mun:
                                    await sess_corp.initialize()
                                    await sess_mun.initialize()
                                    tc_list = (await sess_corp.list_tools()).tools
                                    tm_list = (await sess_mun.list_tools()).tools
                                    router: Dict[str, ClientSession] = {}
                                    openai_tools: List[Dict[str, Any]] = []
                                    for t in tc_list:
                                        router[t.name] = sess_corp
                                        openai_tools.append({"type": "function", "function": {"name": t.name, "description": t.description or "", "parameters": t.inputSchema}})
                                    for t in tm_list:
                                        router[t.name] = sess_mun
                                        openai_tools.append({"type": "function", "function": {"name": t.name, "description": t.description or "", "parameters": t.inputSchema}})
                                    await asyncio.wait_for(sess_corp.call_tool("verify_corporate_number", {"corporate_number": "1010001000006"}), timeout=20.0)
                                    await asyncio.wait_for(sess_mun.call_tool("list_indicators", {}), timeout=30.0)
                                    for idx, task in enumerate(todo_a, 1):
                                        rec = await eval_mcp_after(
                                            "v06", router, openai_tools, srv.base_url, args.model, task,
                                            args.max_tokens, args.reasoning_effort, smoke_debug=args.smoke,
                                        )
                                        _emit_v06("after", task, rec)
                                        if idx % 25 == 0 or idx == len(todo_a):
                                            print(f"  [V06][after] {idx}/{len(todo_a)} | last={task['task_id']} ok={rec['is_correct']} corp={rec['corp_tools_count']} mun={rec['mun_tools_count']}", flush=True)

        # --- V08 / V09 helper ---
        def _run_single_suite(suite_name: str, tasks_all: List[Dict[str, Any]], target_ckpt: Path, ids_filter: Optional[Tuple[str, ...]] = None) -> None:
            tasks = [t for t in tasks_all if (not ids_filter or t["task_id"] in ids_filter)]
            done_ids = set() if args.smoke else _load_done_single(target_ckpt)
            todo = [t for t in tasks if (args.model, t["task_id"]) not in done_ids]
            if not todo:
                print(f"[SKIP][{suite_name.upper()}] {args.model}: 完了済み", flush=True)
                return
            native_ctx = meta["native_context_length"]
            applied_ctx = min(args.ctx_size, int(native_ctx)) if native_ctx else args.ctx_size

            for idx, task in enumerate(todo, 1):
                rec = eval_v08_or_v09_task(
                    suite_name, srv.base_url, args.model, task, args.max_tokens, args.reasoning_effort, smoke_debug=args.smoke
                )
                gpu_snap = w07.query_gpu_telemetry()
                p_chars = len(task["prompt"])
                ctx_risk = bool(native_ctx is not None and (p_chars / 2.2) > int(native_ctx) * 0.9)
                row: Dict[str, Any] = {
                    "benchmark_id": suite_name.upper(),
                    "model_name": args.model,
                    "license_spdx": meta["license_spdx"],
                    "is_self_quantized": False,
                    "model_size_gb": meta["model_size_gb"],
                    "quantization_level": "Q4_K_M",
                    "parameter_size": meta["parameter_size"],
                    "native_context_length": native_ctx,
                    "applied_num_ctx": applied_ctx,
                    "context_truncated_risk": ctx_risk,
                    "prompt_chars": p_chars,
                    "hardware_gpu_name": gpu_snap["gpu_name"] or meta["hardware_gpu_name"],
                    "task_id": task["task_id"],
                    "answer_type": task["answer_type"],
                    "expected_answer_str": "null" if task["expected_answer"] is None else str(task["expected_answer"]),
                    "think_mode_requested": think_req,
                    "think_mode_effective": think_req,
                    "vram_used_mib": gpu_snap["vram_used_mib"],
                    "vram_total_mib": gpu_snap["vram_total_mib"],
                    "gpu_temp_c": gpu_snap["gpu_temp_c"],
                    "gpu_offload_pct": srv.gpu_offload_pct,
                    "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                    **rec,
                }
                if suite_name == "v08":
                    row["category"] = task["category"]
                    row["sub_type"] = task["sub_type"]
                else:
                    row["base_id"] = task["base_id"]
                    row["sub_type"] = task["sub_type"]
                    row["context_tier"] = task["context_tier"]
                    row["target_position"] = task["target_position"]
                    row["law_id"] = task["law_id"]
                    row["law_title"] = task["law_title"]
                    row["context_chars"] = task["context_chars"]

                with open(target_ckpt, "a", encoding="utf-8") as fw:
                    fw.write(json.dumps(row, ensure_ascii=False) + "\n")
                if idx % 40 == 0 or idx == len(todo):
                    print(f"  [{suite_name.upper()}] {idx}/{len(todo)} | last={task['task_id']} ok={rec['is_correct']}", flush=True)

        # スイート順次実行（反復 Run2 / Run3 の開始前にはサーバーを再起動してキャッシュ消去）
        for s_idx, s_name in enumerate(suites):
            if s_name == "v05_smoke":
                await _run_v05_block(1, run_before=False, run_after=True, target_ckpt=ckpt_v05_r1, ids_filter=SMOKE_V05_IDS)
            elif s_name == "v06_smoke":
                await _run_v06_block(run_before=False, run_after=True, ids_filter=SMOKE_V06_IDS)
            elif s_name == "v05_ba":
                await _run_v05_block(1, run_before=True, run_after=True, target_ckpt=ckpt_v05_r1)
            elif s_name == "v05_rep2":
                if len(_load_done_v05(ckpt_v05_rep) & {(2, args.model, "after", t["task_id"]) for t in v05_tasks_all}) < len(v05_tasks_all):
                    srv.restart()
                await _run_v05_block(2, run_before=False, run_after=True, target_ckpt=ckpt_v05_rep)
            elif s_name == "v05_rep3":
                if len(_load_done_v05(ckpt_v05_rep) & {(3, args.model, "after", t["task_id"]) for t in v05_tasks_all}) < len(v05_tasks_all):
                    srv.restart()
                await _run_v05_block(3, run_before=False, run_after=True, target_ckpt=ckpt_v05_rep)
            elif s_name == "v06":
                await _run_v06_block(run_before=True, run_after=True)
            elif s_name == "v08":
                _run_single_suite("v08", v08_tasks_all, ckpt_v08, ids_filter=(SMOKE_V08_IDS if args.smoke else None))
            elif s_name == "v09":
                _run_single_suite("v09", v09_tasks_all, ckpt_v09, ids_filter=(SMOKE_V09_IDS if args.smoke else None))
            else:
                raise ValueError(f"未知のスイート名: {s_name}")

        print(f"[DONE ALL SUITES] {args.model} | suites={suites}", flush=True)
    finally:
        srv.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM-jp-4.1 (llama.cpp) 統合ベンチマークワーカー")
    parser.add_argument("--model", required=True, help="正規モデル識別子 (例: hf.co/llm-jp/llm-jp-4.1-8b-thinking-gguf:Q4_K_M)")
    parser.add_argument("--hf-repo", required=True, help="Hugging Face リポジトリID (例: llm-jp/llm-jp-4.1-8b-thinking-gguf)")
    parser.add_argument("--gguf-path", required=True, help="ダウンロード済み GGUF ファイルパス")
    parser.add_argument("--llama-bin", default="/content/llama_cpp_bin/llama-server", help="llama-server バイナリパス")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--ctx-size", type=int, default=24576)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--reasoning-effort", default="", help="空=公式既定(medium), low/medium/high 等")
    parser.add_argument("--suites", default="v05_ba,v05_rep2,v05_rep3,v06,v08,v09")
    parser.add_argument("--bench-root", default=str(DEFAULT_BENCH_ROOT))
    parser.add_argument("--min-gpu-offload-pct", type=float, default=100.0)
    parser.add_argument("--smoke", action="store_true", help="8推論スモークテストを実行")
    args = parser.parse_args()

    asyncio.run(run_all_suites_for_model(args))


if __name__ == "__main__":
    main()
