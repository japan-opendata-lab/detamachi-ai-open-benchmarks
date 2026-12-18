"""Colab GPU 上の vLLM OpenAI互換サーバーを用いた 6スイート統合ベンチマークワーカー。

Tokyo Tech Swallow シリーズ（GPT-OSS-Swallow-20B-MXFP4 / Qwen3-Swallow-32B-AWQ-INT4 /
Qwen3-Swallow-8B-AWQ-INT4 等、vLLM 公式サポートの Apache-2.0 / MIT モデル）を対象に、
以下 6 スイート（1モデル 1,480 推論）を共通データセット・共通採点関数・再現設定
（temperature=0.0, seed=42, max_tokens=3072, --no-enable-prefix-caching, 反復間サーバー再起動）で実行する:
  1. v05_ba   : V05 自治体スクリーナー MCP Before / After (run_id=1, 400推論)
  2. v05_rep2 : V05 After 反復2回目 (run_id=2, 200推論, 再起動後)
  3. v05_rep3 : V05 After 反復3回目 (run_id=3, 200推論, 再起動後)
  4. v06      : V06 法人番号×自治体 2MCP縦断 Before / After (400推論)
  5. v08      : V08 神Excel構造解析 (160推論)
  6. v09      : V09 e-Gov法令長文読解 (120推論)

使い方:
  python3 18_colab_vllm_suite_worker.py --smoke --model hf.co/tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2-AWQ-INT4 --hf-repo tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2-AWQ-INT4
  python3 18_colab_vllm_suite_worker.py --model hf.co/tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2-AWQ-INT4 --hf-repo tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2-AWQ-INT4
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import re
import signal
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


def _load_sibling_module(module_name: str, filename: str):
    """数字プレフィックス付き同一ディレクトリモジュールを動的ロードする。"""
    target = SCRIPT_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, str(target))
    if spec is None or spec.loader is None:
        raise ImportError(f"スクリプトを読み込めません: {target}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


w07 = _load_sibling_module("w07_mcp", "07_colab_v05_mcp_worker.py")
w13 = _load_sibling_module("w13_v06", "13_colab_v06_multihop_worker.py")
w14 = _load_sibling_module("w14_v08_v09", "14_colab_v08_v09_worker.py")

APPROVED_SPDX = {"Apache-2.0", "MIT"}
DEFAULT_BENCH_ROOT = Path("/content/swallow_bench")

SMOKE_V05_IDS = ("V05_T1_01", "V05_T4_01")
SMOKE_V06_IDS = ("V06_C1_01", "V06_C3_01")
SMOKE_V08_IDS = ("V08_K1_01", "V08_K2_01")
SMOKE_V09_IDS = ("V09_L1_01_SHORT", "V09_L2_01_MEDIUM", "V09_L3_01_LONG")

KNOWN_MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "hf.co/tokyotech-llm/GPT-OSS-Swallow-20B-RL-v0.1-MXFP4": {
        "parameter_size": "21.5B",
        "quantization_level": "MXFP4",
        "model_size_gb": 13.76,
        "family": "gpt_oss_swallow",
        "native_context_length": 131072,
        "tool_parser": "openai",
        "reasoning_parser": "openai_gptoss",
        "reasoning_effort": "medium",
    },
    "hf.co/tokyotech-llm/Qwen3-Swallow-32B-RL-v0.2-AWQ-INT4": {
        "parameter_size": "32.8B",
        "quantization_level": "AWQ-INT4",
        "model_size_gb": 19.33,
        "family": "qwen3_swallow",
        "native_context_length": 40960,
        "tool_parser": "hermes",
        "reasoning_parser": "qwen3",
        "reasoning_effort": "",
    },
    "hf.co/tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2-AWQ-INT4": {
        "parameter_size": "8.2B",
        "quantization_level": "AWQ-INT4",
        "model_size_gb": 6.10,
        "family": "qwen3_swallow",
        "native_context_length": 40960,
        "tool_parser": "hermes",
        "reasoning_parser": "qwen3",
        "reasoning_effort": "",
        "declared_capabilities": ["completion", "tools", "thinking"],
    },
    "hf.co/elyza/ELYZA-Thinking-1.0-llm-jp-4-32b-a3b": {
        "parameter_size": "32.1B (A3B)",
        "quantization_level": "BF16",
        "model_size_gb": 64.28,
        "family": "elyza_llmjp4_moe",
        "native_context_length": 65536,
        "tool_parser": "llmjp_harmony",
        "tool_parser_plugin": "vllm_plugins/llmjp_harmony_tool_parser.py",
        "reasoning_parser": "llmjp4",
        "reasoning_parser_plugin": "vllm_plugins/multi_parser_loader.py",
        "reasoning_effort": "",
        "moe_backend": "triton",
        "declared_capabilities": ["completion", "tools", "thinking"],
    },
    "hf.co/elyza/ELYZA-Thinking-1.0-llm-jp-4-33b": {
        "parameter_size": "33.2B",
        "quantization_level": "BF16",
        "model_size_gb": 66.44,
        "family": "elyza_llmjp4",
        "native_context_length": 65536,
        "tool_parser": "llmjp_harmony",
        "tool_parser_plugin": "vllm_plugins/llmjp_harmony_tool_parser.py",
        "reasoning_parser": "llmjp4",
        "reasoning_parser_plugin": "vllm_plugins/multi_parser_loader.py",
        "reasoning_effort": "",
        "declared_capabilities": ["completion", "tools", "thinking"],
    },
    "hf.co/elyza/ELYZA-Thinking-1.0-Qwen-32B": {
        "parameter_size": "32.8B",
        "quantization_level": "BF16",
        "model_size_gb": 65.53,
        "family": "elyza_qwen25",
        "native_context_length": 131072,
        "tool_parser": "",
        "tool_parser_plugin": "",
        "reasoning_parser": "deepseek_r1",
        "reasoning_parser_plugin": "",
        "reasoning_effort": "",
        "declared_capabilities": ["completion", "thinking"],
    },
    "hf.co/cyberagent/CAT-Thinking-8B": {
        "parameter_size": "8.2B",
        "quantization_level": "BF16",
        "model_size_gb": 16.38,
        "family": "cat_qwen3_swallow",
        "native_context_length": 40960,
        "tool_parser": "hermes",
        "tool_parser_plugin": "",
        "reasoning_parser": "qwen3",
        "reasoning_parser_plugin": "",
        "reasoning_effort": "",
        "declared_capabilities": ["completion", "tools", "thinking"],
    },
    "hf.co/cyberagent/CAT-Paws-8B": {
        "parameter_size": "8.2B",
        "quantization_level": "BF16",
        "model_size_gb": 16.38,
        "family": "cat_qwen3_swallow",
        "native_context_length": 40960,
        "tool_parser": "hermes",
        "tool_parser_plugin": "",
        "reasoning_parser": "qwen3",
        "reasoning_parser_plugin": "",
        "reasoning_effort": "",
        "declared_capabilities": ["completion", "tools", "thinking"],
    },
    "hf.co/sbintuitions/sarashina2.2-3b-instruct-v0.1": {
        "parameter_size": "3.4B",
        "quantization_level": "BF16",
        "model_size_gb": 6.71,
        "family": "sarashina2",
        "native_context_length": 8192,
        "tool_parser": "",
        "tool_parser_plugin": "",
        "reasoning_parser": "",
        "reasoning_parser_plugin": "",
        "reasoning_effort": "",
        "declared_capabilities": ["completion"],
    },
}


def ensure_hf_vllm_plugins(hf_repo: str, plugin_root: Path, rel_or_abs_path: str) -> str:
    """HF リポジトリ同梱の vllm_plugins/* を取得し、ローカルファイルパスへ解決する。"""
    if not rel_or_abs_path:
        return ""
    candidate = Path(rel_or_abs_path)
    if candidate.is_file():
        return str(candidate.resolve())
    target_in_root = plugin_root / rel_or_abs_path
    if not target_in_root.is_file():
        from huggingface_hub import snapshot_download  # type: ignore

        plugin_root.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=hf_repo,
            allow_patterns=["vllm_plugins/*"],
            local_dir=str(plugin_root),
        )
    if not target_in_root.is_file():
        raise FileNotFoundError(
            f"HF公式プラグインが見つかりません: repo={hf_repo}, path={target_in_root}"
        )
    return str(target_in_root.resolve())


def query_hf_repo_metadata(hf_repo: str) -> Dict[str, Any]:
    """Hugging Face API から safetensors サイズ・sha・config を取得する。"""
    api_url = f"https://huggingface.co/api/models/{hf_repo}?blobs=true"
    req = urllib.request.Request(api_url, headers={"User-Agent": "detamachi-benchmark/4.1"})
    info: Dict[str, Any] = {"sha": "", "safetensors_bytes": 0, "weight_files": 0, "first_oid": ""}
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        info["sha"] = str(data.get("sha") or "")
        siblings = data.get("siblings") or []
        total_b = 0
        w_files = 0
        first_oid = ""
        for item in siblings:
            rfn = str(item.get("rfilename") or "")
            if rfn.endswith(".safetensors"):
                w_files += 1
                total_b += int(item.get("size") or 0)
                if not first_oid:
                    lfs = item.get("lfs") or {}
                    first_oid = str(lfs.get("oid") or item.get("blobId") or "")
        info["safetensors_bytes"] = total_b
        info["weight_files"] = w_files
        info["first_oid"] = first_oid
    except Exception as exc:
        info["note"] = str(exc)[:180]
    return info


def detect_vllm_version() -> str:
    """インストール済み vLLM パッケージのバージョンを返す。"""
    try:
        import vllm  # type: ignore

        return f"vllm {getattr(vllm, '__version__', 'unknown')}"
    except Exception as exc:
        return f"vllm (unknown: {exc})"


def inspect_and_verify_hf_model(
    model_name: str,
    hf_repo: str,
    vllm_version: str,
) -> Dict[str, Any]:
    """HF APIライセンス確認（Apache-2.0/MIT必須）と実重みメタを生成する。"""
    canonical_hf = f"hf.co/{hf_repo}"
    spdx, lic_excerpt = w07.verify_hf_api_license(canonical_hf)
    if spdx not in APPROVED_SPDX:
        raise RuntimeError(f"非OSIライセンス検出 ({model_name}): {spdx} | {lic_excerpt}")

    hf_info = query_hf_repo_metadata(hf_repo)
    known = KNOWN_MODEL_SPECS.get(model_name, {})
    size_bytes = int(hf_info.get("safetensors_bytes") or 0)
    size_gb = round(size_bytes / 1e9, 2) if size_bytes > 0 else float(known.get("model_size_gb", 0.0))
    gpu_snap = w07.query_gpu_telemetry()
    digest_ref = hf_info.get("sha") or hf_info.get("first_oid") or ""

    return {
        "ollama_name": model_name,
        "hf_repo": hf_repo,
        "inference_runtime": vllm_version,
        "license_spdx": spdx,
        "model_size_bytes": size_bytes,
        "model_size_gb": size_gb,
        "hf_commit_sha": hf_info.get("sha") or "",
        "model_digest_sha256": f"hf-sha:{digest_ref}" if digest_ref else "",
        "parameter_size": known.get("parameter_size", ""),
        "quantization_level": known.get("quantization_level", "AWQ-INT4"),
        "family": known.get("family", "swallow"),
        "declared_capabilities": list(known.get("declared_capabilities") or ["completion", "tools", "thinking"]),
        "native_context_length": known.get("native_context_length", 40960),
        "license_excerpt": lic_excerpt,
        "is_self_quantized": False,
        "base_model": "",
        "conflict_of_interest_disclosure": "",
        "hardware_gpu_name": gpu_snap.get("gpu_name") or "",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }


class VllmServerManager:
    """vLLM OpenAI互換サーバーの起動・GPU占有確認・ウォームアップ・停止を管理する。"""

    def __init__(
        self,
        hf_repo: str,
        served_model_name: str,
        port: int,
        max_model_len: int,
        gpu_memory_utilization: float,
        dtype: str,
        quantization: str,
        tool_parser: str,
        reasoning_parser: str,
        enforce_eager: bool,
        log_path: Path,
        tool_parser_plugin: str = "",
        reasoning_parser_plugin: str = "",
        moe_backend: str = "",
        startup_timeout_sec: int = 900,
    ) -> None:
        self.hf_repo = hf_repo
        self.served_model_name = served_model_name
        self.port = port
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.dtype = dtype
        self.quantization = quantization
        self.tool_parser = tool_parser
        self.reasoning_parser = reasoning_parser
        self.tool_parser_plugin = tool_parser_plugin
        self.reasoning_parser_plugin = reasoning_parser_plugin
        self.moe_backend = moe_backend
        self.enforce_eager = enforce_eager
        self.startup_timeout_sec = max(120, int(startup_timeout_sec))
        self.log_path = log_path
        self.proc: Optional[subprocess.Popen[str]] = None
        self.log_fp: Optional[Any] = None
        self.gpu_offload_pct: Optional[float] = 100.0
        self.base_url = f"http://127.0.0.1:{port}"

    def start(self) -> None:
        """vllm serve を起動し、/health と /v1/models 待機・ウォームアップを実行する。"""
        self.stop()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_fp = open(self.log_path, "w", encoding="utf-8", errors="replace")

        cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", self.hf_repo,
            "--served-model-name", self.served_model_name,
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--dtype", self.dtype,
            "--max-model-len", str(self.max_model_len),
            "--gpu-memory-utilization", str(self.gpu_memory_utilization),
            "--no-enable-prefix-caching",
            "--trust-remote-code",
        ]
        if self.quantization:
            cmd.extend(["--quantization", self.quantization])
        if self.moe_backend:
            cmd.extend(["--moe-backend", self.moe_backend])
        if self.tool_parser:
            if self.tool_parser_plugin:
                cmd.extend(["--tool-parser-plugin", self.tool_parser_plugin])
            cmd.extend(["--enable-auto-tool-choice", "--tool-call-parser", self.tool_parser])
        if self.reasoning_parser:
            if self.reasoning_parser_plugin:
                cmd.extend(["--reasoning-parser-plugin", self.reasoning_parser_plugin])
            cmd.extend(["--reasoning-parser", self.reasoning_parser])
        if self.enforce_eager:
            cmd.append("--enforce-eager")

        env = {**os.environ, "VLLM_USE_V1": os.environ.get("VLLM_USE_V1", "1")}
        self.proc = subprocess.Popen(
            cmd,
            stdout=self.log_fp,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            start_new_session=True,
        )

        # モデルダウンロード＋GPUロード＋グラフ構築のため startup_timeout_sec 秒待機
        deadline = time.monotonic() + float(self.startup_timeout_sec)
        ready = False
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                log_tail = self._read_log_tail(3000)
                raise RuntimeError(f"vLLM サーバーが起動直後に終了 (rc={self.proc.returncode}):\n{log_tail}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/v1/models", timeout=5) as resp:
                    if resp.status == 200:
                        body = json.loads(resp.read().decode("utf-8"))
                        ids = [m.get("id") for m in (body.get("data") or [])]
                        if self.served_model_name in ids:
                            ready = True
                            break
            except Exception:
                pass
            time.sleep(2.0)

        if not ready:
            log_tail = self._read_log_tail(3000)
            self.stop()
            raise RuntimeError(f"vLLM サーバーが {self.startup_timeout_sec} 秒以内に起動完了しませんでした:\n{log_tail}")

        self._verify_gpu_execution()
        self._warmup()

    def _verify_gpu_execution(self) -> None:
        """vLLM が CPU オフロードなし・100% GPU で稼働していることを確認する。"""
        log_text = self._read_log_tail(12000)
        if "cpu_offload_gb" in log_text.lower() and "cpu_offload_gb=0" not in log_text.lower():
            raise RuntimeError("vLLM ログに予期しない CPU オフロードが検出されました")
        snap = w07.query_gpu_telemetry()
        if not snap.get("vram_used_mib") or float(snap["vram_used_mib"]) < 500:
            raise RuntimeError(f"GPU VRAM 使用量が異常に小さいです: {snap}")
        self.gpu_offload_pct = 100.0

    def _warmup(self) -> None:
        """1件の軽量推論でサービング準備を完了させる。"""
        res = post_openai_chat(
            base_url=self.base_url,
            model_name=self.served_model_name,
            messages=[{"role": "user", "content": "OKとだけ返してください。"}],
            tools=None,
            max_tokens=32,
            reasoning_effort="",
            timeout_sec=90,
        )
        if not res["ok"]:
            raise RuntimeError(f"vLLM ウォームアップ推論失敗: {res['error']}")

    def restart(self) -> None:
        """反復測定間のキャッシュ完全消去のためサーバーを再起動する。"""
        print(f"[VLLM-SERVER] 再起動中（キャッシュ消去）: {self.served_model_name}", flush=True)
        self.stop()
        time.sleep(3.0)
        self.start()

    def stop(self) -> None:
        """プロセスグループごと確実に停止して GPU VRAM を解放する。"""
        if self.proc is not None:
            if self.proc.poll() is None:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                    self.proc.wait(timeout=20)
                except Exception:
                    try:
                        os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                        self.proc.wait(timeout=10)
                    except Exception:
                        pass
            self.proc = None
        if self.log_fp is not None:
            try:
                self.log_fp.close()
            except Exception:
                pass
            self.log_fp = None

    def _read_log_tail(self, chars: int = 2000) -> str:
        try:
            txt = self.log_path.read_text(encoding="utf-8", errors="replace")
            return txt[-chars:]
        except Exception:
            return ""


def _query_vllm_prompt_tokens(
    base_url: str,
    model_name: str,
    messages: List[Dict[str, Any]],
    timeout_sec: int = 15,
) -> Optional[int]:
    """vLLM /tokenize エンドポイントへ chat messages の実トークン数を問い合わせる。"""
    req = urllib.request.Request(
        f"{base_url}/tokenize",
        data=json.dumps({"model": model_name, "messages": messages}, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        cnt = data.get("count")
        return int(cnt) if cnt is not None else None
    except Exception:
        return None


def _extract_vllm_ctx_limits(err_body: str) -> Optional[Tuple[int, int]]:
    """vLLM HTTP 400 のコンテキスト長超過本文から (max_len, input_tokens) を抽出する。"""
    m_max = re.search(r"maximum context length is (\d+) tokens", err_body, flags=re.I)
    if not m_max:
        return None
    max_len = int(m_max.group(1))
    for pat in (
        r"(?:your request has|you passed)\s+(\d+)\s+input tokens",
        r"\((\d+)\s+in the messages",
        r"input tokens\s*\((\d+)\)",
    ):
        m_in = re.search(pat, err_body, flags=re.I)
        if m_in:
            return max_len, int(m_in.group(1))
    return None


def post_openai_chat(
    base_url: str,
    model_name: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    max_tokens: int = 3072,
    reasoning_effort: str = "",
    timeout_sec: int = 240,
) -> Dict[str, Any]:
    """OpenAI互換 /v1/chat/completions エンドポイントを呼び出す。"""
    t0 = time.perf_counter()
    cur_max_tokens = max_tokens

    for attempt in range(2):
        body: Dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 42,
            "max_tokens": cur_max_tokens,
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
            tools_unsup = (
                e.code == 400
                and ("does not support tools" in err_body.lower() or "tool-call-parser" in err_body.lower())
            )
            if attempt == 0 and e.code == 400 and not tools_unsup:
                m_max = re.search(r"maximum context length is (\d+) tokens", err_body, flags=re.I)
                if m_max:
                    max_len = int(m_max.group(1))
                    input_tokens = _query_vllm_prompt_tokens(base_url, model_name, messages)
                    if input_tokens is None:
                        limits = _extract_vllm_ctx_limits(err_body)
                        input_tokens = limits[1] if limits is not None else None
                    # プロンプト自体が max_model_len 未満の場合に限り、max_tokens のみを安全クランプして1回再試行する
                    if input_tokens is not None and input_tokens < max_len - 64:
                        clamped_max_tokens = min(max_tokens, max_len - input_tokens - 16)
                        if 0 < clamped_max_tokens < cur_max_tokens:
                            cur_max_tokens = clamped_max_tokens
                            continue
            return {
                "ok": False,
                "wall_sec": time.perf_counter() - t0,
                "resp": {},
                "error": f"HTTP {e.code}: {err_body[:280]}",
                "tools_unsupported": tools_unsup,
            }
        except Exception as exc:
            return {
                "ok": False,
                "wall_sec": time.perf_counter() - t0,
                "resp": {},
                "error": str(exc)[:280],
                "tools_unsupported": False,
            }

    return {
        "ok": False,
        "wall_sec": time.perf_counter() - t0,
        "resp": {},
        "error": "Unexpected retry termination",
        "tools_unsupported": False,
    }


def _strip_inline_think(text: str) -> Tuple[str, str]:
    """パーサ未分離時のフォールバックとして <think>...</think> を分離する。"""
    if not text or "<think>" not in text:
        return text, ""

    thinks = re.findall(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    if thinks:
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        return cleaned, "\n".join(thinks)
    # 閉じタグ前に max_tokens に達した場合
    head, tail = text.split("<think>", 1)
    return head.strip(), tail.strip()


def _extract_choice_fields(resp_body: Dict[str, Any]) -> Tuple[str, str, List[Dict[str, Any]], str, int, int]:
    """OpenAI互換レスポンスから content / reasoning / tool_calls / finish_reason / token数を抽出する。"""
    choices = resp_body.get("choices") or [{}]
    c0 = choices[0] if choices else {}
    msg = c0.get("message") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    if not reasoning and "<think>" in content:
        content, inline_think = _strip_inline_think(content)
        reasoning = inline_think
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


async def eval_single_turn_v05_before(
    base_url: str,
    model_name: str,
    task: Dict[str, Any],
    max_tokens: int,
    reasoning_effort: str,
    smoke_debug: bool = False,
) -> Dict[str, Any]:
    """V05 Before（ツール未接続・単一ターン）を非同期実行する。"""
    msgs = [
        {"role": "system", "content": w07.SYSTEM_PROMPT_BEFORE},
        {"role": "user", "content": task["prompt"]},
    ]
    res = await asyncio.to_thread(
        post_openai_chat,
        base_url, model_name, msgs, None, max_tokens, reasoning_effort, 240,
    )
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
    if smoke_debug:
        print(
            f"  [SMOKE][V05-B] {task['task_id']} | finish={finish_reason} | think={len(reasoning)} "
            f"| ok={scored['is_correct']} | pred={scored['pred_value_str']} | raw={content[:120]!r}",
            flush=True,
        )
    err_note = "finish_reason=length" if (finish_reason == "length" and not json_valid) else ""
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
    mcp_lock: Optional[asyncio.Lock] = None,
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

        res = await asyncio.to_thread(
            post_openai_chat,
            base_url,
            model_name,
            messages,
            (openai_tools if allow_tools else None),
            max_tokens,
            reasoning_effort,
            240,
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
                    if mcp_lock is not None:
                        async with mcp_lock:
                            mcp_res = await asyncio.wait_for(sess.call_tool(fn_name, parsed_args), timeout=30.0)
                    else:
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


async def eval_v06_before(
    base_url: str,
    model_name: str,
    task: Dict[str, Any],
    max_tokens: int,
    reasoning_effort: str,
) -> Dict[str, Any]:
    """V06 Before（ツール未接続・単一ターン）を非同期実行する。"""
    msgs = [
        {"role": "system", "content": w13.SYSTEM_PROMPT_BEFORE},
        {"role": "user", "content": task["prompt"]},
    ]
    res = await asyncio.to_thread(
        post_openai_chat,
        base_url, model_name, msgs, None, max_tokens, reasoning_effort, 240,
    )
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


async def eval_v08_or_v09_task(
    suite: str,
    base_url: str,
    model_name: str,
    task: Dict[str, Any],
    max_tokens: int,
    reasoning_effort: str,
    smoke_debug: bool = False,
) -> Dict[str, Any]:
    """V08 / V09 単一ターン推論を非同期実行する。"""
    sys_prompt = w14.SYSTEM_PROMPT_V08 if suite == "v08" else w14.SYSTEM_PROMPT_V09
    msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": task["prompt"]}]
    res = await asyncio.to_thread(
        post_openai_chat,
        base_url,
        model_name,
        msgs,
        None,
        max_tokens,
        reasoning_effort,
        240,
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


def _resolve_parser_and_effort(args: argparse.Namespace) -> Tuple[str, str, str, str, str, str]:
    known = KNOWN_MODEL_SPECS.get(args.model, {})
    tool_parser = args.tool_parser if args.tool_parser != "__AUTO__" else str(known.get("tool_parser", "hermes"))
    tool_parser_plugin = (
        args.tool_parser_plugin
        if args.tool_parser_plugin != "__AUTO__"
        else str(known.get("tool_parser_plugin", ""))
    )
    reasoning_parser = (
        args.reasoning_parser if args.reasoning_parser != "__AUTO__" else str(known.get("reasoning_parser", ""))
    )
    reasoning_parser_plugin = (
        args.reasoning_parser_plugin
        if args.reasoning_parser_plugin != "__AUTO__"
        else str(known.get("reasoning_parser_plugin", ""))
    )
    reasoning_effort = (
        args.reasoning_effort if args.reasoning_effort != "__AUTO__" else str(known.get("reasoning_effort", ""))
    )
    moe_backend = args.moe_backend if args.moe_backend != "__AUTO__" else str(known.get("moe_backend", ""))
    return tool_parser, tool_parser_plugin, reasoning_parser, reasoning_parser_plugin, reasoning_effort, moe_backend


async def run_all_suites_for_model(args: argparse.Namespace) -> None:
    bench_root = Path(args.bench_root)
    ckpt_dir = bench_root / ("smoke_ckpt" if args.smoke else ".")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = bench_root / "model_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    vllm_ver = detect_vllm_version()
    meta = inspect_and_verify_hf_model(args.model, args.hf_repo, vllm_ver)
    (
        tool_parser,
        tool_parser_plugin_raw,
        reasoning_parser,
        reasoning_parser_plugin_raw,
        reasoning_effort,
        moe_backend,
    ) = _resolve_parser_and_effort(args)

    plugin_root = bench_root / "hf_plugins" / w07.safe_filename(args.hf_repo)
    tool_parser_plugin = ensure_hf_vllm_plugins(args.hf_repo, plugin_root, tool_parser_plugin_raw) if tool_parser else ""
    reasoning_parser_plugin = (
        ensure_hf_vllm_plugins(args.hf_repo, plugin_root, reasoning_parser_plugin_raw) if reasoning_parser else ""
    )

    conc = max(1, int(args.concurrency))
    meta["max_tokens"] = args.max_tokens
    meta["inference_concurrency"] = conc
    meta["tool_parser"] = tool_parser
    meta["tool_parser_plugin"] = tool_parser_plugin_raw if tool_parser else ""
    meta["reasoning_parser"] = reasoning_parser
    meta["reasoning_parser_plugin"] = reasoning_parser_plugin_raw if reasoning_parser else ""
    meta["reasoning_effort"] = reasoning_effort or "default"
    meta["moe_backend"] = moe_backend or "auto"
    safe_name = w07.safe_filename(args.model)

    if reasoning_effort:
        think_req = f"vllm_{reasoning_effort}"
    elif reasoning_parser:
        think_req = f"vllm_{reasoning_parser}"
    else:
        think_req = "vllm_default"
    think_param_mode = think_req

    suites = [s.strip().lower() for s in args.suites.split(",") if s.strip()]
    if args.smoke:
        suites = ["v05_smoke", "v06_smoke", "v08", "v09"] if tool_parser else ["v05_smoke_notool", "v08", "v09"]

    v05_tasks_all = _load_jsonl(bench_root / "v05_tasks.jsonl")
    v06_tasks_all = _load_jsonl(bench_root / "v06_tasks.jsonl")
    v08_tasks_all = _load_jsonl(bench_root / "v08_tasks.jsonl")
    v09_tasks_all = _load_jsonl(bench_root / "v09_tasks.jsonl")

    p = args.ckpt_prefix
    ckpt_v05_r1 = ckpt_dir / ("smoke_v05.jsonl" if args.smoke else f"ckpt_v05_{p}_run1.jsonl")
    ckpt_v05_rep = ckpt_dir / f"ckpt_v05_{p}_rep2_3.jsonl"
    ckpt_v06 = ckpt_dir / ("smoke_v06.jsonl" if args.smoke else f"ckpt_v06_{p}.jsonl")
    ckpt_v08 = ckpt_dir / ("smoke_v08.jsonl" if args.smoke else f"ckpt_v08_{p}.jsonl")
    ckpt_v09 = ckpt_dir / ("smoke_v09.jsonl" if args.smoke else f"ckpt_v09_{p}.jsonl")

    if args.smoke:
        for fp in (ckpt_v05_r1, ckpt_v06, ckpt_v08, ckpt_v09):
            if fp.exists():
                fp.unlink()

    native_ctx = meta.get("native_context_length")
    effective_max_model_len = min(args.ctx_size, int(native_ctx)) if native_ctx else args.ctx_size

    srv = VllmServerManager(
        hf_repo=args.hf_repo,
        served_model_name=args.model,
        port=args.port,
        max_model_len=effective_max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        quantization=args.quantization,
        tool_parser=tool_parser,
        reasoning_parser=reasoning_parser,
        enforce_eager=args.enforce_eager,
        log_path=Path(f"/tmp/vllm_server_{safe_name}.log"),
        tool_parser_plugin=tool_parser_plugin,
        reasoning_parser_plugin=reasoning_parser_plugin,
        moe_backend=moe_backend,
        startup_timeout_sec=args.startup_timeout,
    )

    try:
        srv.start()
        if not args.smoke:
            (meta_dir / f"{safe_name}.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        print(
            f"[VLLM-SERVER READY] {args.model} | offload={srv.gpu_offload_pct}% | ctx={effective_max_model_len} "
            f"| conc={conc} | native_ctx={meta['native_context_length']} | tool_parser={tool_parser} "
            f"| reason_parser={reasoning_parser} | max_tokens={args.max_tokens} | ver={vllm_ver}",
            flush=True,
        )

        async def _run_bounded(
            items: List[Dict[str, Any]],
            worker_coro_fn,
            emit_fn,
            report_step: int,
            label: str,
        ) -> None:
            sem = asyncio.Semaphore(conc)
            ckpt_lock = asyncio.Lock()
            total = len(items)
            completed = 0

            async def _one(item: Dict[str, Any]) -> None:
                nonlocal completed
                async with sem:
                    rec = await worker_coro_fn(item)
                async with ckpt_lock:
                    emit_fn(item, rec)
                    completed += 1
                    if completed % report_step == 0 or completed == total:
                        extra = ""
                        if "v05" in label.lower() and "[after]" in label:
                            extra = f" tc={rec.get('tool_calls_count', 0)}"
                        elif "v06" in label.lower() and "[after]" in label:
                            extra = f" corp={rec.get('corp_tools_count', 0)} mun={rec.get('mun_tools_count', 0)}"
                        print(
                            f"  {label} {completed}/{total} | last={item['task_id']} ok={rec['is_correct']}{extra}",
                            flush=True,
                        )

            await asyncio.gather(*(_one(it) for it in items))

        # --- V05 helper ---
        async def _run_v05_block(
            run_id: int,
            run_before: bool,
            run_after: bool,
            target_ckpt: Path,
            ids_filter: Optional[Tuple[str, ...]] = None,
        ) -> None:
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
                    "quantization_level": meta["quantization_level"],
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

            if todo_b:
                await _run_bounded(
                    todo_b,
                    lambda t: eval_single_turn_v05_before(
                        srv.base_url, args.model, t, args.max_tokens, reasoning_effort, smoke_debug=args.smoke
                    ),
                    lambda t, rec: _emit_v05("before", t, rec),
                    25,
                    f"[V05 r{run_id}][before]",
                )

            if todo_a:
                mcp_lock = asyncio.Lock()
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
                            await _run_bounded(
                                todo_a,
                                lambda t: eval_mcp_after(
                                    "v05", router, openai_tools, srv.base_url, args.model, t,
                                    args.max_tokens, reasoning_effort, mcp_lock=mcp_lock, smoke_debug=args.smoke,
                                ),
                                lambda t, rec: _emit_v05("after", t, rec),
                                25,
                                f"[V05 r{run_id}][after]",
                            )

        # --- V06 helper ---
        async def _run_v06_block(
            run_before: bool,
            run_after: bool,
            ids_filter: Optional[Tuple[str, ...]] = None,
        ) -> None:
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
                    "quantization_level": meta["quantization_level"],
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

            if todo_b:
                await _run_bounded(
                    todo_b,
                    lambda t: eval_v06_before(srv.base_url, args.model, t, args.max_tokens, reasoning_effort),
                    lambda t, rec: _emit_v06("before", t, rec),
                    25,
                    "[V06][before]",
                )

            if todo_a:
                mcp_lock = asyncio.Lock()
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
                                    await _run_bounded(
                                        todo_a,
                                        lambda t: eval_mcp_after(
                                            "v06", router, openai_tools, srv.base_url, args.model, t,
                                            args.max_tokens, reasoning_effort, mcp_lock=mcp_lock, smoke_debug=args.smoke,
                                        ),
                                        lambda t, rec: _emit_v06("after", t, rec),
                                        25,
                                        "[V06][after]",
                                    )

        # --- V08 / V09 helper ---
        async def _run_single_suite(
            suite_name: str,
            tasks_all: List[Dict[str, Any]],
            target_ckpt: Path,
            ids_filter: Optional[Tuple[str, ...]] = None,
        ) -> None:
            tasks = [t for t in tasks_all if (not ids_filter or t["task_id"] in ids_filter)]
            done_ids = set() if args.smoke else _load_done_single(target_ckpt)
            todo = [t for t in tasks if (args.model, t["task_id"]) not in done_ids]
            if not todo:
                print(f"[SKIP][{suite_name.upper()}] {args.model}: 完了済み", flush=True)
                return
            native_ctx = meta["native_context_length"]
            applied_ctx = min(args.ctx_size, int(native_ctx)) if native_ctx else args.ctx_size

            def _emit_single(task: Dict[str, Any], rec: Dict[str, Any]) -> None:
                gpu_snap = w07.query_gpu_telemetry()
                p_chars = len(task["prompt"])
                ctx_risk = bool(native_ctx is not None and (p_chars / 2.2) > int(native_ctx) * 0.9)
                row: Dict[str, Any] = {
                    "benchmark_id": suite_name.upper(),
                    "model_name": args.model,
                    "license_spdx": meta["license_spdx"],
                    "is_self_quantized": False,
                    "model_size_gb": meta["model_size_gb"],
                    "quantization_level": meta["quantization_level"],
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

            await _run_bounded(
                todo,
                lambda t: eval_v08_or_v09_task(
                    suite_name, srv.base_url, args.model, t, args.max_tokens, reasoning_effort, smoke_debug=args.smoke
                ),
                _emit_single,
                40,
                f"[{suite_name.upper()}]",
            )

        # スイート順次実行（反復 Run2 / Run3 の開始前にはサーバーを再起動してキャッシュ消去）
        for s_name in suites:
            if s_name == "v05_smoke":
                await _run_v05_block(1, run_before=False, run_after=True, target_ckpt=ckpt_v05_r1, ids_filter=SMOKE_V05_IDS)
            elif s_name == "v05_smoke_notool":
                await _run_v05_block(1, run_before=True, run_after=True, target_ckpt=ckpt_v05_r1, ids_filter=SMOKE_V05_IDS)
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
                await _run_single_suite("v08", v08_tasks_all, ckpt_v08, ids_filter=(SMOKE_V08_IDS if args.smoke else None))
            elif s_name == "v09":
                await _run_single_suite("v09", v09_tasks_all, ckpt_v09, ids_filter=(SMOKE_V09_IDS if args.smoke else None))
            else:
                raise ValueError(f"未知のスイート名: {s_name}")

        print(f"[DONE ALL SUITES] {args.model} | suites={suites}", flush=True)
    finally:
        srv.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab GPU + vLLM OpenAI互換 6スイート統合ベンチマークワーカー")
    parser.add_argument("--model", required=True, help="正規モデル識別子 (例: hf.co/tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2-AWQ-INT4)")
    parser.add_argument("--hf-repo", required=True, help="Hugging Face リポジトリID (例: tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2-AWQ-INT4)")
    parser.add_argument("--ckpt-prefix", default="swallow", help="チェックポイント名プレフィックス")
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--ctx-size", type=int, default=24576)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--quantization", default="", help="明示量子化方式（空=config.jsonから自動検出）")
    parser.add_argument("--tool-parser", default="__AUTO__", help="ツールパーサ名（空文字列で無効、__AUTO__でKNOWN_MODEL_SPECS既定）")
    parser.add_argument("--tool-parser-plugin", default="__AUTO__", help="ツールパーサプラグインパス（__AUTO__でKNOWN_MODEL_SPECS既定）")
    parser.add_argument("--reasoning-parser", default="__AUTO__", help="推論パーサ名（空文字列で無効、__AUTO__でKNOWN_MODEL_SPECS既定）")
    parser.add_argument("--reasoning-parser-plugin", default="__AUTO__", help="推論パーサプラグインパス（__AUTO__でKNOWN_MODEL_SPECS既定）")
    parser.add_argument("--reasoning-effort", default="__AUTO__", help="reasoning_effort指定（__AUTO__でKNOWN_MODEL_SPECS既定）")
    parser.add_argument("--moe-backend", default="__AUTO__", help="vLLM --moe-backend 指定（__AUTO__でKNOWN_MODEL_SPECS既定）")
    parser.add_argument("--startup-timeout", type=int, default=900, help="vLLMサーバー起動・モデルDL待機タイムアウト秒")
    parser.add_argument("--enforce-eager", action="store_true", help="CUDA Graph を使わず起動する場合に指定")
    parser.add_argument("--concurrency", type=int, default=1, help="vLLM 連続バッチ並列リクエスト数")
    parser.add_argument("--suites", default="v05_ba,v05_rep2,v05_rep3,v06,v08,v09")
    parser.add_argument("--bench-root", default=str(DEFAULT_BENCH_ROOT))
    parser.add_argument("--smoke", action="store_true", help="8推論スモークテストを実行")
    args = parser.parse_args()

    asyncio.run(run_all_suites_for_model(args))


if __name__ == "__main__":
    main()
