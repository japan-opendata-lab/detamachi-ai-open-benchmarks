"""
デタマチ AIオープンベンチマーク V01〜V04 ワンコマンド再現ランナー。

実行順序:
  00_verify_oss_models.py -> 01_build_v01_factuality_test.py ->
  02_build_v02_dirty_jp_test.py -> 03_run_v03_data_quality_ml.py ->
  04_run_oss_llm_eval.py -> 05_audit_and_summarize.py
"""

import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
PIPELINE = [
    "00_verify_oss_models.py",
    "01_build_v01_factuality_test.py",
    "02_build_v02_dirty_jp_test.py",
    "03_run_v03_data_quality_ml.py",
    "04_run_oss_llm_eval.py",
    "05_audit_and_summarize.py",
]


def main() -> None:
    for script in PIPELINE:
        path = SCRIPTS_DIR / script
        print(f"=== Running {script} ===", flush=True)
        res = subprocess.run([sys.executable, str(path)], check=False)
        if res.returncode != 0:
            print(f"[ERROR] {script} exited with code {res.returncode}", file=sys.stderr)
            sys.exit(res.returncode)
    print("[OK] Full AI Open Benchmarks pipeline completed and audited.")


if __name__ == "__main__":
    main()
