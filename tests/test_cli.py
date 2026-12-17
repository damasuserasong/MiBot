"""Integration smoke tests for root collect_data.py CLI."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


class CLITests(unittest.TestCase):
    def test_collect_data_dry_run(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "collect_data.py"), "--dry-run"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for token in ("EURUSD", "GBPUSD", "USDJPY", "H1", "D1"):
            self.assertIn(token, proc.stdout)

    def test_collect_data_validate_file(self) -> None:
        valid_df = pd.DataFrame(
            [
                {
                    "timestamp_utc": "2026-12-14T00:00:00Z",
                    "symbol": "EURUSD",
                    "asset_class": "forex",
                    "timeframe": "H1",
                    "source": "mt5",
                    "open": 1.0800,
                    "high": 1.0820,
                    "low": 1.0790,
                    "close": 1.0810,
                    "volume": 500.0,
                    "spread": 6.0,
                }
            ]
        )
        invalid_df = valid_df.copy()
        invalid_df.loc[0, "high"] = 1.0700

        with tempfile.TemporaryDirectory() as tmpdir:
            valid_path = Path(tmpdir) / "valid.csv"
            invalid_path = Path(tmpdir) / "invalid.csv"
            valid_df.to_csv(valid_path, index=False)
            invalid_df.to_csv(invalid_path, index=False)

            ok_proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "collect_data.py"),
                    "--validate-file",
                    str(valid_path),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok_proc.returncode, 0, msg=ok_proc.stderr)
            self.assertIn("[VALID]", ok_proc.stdout)

            bad_proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "collect_data.py"),
                    "--validate-file",
                    str(invalid_path),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad_proc.returncode, 0)
            self.assertIn("[INVALID]", bad_proc.stdout)


if __name__ == "__main__":
    unittest.main()
