"""Root entry point for the central ATIC FastAPI ingestion server & Parquet exporter."""

from __future__ import annotations

import sys
from pathlib import Path


def _bootstrap_src_path() -> None:
    src_dir = Path(__file__).resolve().parent / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


if __name__ == "__main__":
    _bootstrap_src_path()
    from mibot.atic_server.app import run_server

    sys.exit(run_server())
