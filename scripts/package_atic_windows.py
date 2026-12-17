"""Reproducible Windows pilot packager for the read-only ATIC Desktop GUI."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Sequence

_ROOT = Path(__file__).resolve().parents[1]
_ATIC_SRC = _ROOT / "src" / "mibot" / "atic"
_FORBIDDEN_MT5_TERMS: tuple[str, ...] = (
    "_".join(("order", "send")),
    "_".join(("order", "check")),
)


def _verify_read_only_atic_source(source_dir: Path = _ATIC_SRC) -> None:
    """Abort packaging if any forbidden order-execution primitive exists in ATIC."""
    violations: list[str] = []
    for py_file in sorted(source_dir.glob("*.py")):
        content = py_file.read_text(encoding="utf-8")
        for term in _FORBIDDEN_MT5_TERMS:
            if term in content:
                violations.append(f"{py_file.name}:{term}")
    if violations:
        raise RuntimeError(f"Refusing to package ATIC; forbidden symbols found: {violations}")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_checksums_and_manifest(
    bundle_dir: Path,
    *,
    version: str,
    mode: str,
) -> tuple[Path, Path]:
    files = [
        p
        for p in sorted(bundle_dir.rglob("*"))
        if p.is_file() and p.name not in {"SHA256SUMS.txt", "package_manifest.json"}
    ]
    checksums: dict[str, str] = {}
    sum_lines: list[str] = []
    for file_path in files:
        rel = file_path.relative_to(bundle_dir).as_posix()
        digest = _sha256_file(file_path)
        checksums[rel] = digest
        sum_lines.append(f"{digest}  {rel}")

    sums_path = bundle_dir / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(sum_lines) + "\n", encoding="utf-8")

    manifest_path = bundle_dir / "package_manifest.json"
    manifest = {
        "package_name": "MiBot-ATIC",
        "version": version,
        "mode": mode,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "read_only_verified": True,
        "file_count": len(files),
        "checksums": checksums,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return sums_path, manifest_path


def build_portable_bundle(output_dir: Path, *, version: str = "0.1.0", repo_root: Path = _ROOT) -> Path:
    """Create a reproducible portable Windows launcher bundle with SHA-256 checksums."""
    _verify_read_only_atic_source(repo_root / "src" / "mibot" / "atic")
    bundle_dir = Path(output_dir) / "MiBot-ATIC-Portable"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    (bundle_dir / "Launch-ATIC-GUI.bat").write_text(
        "@echo off\r\n"
        "setlocal\r\n"
        "cd /d \"%~dp0\\..\\..\"\r\n"
        "if exist \".venv\\Scripts\\pythonw.exe\" (\r\n"
        "  start \"\" \".venv\\Scripts\\pythonw.exe\" run_atic_gui.py %*\r\n"
        ") else if exist \".venv\\Scripts\\python.exe\" (\r\n"
        "  \".venv\\Scripts\\python.exe\" run_atic_gui.py %*\r\n"
        ") else (\r\n"
        "  python run_atic_gui.py %*\r\n"
        ")\r\n",
        encoding="utf-8",
    )
    (bundle_dir / "Launch-ATIC-CLI.bat").write_text(
        "@echo off\r\n"
        "setlocal\r\n"
        "cd /d \"%~dp0\\..\\..\"\r\n"
        "if exist \".venv\\Scripts\\python.exe\" (\r\n"
        "  \".venv\\Scripts\\python.exe\" run_atic.py %*\r\n"
        ") else (\r\n"
        "  python run_atic.py %*\r\n"
        ")\r\n",
        encoding="utf-8",
    )
    (bundle_dir / "Launch-ATIC-Pilot-Check.bat").write_text(
        "@echo off\r\n"
        "setlocal\r\n"
        "cd /d \"%~dp0\\..\\..\"\r\n"
        "if exist \".venv\\Scripts\\python.exe\" (\r\n"
        "  \".venv\\Scripts\\python.exe\" run_atic_pilot.py --verify-offline-sync --check-readiness %*\r\n"
        ") else (\r\n"
        "  python run_atic_pilot.py --verify-offline-sync --check-readiness %*\r\n"
        ")\r\n"
        "pause\r\n",
        encoding="utf-8",
    )

    for src_name, dest_name in (
        ("docs/ATIC_USER_GUIDE.md", "ATIC_USER_GUIDE.md"),
        ("trade_journal_template.csv", "trade_journal_template.csv"),
        (".env.example", ".env.example"),
    ):
        src_path = repo_root / src_name
        if src_path.is_file():
            shutil.copy2(src_path, bundle_dir / dest_name)

    (bundle_dir / "README_PILOT.txt").write_text(
        f"MiBot ATIC Portable Pilot Bundle v{version}\n"
        "==========================================\n\n"
        "READ-ONLY GUARANTEE:\n"
        "  ATIC observes MetaTrader 5 history and CSV journals strictly read-only.\n"
        "  It cannot place, modify, or close any trades.\n\n"
        "QUICK START (Windows):\n"
        "  1. Launch 'Launch-ATIC-GUI.bat' to open the 5-tab Desktop GUI.\n"
        "  2. Enable 'Local MT5 & CSV Collection' under Privacy, Consent & Sync.\n"
        "  3. Remote sharing scopes stay OFF (revoked) unless you explicitly opt in.\n"
        "  4. Verify pilot health anytime with 'Launch-ATIC-Pilot-Check.bat'.\n\n"
        "REVOCATION & DATA ERASURE:\n"
        "  Run: Launch-ATIC-CLI.bat revoke --wipe-local --remote\n",
        encoding="utf-8",
    )

    _write_checksums_and_manifest(bundle_dir, version=version, mode="portable")
    return bundle_dir


def build_pyinstaller_bundle(output_dir: Path, *, version: str = "0.1.0", repo_root: Path = _ROOT) -> Path:
    """Build a standalone Windows executable bundle via PyInstaller and write SHA-256 sums."""
    _verify_read_only_atic_source(repo_root / "src" / "mibot" / "atic")
    if importlib.util.find_spec("PyInstaller") is None:
        raise RuntimeError(
            "PyInstaller is not installed. Install it with: pip install -e \".[packaging]\""
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_path = repo_root / "packaging" / "atic_windows.spec"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--distpath",
        str(out_dir),
        str(spec_path),
    ]
    subprocess.run(cmd, check=True, cwd=str(repo_root))

    bundle_dir = out_dir / "MiBot-ATIC"
    exe_path = bundle_dir / "MiBot-ATIC.exe"
    if not exe_path.is_file():
        raise RuntimeError(f"Expected packaged executable missing: {exe_path}")

    _write_checksums_and_manifest(bundle_dir, version=version, mode="pyinstaller")
    return bundle_dir


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ATIC Windows packaging."""
    parser = argparse.ArgumentParser(
        prog="package_atic_windows.py",
        description="Build reproducible Windows portable or PyInstaller pilot bundles for ATIC.",
    )
    parser.add_argument("--mode", choices=("portable", "pyinstaller"), default="portable")
    parser.add_argument("--output-dir", type=Path, default=Path("dist"))
    parser.add_argument("--version", type=str, default="0.1.0")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run ATIC Windows packager CLI."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        if args.mode == "portable":
            out = build_portable_bundle(args.output_dir, version=args.version)
        else:
            out = build_pyinstaller_bundle(args.output_dir, version=args.version)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Packaged ATIC ({args.mode}) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
