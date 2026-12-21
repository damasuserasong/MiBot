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


def build_portable_bundle(output_dir: Path, *, version: str = "0.2.0", repo_root: Path = _ROOT) -> Path:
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


def build_pyinstaller_bundle(output_dir: Path, *, version: str = "0.2.0", repo_root: Path = _ROOT) -> Path:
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


def _find_inno_setup_compiler() -> Path | None:
    """Locate Inno Setup 6 compiler (ISCC.exe) if installed on Windows."""
    on_path = shutil.which("ISCC") or shutil.which("ISCC.exe")
    if on_path:
        return Path(on_path)
    candidates = (
        Path(r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"),
        Path(r"C:\Program Files\Inno Setup 6\ISCC.exe"),
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def build_inno_installer(
    output_dir: Path,
    *,
    version: str = "0.2.0",
    repo_root: Path = _ROOT,
) -> Path:
    """Compile dist/MiBot-ATIC into a per-user Windows Setup.exe using Inno Setup 6."""
    iscc = _find_inno_setup_compiler()
    if iscc is None:
        raise RuntimeError(
            "Inno Setup 6 compiler (ISCC.exe) not found. Install Inno Setup 6 or omit --build-installer."
        )
    iss_path = repo_root / "packaging" / "atic_installer.iss"
    if not iss_path.is_file():
        raise FileNotFoundError(f"Missing Inno Setup script: {iss_path}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(iscc),
        f"/DAppVersion={version}",
        f"/O{out_dir.resolve()}",
        str(iss_path),
    ]
    subprocess.run(cmd, check=True, cwd=str(repo_root))

    setup_exe = out_dir / f"MiBot-ATIC-Setup-{version}.exe"
    if not setup_exe.is_file():
        raise RuntimeError(f"Expected Inno Setup installer missing: {setup_exe}")
    digest = _sha256_file(setup_exe)
    (out_dir / f"MiBot-ATIC-Setup-{version}.exe.sha256").write_text(
        f"{digest}  {setup_exe.name}\n",
        encoding="utf-8",
    )
    return setup_exe


def build_release_zip(
    bundle_dir: Path,
    output_dir: Path,
    *,
    version: str = "0.2.0",
) -> Path:
    """Archive a built ATIC bundle into a release-ready win64 ZIP with SHA-256 checksum."""
    import zipfile

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"MiBot-ATIC-{version}-win64.zip"
    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(Path(bundle_dir).rglob("*")):
            if file_path.is_file():
                arcname = Path(bundle_dir).name / file_path.relative_to(bundle_dir)
                zf.write(file_path, arcname=arcname.as_posix())

    digest = _sha256_file(zip_path)
    (out_dir / f"MiBot-ATIC-{version}-win64.zip.sha256").write_text(
        f"{digest}  {zip_path.name}\n",
        encoding="utf-8",
    )
    return zip_path


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ATIC Windows packaging."""
    parser = argparse.ArgumentParser(
        prog="package_atic_windows.py",
        description="Build reproducible Windows portable or PyInstaller pilot bundles for ATIC.",
    )
    parser.add_argument("--mode", choices=("portable", "pyinstaller"), default="portable")
    parser.add_argument("--output-dir", type=Path, default=Path("dist"))
    parser.add_argument("--version", type=str, default="0.2.0")
    parser.add_argument(
        "--build-installer",
        action="store_true",
        help="With --mode pyinstaller, also compile a Windows Setup.exe via Inno Setup 6.",
    )
    parser.add_argument(
        "--zip",
        action="store_true",
        help="Also archive the packaged bundle into MiBot-ATIC-<version>-win64.zip + .sha256.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run ATIC Windows packager CLI."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        if args.mode == "portable":
            if args.build_installer:
                raise ValueError("--build-installer requires --mode pyinstaller.")
            out = build_portable_bundle(args.output_dir, version=args.version)
        else:
            out = build_pyinstaller_bundle(args.output_dir, version=args.version)
            if args.build_installer:
                installer_path = build_inno_installer(args.output_dir, version=args.version)
                print(f"Built Windows installer -> {installer_path}")
        if args.zip:
            zip_path = build_release_zip(out, args.output_dir, version=args.version)
            print(f"Created release archive -> {zip_path}")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Packaged ATIC ({args.mode}) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
