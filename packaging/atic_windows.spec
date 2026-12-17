# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for packaging the read-only ATIC Windows Desktop GUI."""

from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent

a = Analysis(
    [str(ROOT / "run_atic_gui.py")],
    pathex=[str(ROOT / "src")],
    binaries=[],
    datas=[
        (str(ROOT / "docs" / "ATIC_USER_GUIDE.md"), "docs"),
        (str(ROOT / "trade_journal_template.csv"), "."),
    ],
    hiddenimports=[
        "mibot.atic.gui",
        "mibot.atic.mt5_collector",
        "mibot.atic.reconciler",
        "mibot.atic.importers",
        "mibot.atic.sync",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "lightgbm",
        "mlflow",
        "streamlit",
        "pytest",
        "fastapi",
        "uvicorn",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="MiBot-ATIC",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="MiBot-ATIC",
)
