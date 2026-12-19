"""Tests for the static MiBot & ATIC web portal, FastAPI root status page, CORS, and release zip."""

from __future__ import annotations

import hashlib
from html.parser import HTMLParser
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import unittest
import zipfile

_ROOT_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = _ROOT_DIR / "src"
_SCRIPTS_DIR = _ROOT_DIR / "scripts"
for _p in (_SRC_DIR, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import requests
import uvicorn

from mibot.atic_server import create_atic_app
import package_atic_windows


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _LocalRefParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.refs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if name in {"href", "src"} and value:
                self.refs.append(value)


class PortalAndApiRootTests(unittest.TestCase):
    def test_api_root_html_and_readonly_cors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_atic_app(db_path=Path(tmp) / "central.db")
            port = _find_free_port()
            server = uvicorn.Server(
                uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
            )
            thread = threading.Thread(target=server.run, daemon=True)
            thread.start()
            base_url = f"http://127.0.0.1:{port}"
            try:
                for _ in range(50):
                    try:
                        if requests.get(f"{base_url}/health", timeout=0.5).status_code == 200:
                            break
                    except requests.RequestException:
                        time.sleep(0.05)

                root_resp = requests.get(f"{base_url}/", timeout=3.0)
                self.assertEqual(root_resp.status_code, 200)
                self.assertIn("text/html", root_resp.headers.get("content-type", ""))
                self.assertIn("MiBot ATIC Ingestion API", root_resp.text)
                self.assertIn('href="/docs"', root_resp.text)
                self.assertIn('href="/health"', root_resp.text)

                origin = "https://mibot-portal.onrender.com"
                health_resp = requests.get(f"{base_url}/health", headers={"Origin": origin}, timeout=3.0)
                self.assertEqual(health_resp.status_code, 200)
                self.assertEqual(health_resp.headers.get("access-control-allow-origin"), "*")

                stats_resp = requests.get(f"{base_url}/v1/stats", headers={"Origin": origin}, timeout=3.0)
                self.assertEqual(stats_resp.status_code, 200)
                self.assertEqual(stats_resp.headers.get("access-control-allow-origin"), "*")
            finally:
                server.should_exit = True
                thread.join(timeout=5.0)
                app.state.store.close()

    def test_static_portal_assets_links_tokens_and_voice(self) -> None:
        site_dir = _ROOT_DIR / "site"
        required_files = (
            "index.html",
            "download.html",
            "docs.html",
            "brand-tokens.css",
            "styles.css",
            "app.js",
            "assets/logos/mibot-horizontal-on-dark.png",
            "assets/logos/atic-horizontal-on-dark.png",
        )
        for rel in required_files:
            self.assertTrue((site_dir / rel).is_file(), msg=f"Missing portal file: {rel}")

        tokens = (site_dir / "brand-tokens.css").read_text(encoding="utf-8")
        for hex_code in ("#133A29", "#1D5940", "#4FB88A", "#B8E3CE"):
            self.assertIn(hex_code, tokens)

        banned_phrases = (
            "guaranteed profit",
            "100% accurate",
            "risk-free trading",
            "passive income",
            "profit machine",
            "beat the market",
        )
        for html_name in ("index.html", "download.html", "docs.html"):
            html_path = site_dir / html_name
            content = html_path.read_text(encoding="utf-8")
            low = content.lower()
            for phrase in banned_phrases:
                self.assertNotIn(phrase, low, msg=f"Banned phrase {phrase!r} in {html_name}")

            parser = _LocalRefParser()
            parser.feed(content)
            for ref in parser.refs:
                if ref.startswith(("http://", "https://", "#", "mailto:")):
                    continue
                target_rel = ref.split("#", 1)[0].split("?", 1)[0]
                if not target_rel:
                    continue
                self.assertTrue(
                    (site_dir / target_rel).is_file(),
                    msg=f"Broken local reference {ref!r} in {html_name}",
                )

        download_html = (site_dir / "download.html").read_text(encoding="utf-8")
        self.assertIn(
            "https://github.com/damasuserasong/MiBot/releases/latest/download/MiBot-ATIC-0.1.0-win64.zip",
            download_html,
        )
        self.assertIn(
            "https://github.com/damasuserasong/MiBot/releases/latest/download/MiBot-ATIC-0.1.0-win64.zip.sha256",
            download_html,
        )

    def test_release_zip_packaging_and_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "dist"
            rc = package_atic_windows.main(
                ["--mode", "portable", "--zip", "--output-dir", str(out_dir), "--version", "0.1.0"]
            )
            self.assertEqual(rc, 0)

            zip_path = out_dir / "MiBot-ATIC-0.1.0-win64.zip"
            sha_path = out_dir / "MiBot-ATIC-0.1.0-win64.zip.sha256"
            self.assertTrue(zip_path.is_file())
            self.assertTrue(sha_path.is_file())

            with zipfile.ZipFile(zip_path, "r") as zf:
                names = zf.namelist()
                self.assertTrue(any(n.endswith("Launch-ATIC-GUI.bat") for n in names))
                self.assertTrue(any(n.endswith("SHA256SUMS.txt") for n in names))

            actual_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
            self.assertIn(actual_sha, sha_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
