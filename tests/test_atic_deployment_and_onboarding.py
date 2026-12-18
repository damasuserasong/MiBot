"""Tests for Invite-Code registration, frozen app paths, cloud env config, and deployment artifacts."""

from __future__ import annotations

import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

_ROOT_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = _ROOT_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import requests
import uvicorn

from mibot.atic import ATICGuiController, ConsentScope, default_atic_data_dir
from mibot.atic.cli import main as atic_cli_main
from mibot.atic_server import create_atic_app
from mibot.atic_server.app import build_server_parser


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class ATICDeploymentAndOnboardingTests(unittest.TestCase):
    def test_invite_code_registration_and_sync_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            app = create_atic_app(
                db_path=tmp_dir / "central.db",
                admin_registration_key="pilot-invite-secret",
            )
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

                ctrl = ATICGuiController(tmp_dir / "local_gui")
                try:
                    # 1. Wrong invite code -> 401 HTTPError and api_key remains empty
                    with self.assertRaises(requests.HTTPError) as ctx:
                        ctrl.register_with_invite_code(base_url, "wrong-invite")
                    self.assertEqual(ctx.exception.response.status_code, 401)
                    self.assertFalse(ctrl.get_snapshot()["has_api_key"])

                    # 2. Correct invite code -> issues & persists api_key without logging secrets
                    reg = ctrl.register_with_invite_code(base_url, "pilot-invite-secret")
                    issued_key = str(reg["api_key"])
                    self.assertTrue(issued_key.startswith("atic_"))
                    snap = ctrl.get_snapshot()
                    self.assertTrue(snap["has_api_key"])
                    self.assertEqual(snap["server_url"], base_url)

                    log_messages = "\n".join(str(row["message"]) for row in snap["recent_logs"])
                    self.assertNotIn(issued_key, log_messages)
                    self.assertNotIn("pilot-invite-secret", log_messages)

                    # 3. Grant local + shared consent, import journal CSV, and sync cleanly
                    ctrl.set_consent(ConsentScope.LOCAL_COLLECTION, True)
                    ctrl.set_consent(ConsentScope.SHARED_TRAINING, True, sync_server=True)
                    ctrl.set_consent(ConsentScope.JOURNAL_SHARING, True, sync_server=True)

                    jcsv = tmp_dir / "journal.csv"
                    jcsv.write_text(
                        "symbol,direction,entry_time,entry_price,exit_time,exit_price,profit\n"
                        "EURUSD,long,2026-12-10T09:00:00Z,1.1000,2026-12-10T12:00:00Z,1.1040,40.0\n",
                        encoding="utf-8",
                    )
                    imp = ctrl.import_csv(jcsv, mode="journal")
                    self.assertEqual(imp["queued_for_sync"], 1)

                    sync_res = ctrl.sync_now()
                    self.assertEqual(sync_res["records_acked"], 1)
                    self.assertEqual(sync_res["records_failed"], 0)
                finally:
                    ctrl.close()

                # 4. Also verify CLI `setup --server ... --invite-code ... --grant-local`
                cli_dir = tmp_dir / "local_cli"
                rc = atic_cli_main(
                    [
                        "--atic-dir",
                        str(cli_dir),
                        "setup",
                        "--server",
                        base_url,
                        "--invite-code",
                        "pilot-invite-secret",
                        "--grant-local",
                    ]
                )
                self.assertEqual(rc, 0)
                cfg_text = (cli_dir / "atic_config.json").read_text(encoding="utf-8")
                self.assertIn("atic_", cfg_text)
                self.assertNotIn("pilot-invite-secret", cfg_text)
            finally:
                server.should_exit = True
                thread.join(timeout=5.0)
                app.state.store.close()

    def test_default_atic_data_dir_unfrozen_vs_frozen(self) -> None:
        with patch.object(sys, "frozen", False, create=True):
            self.assertEqual(default_atic_data_dir(), Path("data/atic"))

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(sys, "frozen", True, create=True), patch.dict(
                os.environ, {"LOCALAPPDATA": tmp}, clear=False
            ):
                resolved = default_atic_data_dir()
                self.assertEqual(resolved, Path(tmp) / "MiBot-ATIC" / "data")

    def test_cloud_server_parser_honors_env_defaults(self) -> None:
        with patch.dict(
            os.environ,
            {
                "ATIC_HOST": "0.0.0.0",
                "PORT": "9123",
                "ATIC_DB_PATH": "/var/data/atic/central_ingestion.db",
            },
            clear=False,
        ):
            args = build_server_parser().parse_args([])
            self.assertEqual(args.host, "0.0.0.0")
            self.assertEqual(args.port, 9123)
            self.assertEqual(args.db_path, Path("/var/data/atic/central_ingestion.db"))

    def test_deployment_and_installer_artifacts_present_and_valid(self) -> None:
        dockerfile = (_ROOT_DIR / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("USER atic", dockerfile)
        self.assertIn("HEALTHCHECK", dockerfile)
        self.assertIn("run_atic_server.py", dockerfile)

        dockerignore = (_ROOT_DIR / ".dockerignore").read_text(encoding="utf-8")
        self.assertIn(".env", dockerignore)
        self.assertIn("*.db", dockerignore)

        render_yaml = (_ROOT_DIR / "render.yaml").read_text(encoding="utf-8")
        self.assertIn("healthCheckPath: /health", render_yaml)
        self.assertIn("ATIC_ADMIN_REGISTRATION_KEY", render_yaml)

        railway_toml = (_ROOT_DIR / "railway.toml").read_text(encoding="utf-8")
        self.assertIn('healthcheckPath = "/health"', railway_toml)

        iss_text = (_ROOT_DIR / "packaging" / "atic_installer.iss").read_text(encoding="utf-8")
        self.assertIn("PrivilegesRequired=lowest", iss_text)
        self.assertIn("MiBot-ATIC.exe", iss_text)

        self.assertTrue((_ROOT_DIR / "docs" / "DEPLOYMENT.md").is_file())

    def test_atic_and_server_import_without_sklearn(self) -> None:
        script = (
            "import sys\n"
            "class _BlockML:\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        if fullname.split('.')[0] in {'sklearn', 'lightgbm', 'MetaTrader5'}:\n"
            "            raise ModuleNotFoundError(f'Blocked {fullname}')\n"
            "        return None\n"
            "sys.meta_path.insert(0, _BlockML())\n"
            "import mibot.atic\n"
            "from mibot.atic_server.app import create_atic_app\n"
            "import mibot.atic_server.dataset_prep\n"
            "print('OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(_ROOT_DIR),
            env={**os.environ, "PYTHONPATH": str(_SRC_DIR)},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertIn("OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
