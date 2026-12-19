"""Tests for Invite-Code registration, frozen app paths, cloud env config, and deployment artifacts."""

from __future__ import annotations

import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import types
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
from mibot.atic_server import CentralIngestionStore, create_atic_app
from mibot.atic_server.app import build_server_parser
from mibot.atic_server.store import is_postgres_url, normalize_postgres_url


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
                "ATIC_DATABASE_URL": "postgresql://user:pass@aws-0.pooler.supabase.com:6543/postgres",
                "DATABASE_URL": "postgresql://fallback:pass@host:5432/db",
            },
            clear=False,
        ):
            args = build_server_parser().parse_args([])
            self.assertEqual(args.host, "0.0.0.0")
            self.assertEqual(args.port, 9123)
            self.assertEqual(args.db_path, Path("/var/data/atic/central_ingestion.db"))
            self.assertEqual(
                args.database_url,
                "postgresql://user:pass@aws-0.pooler.supabase.com:6543/postgres",
            )

        with patch.dict(
            os.environ,
            {"DATABASE_URL": "postgres://fallback:pass@host:5432/db"},
            clear=True,
        ):
            args = build_server_parser().parse_args([])
            self.assertEqual(args.database_url, "postgres://fallback:pass@host:5432/db")

            override = build_server_parser().parse_args(
                ["--database-url", "postgresql://localhost:5432/override"]
            )
            self.assertEqual(override.database_url, "postgresql://localhost:5432/override")

    def test_postgres_url_helpers(self) -> None:
        self.assertTrue(is_postgres_url("postgresql://user:pass@db.example.com:5432/app"))
        self.assertTrue(is_postgres_url("postgres://user:pass@db.example.com:6543/app"))
        self.assertTrue(is_postgres_url("POSTGRESQL://user:pass@localhost:5432/app"))
        self.assertFalse(is_postgres_url("sqlite:///tmp/test.db"))
        self.assertFalse(is_postgres_url(""))
        self.assertFalse(is_postgres_url(None))

        self.assertEqual(
            normalize_postgres_url("postgres://u:p@aws-0.pooler.supabase.com:6543/postgres"),
            "postgresql://u:p@aws-0.pooler.supabase.com:6543/postgres?sslmode=require",
        )
        self.assertEqual(
            normalize_postgres_url(
                "postgresql://u:p@aws-0.pooler.supabase.com:6543/postgres?sslmode=verify-full"
            ),
            "postgresql://u:p@aws-0.pooler.supabase.com:6543/postgres?sslmode=verify-full",
        )
        self.assertEqual(
            normalize_postgres_url("postgres://u:p@localhost:5432/postgres"),
            "postgresql://u:p@localhost:5432/postgres",
        )

    def test_postgres_store_operations_pooler_flag_and_reconnect_retry(self) -> None:
        shared_sqlite = sqlite3.connect(":memory:", check_same_thread=False)
        shared_sqlite.row_factory = sqlite3.Row
        connect_calls: list[dict[str, object]] = []
        drop_next = {"armed": False}

        class _FakeOperationalError(Exception):
            pass

        class _FakeInterfaceError(Exception):
            pass

        class _FakeCursor:
            def __init__(self, inner: sqlite3.Cursor) -> None:
                self._inner = inner
                self.rowcount = inner.rowcount

            def fetchone(self) -> dict[str, object] | None:
                row = self._inner.fetchone()
                return dict(row) if row is not None else None

            def fetchall(self) -> list[dict[str, object]]:
                return [dict(r) for r in self._inner.fetchall()]

            def close(self) -> None:
                self._inner.close()

        class _FakeConn:
            def __init__(self) -> None:
                self.closed = False

            def execute(self, sql: str, params: tuple[object, ...] | None = None) -> _FakeCursor:
                if drop_next["armed"]:
                    drop_next["armed"] = False
                    self.closed = True
                    raise _FakeOperationalError("simulated connection drop")
                adapted = sql.replace("BIGSERIAL PRIMARY KEY", "INTEGER PRIMARY KEY AUTOINCREMENT")
                adapted = adapted.replace("%s", "?")
                cur = shared_sqlite.execute(adapted, params or ())
                return _FakeCursor(cur)

            def commit(self) -> None:
                shared_sqlite.commit()

            def rollback(self) -> None:
                shared_sqlite.rollback()

            def close(self) -> None:
                self.closed = True

        fake_psycopg = types.ModuleType("psycopg")
        fake_psycopg.OperationalError = _FakeOperationalError
        fake_psycopg.InterfaceError = _FakeInterfaceError

        def _fake_connect(dsn: str, **kwargs: object) -> _FakeConn:
            connect_calls.append({"dsn": dsn, **kwargs})
            return _FakeConn()

        fake_psycopg.connect = _fake_connect

        fake_rows = types.ModuleType("psycopg.rows")
        fake_rows.dict_row = object()
        fake_psycopg.rows = fake_rows

        with patch.dict(
            sys.modules,
            {"psycopg": fake_psycopg, "psycopg.rows": fake_rows},
            clear=False,
        ):
            store = CentralIngestionStore(
                database_url="postgres://u:p@aws-0.pooler.supabase.com:6543/postgres"
            )
            try:
                self.assertEqual(store.backend, "postgres")
                self.assertEqual(len(connect_calls), 1)
                self.assertIsNone(connect_calls[0]["prepare_threshold"])
                self.assertIn("sslmode=require", str(connect_calls[0]["dsn"]))

                store.register_agent(agent_id="ag_pg1", trader_id="tr_pg1", api_key_hash="hash_pg1")
                agent = store.get_agent_by_key_hash("hash_pg1")
                self.assertIsNotNone(agent)
                self.assertEqual(agent["agent_id"], "ag_pg1")

                store.update_heartbeat("ag_pg1", queue_pending=3)
                store.set_consent(
                    trader_id="tr_pg1",
                    scope="shared_training",
                    status="granted",
                    policy_version="v1",
                )
                self.assertEqual(
                    store.get_consent(trader_id="tr_pg1", scope="shared_training"),
                    "granted",
                )
                self.assertEqual(
                    store.get_all_consents("tr_pg1"),
                    {"shared_training": "granted"},
                )

                self.assertTrue(
                    store.insert_record(
                        trader_id="tr_pg1",
                        record_id="rec_001",
                        record_type="journal",
                        source_type="journal",
                        idempotency_key="idem_1",
                        payload={"symbol": "EURUSD", "profit": 25.0},
                    )
                )
                self.assertFalse(
                    store.insert_record(
                        trader_id="tr_pg1",
                        record_id="rec_001",
                        record_type="journal",
                        source_type="journal",
                        idempotency_key="idem_1",
                        payload={"symbol": "EURUSD", "profit": 25.0},
                    )
                )

                self.assertEqual(len(store.fetch_trader_records("tr_pg1")), 1)
                self.assertEqual(len(store.fetch_all_consented_records()), 1)

                store.write_audit(
                    actor="ag_pg1",
                    action="ingest_journal",
                    trader_id="tr_pg1",
                    details={"accepted": 1},
                )

                drop_next["armed"] = True
                stats = store.stats()
                self.assertEqual(len(connect_calls), 2)
                self.assertEqual(stats["active_traders"], 1)
                self.assertEqual(stats["by_source"], {"journal": 1})
                self.assertEqual(stats["by_record_type"], {"journal": 1})

                deleted = store.delete_trader_records("tr_pg1")
                self.assertEqual(deleted, 1)
                self.assertEqual(store.fetch_trader_records("tr_pg1"), [])
            finally:
                store.close()
                shared_sqlite.close()

    def test_health_endpoint_reports_sqlite_storage(self) -> None:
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
                resp = None
                for _ in range(50):
                    try:
                        resp = requests.get(f"{base_url}/health", timeout=0.5)
                        if resp.status_code == 200:
                            break
                    except requests.RequestException:
                        time.sleep(0.05)
                self.assertIsNotNone(resp)
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(
                    resp.json(),
                    {"status": "ok", "service": "atic_ingestion", "storage": "sqlite"},
                )
            finally:
                server.should_exit = True
                thread.join(timeout=5.0)
                app.state.store.close()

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
            "        if fullname.split('.')[0] in {'sklearn', 'lightgbm', 'MetaTrader5', 'psycopg'}:\n"
            "            raise ModuleNotFoundError(f'Blocked {fullname}')\n"
            "        return None\n"
            "sys.meta_path.insert(0, _BlockML())\n"
            "import mibot.atic\n"
            "from mibot.atic_server.app import create_atic_app\n"
            "import mibot.atic_server.dataset_prep\n"
            "import tempfile\n"
            "from pathlib import Path\n"
            "with tempfile.TemporaryDirectory() as tmp:\n"
            "    app = create_atic_app(db_path=Path(tmp) / 'central.db')\n"
            "    assert app.state.store.backend == 'sqlite'\n"
            "    app.state.store.close()\n"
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
