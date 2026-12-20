"""Tests for ATIC Knowledge & Research ingestion (YouTube, web articles, docs, hybrid LLM, sync)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import pandas as pd
import requests
import uvicorn

from mibot.atic import (
    ATICDatabase,
    ATICGuiController,
    ATICIdentityConfig,
    ConsentManager,
    ConsentScope,
    KnowledgeFetchError,
    SourceType,
    SyncClient,
    audit_content_credibility,
    extract_youtube_video_id,
    ingest_knowledge_file,
    ingest_knowledge_text,
    ingest_knowledge_url,
)
from mibot.atic.cli import main as atic_cli_main
from mibot.atic.gui import ATICDesktopApp
from mibot.atic_server import CentralIngestionService, CentralIngestionStore, create_atic_app
from mibot.atic_server.dataset_prep import reconstruct_journal_from_snapshot


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _FakeHTTPResponse:
    def __init__(self, status_code: int, text: str = "", json_data: dict | None = None, headers: dict | None = None) -> None:
        self.status_code = status_code
        self.text = text
        self._json = json_data
        self.headers = headers or {"content-type": "text/html; charset=utf-8"}

    def json(self) -> dict:
        if self._json is None:
            raise ValueError("No JSON payload")
        return self._json


class _FakeHTTPSession:
    def __init__(self, get_routes: dict[str, _FakeHTTPResponse] | None = None, post_routes: dict[str, _FakeHTTPResponse] | None = None) -> None:
        self.get_routes = get_routes or {}
        self.post_routes = post_routes or {}
        self.posted: list[tuple[str, dict]] = []

    def get(self, url: str, **_kwargs: object) -> _FakeHTTPResponse:
        for prefix, resp in self.get_routes.items():
            if url.startswith(prefix):
                return resp
        return _FakeHTTPResponse(404, text="not found")

    def post(self, url: str, json: dict | None = None, **_kwargs: object) -> _FakeHTTPResponse:
        self.posted.append((url, json or {}))
        for prefix, resp in self.post_routes.items():
            if url.startswith(prefix):
                return resp
        return _FakeHTTPResponse(500, text="server error")


class ATICKnowledgeTests(unittest.TestCase):
    def test_extract_youtube_video_id_all_formats(self) -> None:
        vid = "dQw4w9WgXcQ"
        cases = (
            f"https://www.youtube.com/watch?v={vid}&t=30s",
            f"https://youtu.be/{vid}?si=abc",
            f"https://www.youtube.com/shorts/{vid}",
            f"https://www.youtube.com/live/{vid}",
            f"https://www.youtube.com/embed/{vid}",
            vid,
        )
        for url in cases:
            self.assertEqual(extract_youtube_video_id(url), vid, msg=f"Failed for {url}")
        self.assertIsNone(extract_youtube_video_id("https://example.com/blog/forex"))
        self.assertIsNone(extract_youtube_video_id(""))

    def test_credibility_auditor_flags_hype_vs_rigor(self) -> None:
        hype_text = (
            "Guaranteed profit strategy! 100% win rate forex robot. "
            "Never use a stop loss and use martingale double down after a loss."
        )
        hype_score, hype_flags = audit_content_credibility(hype_text)
        self.assertLess(hype_score, 20.0)
        for expected in (
            "guaranteed_profit_claim",
            "martingale_or_grid_risk",
            "no_stop_loss_advice",
            "missing_execution_costs",
        ):
            self.assertIn(expected, hype_flags)

        rigor_text = (
            "EURUSD H4 London session liquidity sweep strategy. "
            "Always place a hard stop loss risking 1% per trade and check spread and slippage. "
            "Validate with walk-forward out-of-sample testing and monitor max drawdown and ATR regime."
        )
        rigor_score, rigor_flags = audit_content_credibility(rigor_text)
        self.assertGreaterEqual(rigor_score, 90.0)
        self.assertEqual(rigor_flags, [])

    def test_youtube_and_web_article_ingestion_mocked(self) -> None:
        vid = "abcDEF12345"
        caption_xml = (
            '<?xml version="1.0" encoding="utf-8" ?>'
            "<transcript>"
            '<text start="12.5" dur="4">EURUSD H1 London session setup during strong uptrend.</text>'
            '<text start="65.0" dur="4">Wait for a liquidity sweep and avoid FOMO entry or revenge trading.</text>'
            '<text start="125.0" dur="4">Place stop loss below structure, risk 1%, account for spread and slippage.</text>'
            "</transcript>"
        )
        yt_html = (
            '<html><script>var yt = {"captionTracks":[{"baseUrl":"https://captions.example/en","languageCode":"en"}],"audioTracks":[]};</script></html>'
        )
        article_html = (
            "<html><head>"
            "<title>Disciplined Risk Governance in FX</title>"
            '<meta name="author" content="Research Desk">'
            '<meta property="article:published_time" content="2026-11-10T00:00:00Z">'
            "</head><body>"
            "<nav>Home About Pricing</nav>"
            "<article><p>Never widen or move your stop loss on GBPUSD H4 during FOMC news.</p>"
            "<p>Check spread, commission, and out-of-sample walk-forward drawdown before trading.</p></article>"
            "<footer>Copyright 2026</footer>"
            "</body></html>"
        )
        session = _FakeHTTPSession(
            get_routes={
                "https://www.youtube.com/oembed": _FakeHTTPResponse(
                    200,
                    json_data={"title": "EURUSD Structure Masterclass", "author_name": "Quant FX"},
                ),
                f"https://www.youtube.com/watch?v={vid}": _FakeHTTPResponse(200, text=yt_html),
                "https://captions.example/en": _FakeHTTPResponse(200, text=caption_xml),
                "https://blog.example.com/fx-risk": _FakeHTTPResponse(200, text=article_html),
                "https://blocked.example.com/captcha": _FakeHTTPResponse(
                    200,
                    text="<html><body>Please verify you are human (captcha).</body></html>",
                ),
            }
        )

        with tempfile.TemporaryDirectory() as tmp:
            db = ATICDatabase(Path(tmp) / "atic.db")
            try:
                consent = ConsentManager(db, "tr_k1")
                consent.grant(ConsentScope.LOCAL_COLLECTION)

                yt_sum = ingest_knowledge_url(
                    db,
                    consent,
                    f"https://youtu.be/{vid}",
                    use_llm=False,
                    http_session=session,
                )
                self.assertEqual(yt_sum.source_type, SourceType.YOUTUBE.value)
                self.assertEqual(yt_sum.title, "EURUSD Structure Masterclass")
                self.assertEqual(yt_sum.author, "Quant FX")
                self.assertEqual(yt_sum.extractor_mode, "deterministic")
                self.assertEqual(yt_sum.queued_for_sync, 0)  # sharing off by default
                self.assertGreaterEqual(yt_sum.insights_inserted, 3)

                yt_rows = db.fetch_knowledge_insights(category="mistake_rule")
                self.assertTrue(len(yt_rows) >= 1)
                self.assertEqual(str(yt_rows[0]["validation_status"]), "unverified")
                self.assertIn("fomo_entry", json.loads(str(yt_rows[0]["mistake_tags_json"])))
                self.assertIn("EURUSD", json.loads(str(yt_rows[0]["symbols_json"])))
                self.assertIn("H1", json.loads(str(yt_rows[0]["timeframes_json"])))
                self.assertIn("london", json.loads(str(yt_rows[0]["sessions_json"])))
                self.assertTrue(str(yt_rows[0]["timestamp_ref"]))

                art_sum = ingest_knowledge_url(
                    db,
                    consent,
                    "https://blog.example.com/fx-risk",
                    use_llm=False,
                    http_session=session,
                )
                self.assertEqual(art_sum.source_type, SourceType.WEB_ARTICLE.value)
                self.assertEqual(art_sum.author, "Research Desk")
                self.assertGreaterEqual(art_sum.insights_inserted, 2)

                with self.assertRaises(KnowledgeFetchError):
                    ingest_knowledge_url(
                        db,
                        consent,
                        "https://blocked.example.com/captcha",
                        use_llm=False,
                        http_session=session,
                    )
            finally:
                db.close()

    def test_gemini_hybrid_extraction_and_deterministic_fallback(self) -> None:
        gemini_payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "credibility_score": 95,
                                        "red_flags": ["high_slippage_note"],
                                        "insights": [
                                            {
                                                "category": "strategy_hypothesis",
                                                "title": "USDJPY H4 Breakout Hypothesis",
                                                "summary": "Trade H4 volatility breakouts with ATR stop loss.",
                                                "asset_classes": ["forex"],
                                                "symbols": ["USDJPY"],
                                                "timeframes": ["H4"],
                                                "sessions": ["new_york"],
                                                "market_regimes": ["high_volatility"],
                                                "mistake_tags": ["fomo_entry", "fake_invalid_tag"],
                                                "entry_rules": ["Wait for H4 candle close outside range."],
                                                "exit_risk_rules": ["Risk 0.5%, stop at 1.5x ATR."],
                                                "timestamp_ref": "04:12",
                                            }
                                        ],
                                    }
                                )
                            }
                        ]
                    }
                }
            ]
        }
        good_session = _FakeHTTPSession(
            post_routes={
                "https://generativelanguage.googleapis.com": _FakeHTTPResponse(200, json_data=gemini_payload)
            }
        )
        bad_session = _FakeHTTPSession(
            post_routes={
                "https://generativelanguage.googleapis.com": _FakeHTTPResponse(503, text="unavailable")
            }
        )

        with tempfile.TemporaryDirectory() as tmp:
            db = ATICDatabase(Path(tmp) / "atic.db")
            try:
                consent = ConsentManager(db, "tr_llm")
                consent.grant(ConsentScope.LOCAL_COLLECTION)

                sample = (
                    "[04:12] Guaranteed profit! Wait for USDJPY H4 breakout with stop loss."
                )
                rep = ingest_knowledge_text(
                    db,
                    consent,
                    sample,
                    title="Gemini Test Video",
                    source_type=SourceType.YOUTUBE,
                    use_llm=True,
                    gemini_api_key="test-key",
                    http_session=good_session,
                )
                self.assertEqual(rep.extractor_mode, "gemini_hybrid")
                # Deterministic red flag & lower score MUST be preserved conservatively.
                self.assertIn("guaranteed_profit_claim", rep.red_flags)
                self.assertIn("high_slippage_note", rep.red_flags)
                self.assertLess(rep.credibility_score, 50.0)

                row = db.fetch_knowledge_insights()[0]
                self.assertEqual(str(row["validation_status"]), "unverified")
                self.assertEqual(json.loads(str(row["mistake_tags_json"])), ["fomo_entry"])

                # When Gemini returns 503, falls back cleanly to deterministic extraction.
                rep_fb = ingest_knowledge_text(
                    db,
                    consent,
                    "EURUSD H1 pullback with 1% risk and stop loss, checking spread and drawdown.",
                    title="Fallback Note",
                    use_llm=True,
                    gemini_api_key="test-key",
                    http_session=bad_session,
                )
                self.assertEqual(rep_fb.extractor_mode, "deterministic")
                self.assertGreaterEqual(rep_fb.insights_inserted, 1)
            finally:
                db.close()

    def test_consent_gating_cli_gui_sync_and_dataset_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            atic_dir = tmp_dir / "atic_local"
            doc_path = tmp_dir / "fx_notes.md"
            doc_path.write_text(
                "EURUSD H4 London session trend pullback.\n"
                "Never move stop loss or take a revenge trade after a loss.\n"
                "Include spread, slippage, and out-of-sample walk-forward drawdown checks.\n",
                encoding="utf-8",
            )

            # 1. CLI setup + local consent + ingest-doc (sharing off -> queued=0)
            self.assertEqual(atic_cli_main(["--atic-dir", str(atic_dir), "setup", "--grant-local"]), 0)
            self.assertEqual(atic_cli_main(["--atic-dir", str(atic_dir), "ingest-doc", str(doc_path), "--no-llm"]), 0)

            ident = ATICIdentityConfig.load(atic_dir / "atic_config.json")
            db = ATICDatabase(atic_dir / "atic.db")
            try:
                consent = ConsentManager(db, ident.trader_id)
                self.assertEqual(db.summary_counts()["sync_pending"], 0)
                first_id = str(db.fetch_knowledge_insights()[0]["insight_id"])
                self.assertEqual(
                    atic_cli_main(
                        [
                            "--atic-dir",
                            str(atic_dir),
                            "knowledge",
                            "--review",
                            first_id,
                            "--set-status",
                            "candidate_for_backtest",
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    str(db.fetch_knowledge_insights(validation_status="candidate_for_backtest")[0]["insight_id"]),
                    first_id,
                )

                # Grant both shared_training + knowledge_sharing -> structured insights queue cleanly.
                consent.grant(ConsentScope.SHARED_TRAINING)
                consent.grant(ConsentScope.KNOWLEDGE_SHARING)
                rep = ingest_knowledge_text(
                    db,
                    consent,
                    "GBPUSD H1 breakout with stop loss at invalidation, risk 1%, check spread and slippage.",
                    title="Synced Research Note",
                    source_type=SourceType.WEB_ARTICLE,
                    url="https://example.com/gbpusd-breakout",
                    use_llm=False,
                )
                self.assertGreater(rep.queued_for_sync, 0)

                # Verify full raw text is NOT placed inside sync queue payload.
                queued_row = db.fetch_pending_sync_items(record_type="knowledge_insight", limit=1)[0]
                self.assertNotIn("raw_text", json.loads(str(queued_row["payload_json"])))
            finally:
                db.close()

            # 2. Live HTTP sync to POST /v1/knowledge/batch + export_knowledge_corpus + journal isolation
            central_db = tmp_dir / "central.db"
            app = create_atic_app(db_path=central_db)
            port = _find_free_port()
            server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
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

                reg = requests.post(
                    f"{base_url}/v1/agents/register",
                    json={"trader_id": ident.trader_id, "agent_id": ident.agent_id},
                    timeout=5.0,
                ).json()
                api_key = str(reg["api_key"])

                db2 = ATICDatabase(atic_dir / "atic.db")
                try:
                    sync = SyncClient(
                        db2,
                        server_url=base_url,
                        api_key=api_key,
                        trader_id=ident.trader_id,
                        agent_id=ident.agent_id,
                    )
                    sync.sync_consent_update(ConsentScope.SHARED_TRAINING, "granted" if False else __import__("mibot.atic.schemas", fromlist=["ConsentStatus"]).ConsentStatus.GRANTED)
                    sync.sync_consent_update(ConsentScope.KNOWLEDGE_SHARING, __import__("mibot.atic.schemas", fromlist=["ConsentStatus"]).ConsentStatus.GRANTED)
                    res = sync.sync_pending()
                    self.assertGreater(res.records_acked, 0)
                    self.assertEqual(res.records_failed, 0)
                finally:
                    db2.close()

                stats = requests.get(f"{base_url}/v1/stats", timeout=5.0).json()
                self.assertGreater(stats["by_record_type"]["knowledge_insight"], 0)

                # Export isolated knowledge corpus JSON
                svc = CentralIngestionService(app.state.store)
                corpus_summary = svc.export_knowledge_corpus(tmp_dir / "knowledge_out")
                self.assertGreater(corpus_summary["insight_count"], 0)
                corpus_data = json.loads(Path(corpus_summary["output_path"]).read_text(encoding="utf-8"))
                self.assertEqual(corpus_data["insight_count"], corpus_summary["insight_count"])

                # Prove trade dataset preparation ignores knowledge_insight records completely
                snap_dir = svc.export_versioned_parquet(tmp_dir / "snaps")
                snap_df = pd.read_parquet(snap_dir / "atic_dataset.parquet")
                self.assertTrue((snap_df["record_type"] == "knowledge_insight").all())
                prep_df, bt_df = reconstruct_journal_from_snapshot(snap_df)
                self.assertTrue(prep_df.empty)
                self.assertTrue(bt_df.empty)
            finally:
                server.should_exit = True
                thread.join(timeout=5.0)
                app.state.store.close()

    def test_gui_controller_and_knowledge_tab_widgets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = ATICGuiController(Path(tmp) / "gui_k")
            try:
                ctrl.set_consent(ConsentScope.LOCAL_COLLECTION, True)
                rep = ctrl.ingest_knowledge_text(
                    "EURUSD H1 London session sweep with stop loss, risk 1%, spread and slippage checks.",
                    title="GUI Test Knowledge",
                    use_llm=False,
                )
                self.assertGreaterEqual(rep["insights_inserted"], 1)
                snap = ctrl.get_snapshot()
                self.assertEqual(snap["counts"]["knowledge_sources"], 1)
                self.assertGreaterEqual(snap["counts"]["knowledge_insights"], 1)

                import tkinter as tk

                try:
                    root = tk.Tk()
                except tk.TclError:
                    self.skipTest("Tk display unavailable in headless environment")
                    return
                root.withdraw()
                try:
                    app = ATICDesktopApp(ctrl, root=root)
                    notebook = next(
                        child for child in root.winfo_children() if child.winfo_class() == "TNotebook"
                    )
                    self.assertEqual(len(notebook.tabs()), 6)
                    self.assertIsNotNone(app._knowledge_tree)
                finally:
                    root.destroy()
            finally:
                ctrl.close()


if __name__ == "__main__":
    unittest.main()
