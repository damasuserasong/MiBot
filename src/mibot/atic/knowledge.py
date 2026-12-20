"""Read-only knowledge collector, credibility auditor, and hybrid extractor for ATIC.

Ingests public YouTube captions, web articles, pasted text, and local research documents
(.txt, .md, .csv, optional .pdf) into structured, strictly unverified hypotheses and rules.
Never bypasses logins, paywalls, or anti-bot challenges, and never queues full raw
transcripts to the central server.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from html import unescape
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
from typing import Any, Sequence
from urllib.parse import parse_qs, quote, urlparse
import xml.etree.ElementTree as ET

import requests

from mibot.atic.database import ATICDatabase, utc_now_iso
from mibot.atic.privacy import ConsentManager
from mibot.atic.schemas import (
    ConsentScope,
    KnowledgeInsight,
    KnowledgeSource,
    SourceType,
    VALID_KNOWLEDGE_CATEGORIES,
)
from mibot.journal.schema import MISTAKE_TAXONOMY

_USER_AGENT = "MiBot-ATIC-Research/0.1 (read-only educational collector)"
_YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_TIMESTAMP_MARKER_RE = re.compile(r"\[(\d{1,2}:\d{2}(?::\d{2})?)\]")

_KNOWN_SYMBOLS: tuple[str, ...] = (
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "USDCHF",
    "AUDUSD",
    "USDCAD",
    "NZDUSD",
    "EURJPY",
    "GBPJPY",
    "EURGBP",
    "EURCHF",
    "GBPCAD",
    "AUDJPY",
    "XAUUSD",
    "XAGUSD",
    "BTCUSD",
    "ETHUSD",
    "US30",
    "NAS100",
    "SPX500",
)
_CRYPTO_SYMBOLS: frozenset[str] = frozenset({"BTCUSD", "ETHUSD"})
_TIMEFRAME_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("M1", re.compile(r"\b(?:m1|1\s*min(?:ute)?)\b", re.IGNORECASE)),
    ("M5", re.compile(r"\b(?:m5|5\s*min(?:ute)?)\b", re.IGNORECASE)),
    ("M15", re.compile(r"\b(?:m15|15\s*min(?:ute)?)\b", re.IGNORECASE)),
    ("M30", re.compile(r"\b(?:m30|30\s*min(?:ute)?)\b", re.IGNORECASE)),
    ("H1", re.compile(r"\b(?:h1|1\s*(?:hr|hour))\b", re.IGNORECASE)),
    ("H4", re.compile(r"\b(?:h4|4\s*(?:hr|hour))\b", re.IGNORECASE)),
    ("D1", re.compile(r"\b(?:d1|daily)\b", re.IGNORECASE)),
    ("W1", re.compile(r"\b(?:w1|weekly)\b", re.IGNORECASE)),
)
_SESSION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("asian", re.compile(r"\b(?:asian|tokyo)\s*(?:session)?\b", re.IGNORECASE)),
    ("london", re.compile(r"\blondon\s*(?:session|open|killzone)?\b", re.IGNORECASE)),
    ("new_york", re.compile(r"\b(?:new\s*york|ny)\s*(?:session|open|killzone)?\b", re.IGNORECASE)),
    ("overlap", re.compile(r"\blondon[\s/-]*(?:ny|new\s*york)\s*overlap\b", re.IGNORECASE)),
)
_REGIME_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("strong_uptrend", re.compile(r"\b(?:strong\s+)?(?:uptrend|bullish\s+trend|higher\s+highs?)\b", re.IGNORECASE)),
    ("strong_downtrend", re.compile(r"\b(?:strong\s+)?(?:downtrend|bearish\s+trend|lower\s+lows?)\b", re.IGNORECASE)),
    ("sideways", re.compile(r"\b(?:sideways|ranging|range[- ]bound|consolidation)\b", re.IGNORECASE)),
    ("high_volatility", re.compile(r"\b(?:high\s+volatility|volatility\s+expansion|volatile\s+market)\b", re.IGNORECASE)),
    ("low_liquidity", re.compile(r"\b(?:low\s+liquidity|thin\s+liquidity|illiquid|rollover)\b", re.IGNORECASE)),
    ("news_event", re.compile(r"\b(?:fomc|nfp|cpi|central\s+bank|interest\s+rate|economic\s+news|high[- ]impact\s+news)\b", re.IGNORECASE)),
)
_MISTAKE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("revenge_trade", re.compile(r"\brevenge\s+trad(?:e|ing)\b|\bchasing\s+losses\b", re.IGNORECASE)),
    ("fomo_entry", re.compile(r"\bfomo\b|\bchasing\s+price\b|\bfear\s+of\s+missing\s+out\b", re.IGNORECASE)),
    ("moved_stop_loss", re.compile(r"\bmov(?:e|ed|ing)\s+(?:my\s+|your\s+|the\s+)?stop[\s-]*loss\b|\bwidening\s+stops?\b", re.IGNORECASE)),
    ("no_stop_loss", re.compile(r"\bno\s+stop[\s-]*loss\b|\bwithout\s+a?\s*stop[\s-]*loss\b|\bmental\s+stop\b", re.IGNORECASE)),
    ("oversized_position", re.compile(r"\bover[\s-]?siz(?:e|ed|ing)\b|\boverleverag(?:e|ed|ing)\b|\btoo\s+large\s+(?:a\s+)?lot\b", re.IGNORECASE)),
    ("early_exit", re.compile(r"\bearly\s+exit\b|\bclosing\s+(?:winners?|profits?)\s+(?:too\s+)?early\b|\bcutting\s+winners\s+short\b", re.IGNORECASE)),
    ("late_entry", re.compile(r"\blate\s+entr(?:y|ies)\b|\bentered\s+(?:too\s+)?late\b|\bextended\s+move\b", re.IGNORECASE)),
    ("ignored_htf_bias", re.compile(r"\bignored?\s+(?:htf|higher\s+time\s*frame)\b|\bagainst\s+(?:the\s+)?(?:htf|higher\s+time\s*frame|main)\s+trend\b", re.IGNORECASE)),
    ("traded_high_impact_news", re.compile(r"\btrad(?:e|ed|ing)\s+(?:into\s+|during\s+)?(?:high[- ]impact\s+)?news\b|\bnfp\s+gambl\b|\bcpi\s+spike\b", re.IGNORECASE)),
    ("plan_violation", re.compile(r"\bplan\s+violation\b|\bbroke\s+(?:my\s+|the\s+)?(?:rules|trading\s+plan)\b|\bimpulsive\s+trade\b", re.IGNORECASE)),
)

_RED_FLAG_PATTERNS: tuple[tuple[str, float, re.Pattern[str]], ...] = (
    (
        "guaranteed_profit_claim",
        30.0,
        re.compile(
            r"\b(?:guaranteed\s+(?:profit|return|win|income)|100%\s*(?:win\s*rate|accurate)|"
            r"never\s+lose|risk[- ]free\s+trad|get\s+rich\s+quick|easy\s+money|double\s+your\s+account\s+daily)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "martingale_or_grid_risk",
        25.0,
        re.compile(
            r"\b(?:martingale|double\s+(?:down|your\s+lot)\s+after\s+(?:a\s+)?loss|"
            r"grid\s+recovery|averaging\s+down\s+indefinitely)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "no_stop_loss_advice",
        20.0,
        re.compile(
            r"\b(?:never\s+use\s+(?:a\s+)?stop[\s-]*loss|stop[\s-]*losses?\s+are\s+for\s+losers|"
            r"trade\s+without\s+(?:a\s+)?stop[\s-]*loss|remove\s+your\s+stop[\s-]*loss)\b",
            re.IGNORECASE,
        ),
    ),
)

_RISK_MGMT_RE = re.compile(
    r"\b(?:stop[\s-]*loss|sl\b|risk\s*(?:per\s+trade|management|reward|to\s+reward)|"
    r"position\s+siz|invalidation|r[- ]?multiple|1%|2%|max(?:imum)?\s+drawdown)\b",
    re.IGNORECASE,
)
_EXECUTION_COST_RE = re.compile(
    r"\b(?:spread|slippage|commission|swap|overnight\s+financing|execution\s+cost|liquidity|rollover)\b",
    re.IGNORECASE,
)
_VALIDATION_RIGOR_RE = re.compile(
    r"\b(?:walk[- ]forward|out[- ]of[- ]sample|oos\b|backtest|forward\s+test|overfitting|"
    r"expectancy|profit\s+factor|sharpe|sortino|drawdown|pbo|deflated\s+sharpe|sample\s+size)\b",
    re.IGNORECASE,
)
_REGIME_STRUCTURE_RE = re.compile(
    r"\b(?:regime|atr\b|volatility|multi[- ]timeframe|htf\b|higher\s+time\s*frame|"
    r"market\s+structure|liquidity\s+sweep|break\s+of\s+structure|bos\b|choch\b|"
    r"support|resistance|order\s+block|fair\s+value\s+gap|fvg\b)\b",
    re.IGNORECASE,
)
_ENTRY_RULE_RE = re.compile(
    r"\b(?:enter|entry|buy|sell|long|short|breakout|pullback|retest|sweep|confirmation|"
    r"trigger|signal|setup|when\s+price)\b",
    re.IGNORECASE,
)
_EXIT_RISK_RULE_RE = re.compile(
    r"\b(?:stop[\s-]*loss|take[\s-]*profit|sl\b|tp\b|exit|trail|breakeven|risk|invalidation|"
    r"position\s+size|daily\s+loss|max\s+drawdown|partial\s+close|target)\b",
    re.IGNORECASE,
)
_BOT_GATE_RE = re.compile(
    r"(?:captcha|verify\s+you\s+are\s+human|cloudflare|cf-challenge|enable\s+javascript\s+and\s+cookies|"
    r"just\s+a\s+moment\.\.\.)",
    re.IGNORECASE,
)


class KnowledgeFetchError(Exception):
    """Raised when online content or local documents cannot be fetched cleanly."""


@dataclass(frozen=True)
class KnowledgeIngestionSummary:
    """Summary of ingesting one external YouTube video, article, or document."""

    source_id: str
    source_type: str
    title: str
    author: str
    url: str
    extractor_mode: str
    credibility_score: float
    red_flags: tuple[str, ...]
    insights_extracted: int
    insights_inserted: int
    queued_for_sync: int


def _clean_whitespace(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _format_mm_ss(seconds: float) -> str:
    total = max(0, int(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _nearest_timestamp(text_slice: str) -> str:
    matches = _TIMESTAMP_MARKER_RE.findall(text_slice)
    return matches[-1] if matches else ""


def _split_sentences(text: str) -> list[str]:
    raw_parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in raw_parts if len(p.strip()) >= 12]


def _unique_ordered(values: Sequence[str], *, limit: int = 8) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for val in values:
        clean = str(val).strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
            if len(out) >= limit:
                break
    return out


def _detect_tags(text: str) -> dict[str, list[str]]:
    upper = text.upper()
    symbols = [sym for sym in _KNOWN_SYMBOLS if re.search(rf"\b{sym}\b", upper)]
    # Also detect slash-separated FX pairs like EUR/USD.
    for sym in _KNOWN_SYMBOLS:
        if len(sym) == 6 and sym not in symbols:
            slash_pat = f"{sym[:3]}/{sym[3:]}"
            if slash_pat in upper:
                symbols.append(sym)

    asset_classes: list[str] = []
    if any(s in _CRYPTO_SYMBOLS for s in symbols) or re.search(r"\b(?:crypto|bitcoin|ethereum)\b", text, re.IGNORECASE):
        asset_classes.append("crypto")
    if any(s not in _CRYPTO_SYMBOLS and s not in {"US30", "NAS100", "SPX500", "XAUUSD", "XAGUSD"} for s in symbols) or re.search(r"\b(?:forex|fx|currency\s+pair|pips?)\b", text, re.IGNORECASE):
        asset_classes.append("forex")
    if re.search(r"\b(?:stocks?|equities|nas100|spx500|us30|earnings)\b", text, re.IGNORECASE):
        asset_classes.append("stocks")
    if not asset_classes:
        asset_classes.append("forex")

    timeframes = [tf for tf, pat in _TIMEFRAME_PATTERNS if pat.search(text)]
    sessions = [sess for sess, pat in _SESSION_PATTERNS if pat.search(text)]
    regimes = [reg for reg, pat in _REGIME_PATTERNS if pat.search(text)]
    mistakes = [tag for tag, pat in _MISTAKE_PATTERNS if pat.search(text)]
    return {
        "asset_classes": _unique_ordered(asset_classes),
        "symbols": _unique_ordered(symbols),
        "timeframes": _unique_ordered(timeframes),
        "sessions": _unique_ordered(sessions),
        "market_regimes": _unique_ordered(regimes),
        "mistake_tags": _unique_ordered(mistakes),
    }


def extract_youtube_video_id(url: str) -> str | None:
    """Extract an 11-character YouTube video ID from standard watch, short, embed, live, or shorts URLs."""
    cleaned = url.strip()
    if not cleaned:
        return None
    if _YOUTUBE_ID_RE.match(cleaned):
        return cleaned
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if host == "youtu.be":
        cand = parsed.path.strip("/").split("/")[0]
        return cand if _YOUTUBE_ID_RE.match(cand) else None
    if host in {"youtube.com", "m.youtube.com", "music.youtube.com", "youtube-nocookie.com"}:
        if parsed.path == "/watch":
            vals = parse_qs(parsed.query).get("v", [])
            if vals and _YOUTUBE_ID_RE.match(vals[0]):
                return vals[0]
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 2 and parts[0] in {"shorts", "embed", "live", "v"}:
            cand = parts[1]
            return cand if _YOUTUBE_ID_RE.match(cand) else None
    return None


def _parse_caption_xml(xml_text: str) -> str:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return ""
    lines: list[str] = []
    for elem in root.iter():
        tag_local = elem.tag.split("}")[-1].lower()
        if tag_local not in {"text", "p"}:
            continue
        raw_txt = "".join(elem.itertext())
        txt = unescape(raw_txt).replace("\n", " ").strip()
        if not txt:
            continue
        start_attr = elem.attrib.get("start") or elem.attrib.get("t")
        if start_attr is not None:
            try:
                sec = float(start_attr)
                if tag_local == "p" and "t" in elem.attrib:
                    sec /= 1000.0
                lines.append(f"[{_format_mm_ss(sec)}] {txt}")
                continue
            except ValueError:
                pass
        lines.append(txt)
    return "\n".join(lines)


def _format_transcript_entries(entries: Sequence[Any]) -> str:
    lines: list[str] = []
    for entry in entries:
        if isinstance(entry, dict):
            txt = str(entry.get("text") or "").strip()
            start = float(entry.get("start") or 0.0)
        else:
            txt = str(getattr(entry, "text", "") or "").strip()
            start = float(getattr(entry, "start", 0.0) or 0.0)
        if txt:
            lines.append(f"[{_format_mm_ss(start)}] {unescape(txt).replace(chr(10), ' ')}")
    return "\n".join(lines)


def _fetch_transcript_via_library(video_id: str, languages: Sequence[str]) -> str | None:
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        return None
    try:
        if hasattr(YouTubeTranscriptApi, "get_transcript"):
            entries = YouTubeTranscriptApi.get_transcript(video_id, languages=list(languages))
            return _format_transcript_entries(entries)
        api = YouTubeTranscriptApi()
        fetched = api.fetch(video_id, languages=list(languages))
        return _format_transcript_entries(list(fetched))
    except Exception:
        return None


def _extract_caption_tracks_from_html(html_text: str) -> list[dict[str, Any]]:
    match = re.search(r'"captionTracks"\s*:\s*(\[.*?\])\s*,\s*"(?:audioTracks|translationLanguages|defaultAudioTrackIndex)', html_text)
    if not match:
        match = re.search(r'"captionTracks"\s*:\s*(\[[^\]]+\])', html_text)
    if not match:
        return []
    try:
        tracks = json.loads(match.group(1))
        return tracks if isinstance(tracks, list) else []
    except json.JSONDecodeError:
        return []


def fetch_youtube_content(
    url: str,
    *,
    languages: Sequence[str] = ("en",),
    http_session: Any | None = None,
    timeout_seconds: float = 20.0,
) -> dict[str, Any]:
    """Fetch public YouTube video metadata (oEmbed) and captions without bypassing access controls."""
    video_id = extract_youtube_video_id(url)
    if not video_id:
        raise KnowledgeFetchError(f"Could not extract a valid YouTube video ID from: {url!r}")
    canonical_url = f"https://www.youtube.com/watch?v={video_id}"
    session = http_session if http_session is not None else requests.Session()
    headers = {"User-Agent": _USER_AGENT}

    title = f"YouTube Video {video_id}"
    author = ""
    try:
        oembed_url = f"https://www.youtube.com/oembed?url={quote(canonical_url, safe='')}&format=json"
        meta_resp = session.get(oembed_url, headers=headers, timeout=timeout_seconds)
        if meta_resp.status_code == 200:
            meta = meta_resp.json()
            title = str(meta.get("title") or title).strip()
            author = str(meta.get("author_name") or "").strip()
    except Exception:
        pass

    transcript_text = ""
    if http_session is None:
        lib_text = _fetch_transcript_via_library(video_id, languages)
        if lib_text:
            transcript_text = lib_text

    if not transcript_text:
        try:
            page_resp = session.get(canonical_url, headers=headers, timeout=timeout_seconds)
        except Exception as exc:
            raise KnowledgeFetchError(f"Failed to reach YouTube page for {video_id}: {exc}") from exc
        if page_resp.status_code != 200:
            raise KnowledgeFetchError(
                f"YouTube returned HTTP {page_resp.status_code} for video {video_id}."
            )
        html_text = page_resp.text
        if _BOT_GATE_RE.search(html_text) and '"captionTracks"' not in html_text:
            raise KnowledgeFetchError(
                "YouTube page is gated by a bot check/CAPTCHA; paste the transcript text directly instead."
            )
        tracks = _extract_caption_tracks_from_html(html_text)
        chosen: dict[str, Any] | None = None
        for lang in languages:
            for tr in tracks:
                code = str(tr.get("languageCode") or "").lower()
                if code == lang.lower() or code.startswith(f"{lang.lower()}-"):
                    chosen = tr
                    break
            if chosen is not None:
                break
        if chosen is None and tracks:
            chosen = tracks[0]
        if chosen is not None and chosen.get("baseUrl"):
            cap_url = str(chosen["baseUrl"])
            cap_resp = session.get(cap_url, headers=headers, timeout=timeout_seconds)
            if cap_resp.status_code == 200:
                transcript_text = _parse_caption_xml(cap_resp.text)

    transcript_text = _clean_whitespace(transcript_text)
    if not transcript_text:
        raise KnowledgeFetchError(
            f"No public captions were available for YouTube video {video_id}. "
            "Install optional extra 'youtube-transcript-api' or paste the transcript text directly."
        )
    return {
        "source_type": SourceType.YOUTUBE,
        "url": canonical_url,
        "title": title,
        "author": author,
        "published_at_utc": "",
        "text": transcript_text,
    }


class _ArticleHTMLParser(HTMLParser):
    """Minimal stdlib HTML extractor skipping scripts, styles, nav, headers, and footers."""

    _SKIP_TAGS = frozenset({"script", "style", "nav", "header", "footer", "aside", "noscript", "svg"})
    _BLOCK_TAGS = frozenset({"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "article", "section", "blockquote"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.author = ""
        self.published = ""
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if t == "title":
            self._in_title = True
        elif t == "meta":
            attr_map = {k.lower(): (v or "").strip() for k, v in attrs}
            key = (attr_map.get("name") or attr_map.get("property") or "").lower()
            content = attr_map.get("content") or ""
            if content and key in {"author", "article:author"} and not self.author:
                self.author = content
            if content and key in {"article:published_time", "publish_date", "date"} and not self.published:
                self.published = content
        elif t in self._BLOCK_TAGS and self._skip_depth == 0:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False
        elif t in self._BLOCK_TAGS and self._skip_depth == 0:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        if self._skip_depth == 0:
            self.text_parts.append(data)


def fetch_web_article(
    url: str,
    *,
    http_session: Any | None = None,
    timeout_seconds: float = 20.0,
) -> dict[str, Any]:
    """Fetch and extract readable text from a public HTTP(S) web article."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise KnowledgeFetchError(f"Unsupported URL (expected http:// or https://): {url!r}")

    session = http_session if http_session is not None else requests.Session()
    headers = {"User-Agent": _USER_AGENT}
    try:
        resp = session.get(cleaned, headers=headers, timeout=timeout_seconds)
    except Exception as exc:
        raise KnowledgeFetchError(f"Failed to fetch article URL {cleaned}: {exc}") from exc

    if resp.status_code in {401, 403, 429}:
        raise KnowledgeFetchError(
            f"Access denied or rate-limited (HTTP {resp.status_code}) for {cleaned}. "
            "Paste the article text manually if you have authorized access."
        )
    if resp.status_code != 200:
        raise KnowledgeFetchError(f"Web article returned HTTP {resp.status_code} for {cleaned}.")

    body = resp.text
    content_type = str(resp.headers.get("content-type") or "").lower()
    if _BOT_GATE_RE.search(body[:4000]) and len(body) < 12000:
        raise KnowledgeFetchError(
            f"Page {cleaned} appears to be gated by a bot check/CAPTCHA; paste text manually instead."
        )

    if "text/plain" in content_type or "text/markdown" in content_type:
        text = _clean_whitespace(body)
        return {
            "source_type": SourceType.WEB_ARTICLE,
            "url": cleaned,
            "title": parsed.path.rsplit("/", 1)[-1] or parsed.netloc,
            "author": "",
            "published_at_utc": "",
            "text": text,
        }

    parser = _ArticleHTMLParser()
    parser.feed(body)
    title = _clean_whitespace("".join(parser.title_parts)) or parsed.netloc
    text = _clean_whitespace("".join(parser.text_parts))
    if not text:
        raise KnowledgeFetchError(f"No readable text extracted from {cleaned}.")
    return {
        "source_type": SourceType.WEB_ARTICLE,
        "url": cleaned,
        "title": title[:200],
        "author": parser.author[:120],
        "published_at_utc": parser.published[:64],
        "text": text,
    }


def read_local_document(file_path: Path) -> dict[str, Any]:
    """Read a local .txt, .md, .markdown, .csv, or optional .pdf research document."""
    path = Path(file_path)
    if not path.is_file():
        raise KnowledgeFetchError(f"Document not found: {path}")
    ext = path.suffix.lower()
    if ext in {".txt", ".md", ".markdown", ".csv"}:
        text = _clean_whitespace(path.read_text(encoding="utf-8", errors="replace"))
    elif ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise KnowledgeFetchError(
                "PDF ingestion requires optional extra 'pypdf'. Install with: pip install pypdf"
            ) from exc
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = _clean_whitespace("\n".join(pages))
    else:
        raise KnowledgeFetchError(
            f"Unsupported document extension {ext!r}. Supported: .txt, .md, .markdown, .csv, .pdf"
        )
    if not text:
        raise KnowledgeFetchError(f"Document contained no readable text: {path}")
    return {
        "source_type": SourceType.RESEARCH_DOC,
        "url": "",
        "title": path.stem.replace("_", " ").replace("-", " ").strip() or path.name,
        "author": "",
        "published_at_utc": "",
        "text": text,
    }


def audit_content_credibility(text: str) -> tuple[float, list[str]]:
    """Score educational trading content deterministically (0-100) and flag risky claims."""
    score = 50.0
    red_flags: list[str] = []

    for flag, penalty, pat in _RED_FLAG_PATTERNS:
        if pat.search(text):
            red_flags.append(flag)
            score -= penalty

    has_risk = bool(_RISK_MGMT_RE.search(text))
    has_costs = bool(_EXECUTION_COST_RE.search(text))
    has_validation = bool(_VALIDATION_RIGOR_RE.search(text))
    has_regime = bool(_REGIME_STRUCTURE_RE.search(text))

    if has_risk:
        score += 15.0
    else:
        red_flags.append("missing_risk_management")
        score -= 10.0

    if has_costs:
        score += 10.0
    else:
        red_flags.append("missing_execution_costs")
        score -= 5.0

    if has_validation:
        score += 15.0
    if has_regime:
        score += 10.0

    clamped = round(max(0.0, min(100.0, score)), 2)
    return clamped, sorted(set(red_flags))


def _make_insight_id(source_id: str, category: str, title: str, idx: int) -> str:
    digest = hashlib.sha256(f"{source_id}|{category}|{title}|{idx}".encode("utf-8")).hexdigest()[:12]
    return f"kni-{digest}"


def extract_insights_deterministic(
    text: str,
    *,
    source_id: str,
    source_type: SourceType,
    title: str,
    source_url: str,
    credibility_score: float,
    red_flags: Sequence[str],
) -> list[KnowledgeInsight]:
    """Extract 1-6 structured, unverified trading insights offline using deterministic rules."""
    cleaned = _clean_whitespace(text)
    if not cleaned:
        return []

    tags = _detect_tags(cleaned)
    sentences = _split_sentences(cleaned)
    now_iso = utc_now_iso()
    flags_json = json.dumps(list(red_flags))

    entry_rules: list[str] = []
    exit_risk_rules: list[str] = []
    mistake_sentences: list[str] = []
    structure_sentences: list[str] = []
    regime_sentences: list[str] = []

    for sent in sentences:
        if any(pat.search(sent) for _, pat in _MISTAKE_PATTERNS):
            mistake_sentences.append(sent[:260])
        if _EXIT_RISK_RULE_RE.search(sent):
            exit_risk_rules.append(sent[:260])
        if _ENTRY_RULE_RE.search(sent):
            entry_rules.append(sent[:260])
        if re.search(r"\b(?:structure|sweep|breakout|bos|choch|support|resistance|higher\s+high|lower\s+low|liquidity|fvg|order\s+block)\b", sent, re.IGNORECASE):
            structure_sentences.append(sent[:260])
        if re.search(r"\b(?:regime|uptrend|downtrend|sideways|ranging|volatility|atr|news|liquidity)\b", sent, re.IGNORECASE):
            regime_sentences.append(sent[:260])

    candidates: list[tuple[str, str, str, list[str], list[str], str]] = []

    def _ts_for(snippet: str) -> str:
        pos = cleaned.find(snippet[:40]) if snippet else -1
        return _nearest_timestamp(cleaned[: pos + len(snippet[:40])]) if pos >= 0 else _nearest_timestamp(snippet)

    if entry_rules:
        lead = entry_rules[0]
        candidates.append(
            (
                "strategy_hypothesis",
                f"Setup Hypothesis — {title[:80]}",
                lead,
                _unique_ordered(entry_rules, limit=4),
                _unique_ordered(exit_risk_rules, limit=4),
                _ts_for(lead),
            )
        )
    if mistake_sentences or tags["mistake_tags"]:
        lead = mistake_sentences[0] if mistake_sentences else f"Mentions mistakes: {', '.join(tags['mistake_tags'])}"
        candidates.append(
            (
                "mistake_rule",
                f"Mistake Pattern — {', '.join(tags['mistake_tags'][:3]) or title[:60]}",
                lead,
                [],
                _unique_ordered(mistake_sentences or exit_risk_rules, limit=4),
                _ts_for(lead),
            )
        )
    if exit_risk_rules:
        lead = exit_risk_rules[0]
        candidates.append(
            (
                "risk_rule",
                f"Risk Governance — {title[:80]}",
                lead,
                [],
                _unique_ordered(exit_risk_rules, limit=4),
                _ts_for(lead),
            )
        )
    if structure_sentences:
        lead = structure_sentences[0]
        candidates.append(
            (
                "market_structure",
                f"Market Structure — {title[:80]}",
                lead,
                _unique_ordered(structure_sentences, limit=4),
                [],
                _ts_for(lead),
            )
        )
    if regime_sentences:
        lead = regime_sentences[0]
        candidates.append(
            (
                "regime_rule",
                f"Regime Context — {', '.join(tags['market_regimes'][:2]) or title[:60]}",
                lead,
                _unique_ordered(regime_sentences, limit=4),
                [],
                _ts_for(lead),
            )
        )

    if not candidates:
        lead = sentences[0][:260] if sentences else cleaned[:260]
        candidates.append(
            (
                "strategy_hypothesis",
                f"Research Note — {title[:80]}",
                lead,
                [lead],
                [],
                _nearest_timestamp(lead),
            )
        )

    insights: list[KnowledgeInsight] = []
    for idx, (cat, ins_title, summary, entries, exits, ts_ref) in enumerate(candidates[:6]):
        insights.append(
            KnowledgeInsight(
                insight_id=_make_insight_id(source_id, cat, ins_title, idx),
                source_id=source_id,
                source_type=source_type,
                category=cat,
                title=ins_title[:160],
                summary=summary[:400],
                asset_classes_json=json.dumps(tags["asset_classes"]),
                symbols_json=json.dumps(tags["symbols"]),
                timeframes_json=json.dumps(tags["timeframes"]),
                sessions_json=json.dumps(tags["sessions"]),
                market_regimes_json=json.dumps(tags["market_regimes"]),
                mistake_tags_json=json.dumps(tags["mistake_tags"]),
                entry_rules_json=json.dumps(entries),
                exit_risk_rules_json=json.dumps(exits),
                timestamp_ref=ts_ref,
                credibility_score=credibility_score,
                red_flags_json=flags_json,
                validation_status="unverified",
                source_url=source_url,
                created_at_utc=now_iso,
            )
        )
    return insights


def extract_insights_with_gemini(
    text: str,
    *,
    source_id: str,
    source_type: SourceType,
    title: str,
    source_url: str,
    det_credibility_score: float,
    det_red_flags: Sequence[str],
    api_key: str | None = None,
    model: str | None = None,
    http_session: Any | None = None,
    timeout_seconds: float = 30.0,
) -> tuple[list[KnowledgeInsight], float, list[str]] | None:
    """Optionally extract structured trading insights using Gemini REST API.

    Returns None when GEMINI_API_KEY is absent or any HTTP/parse failure occurs, allowing
    callers to fall back seamlessly to deterministic offline extraction.
    """
    key = (api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")).strip()
    if not key:
        return None
    chosen_model = (model or os.environ.get("ATIC_GEMINI_MODEL", "gemini-2.5-flash")).strip()
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{chosen_model}:generateContent"

    prompt = (
        "Extract up to 6 structured, falsifiable trading research insights from the educational text below.\n"
        "Respond ONLY with valid JSON matching this schema:\n"
        "{\n"
        '  "credibility_score": 0-100,\n'
        '  "red_flags": ["string"],\n'
        '  "insights": [\n'
        "    {\n"
        '      "category": "strategy_hypothesis|mistake_rule|risk_rule|market_structure|regime_rule",\n'
        '      "title": "short title",\n'
        '      "summary": "concise factual summary",\n'
        '      "asset_classes": ["forex|crypto|stocks"],\n'
        '      "symbols": ["EURUSD"],\n'
        '      "timeframes": ["H1"],\n'
        '      "sessions": ["london"],\n'
        '      "market_regimes": ["strong_uptrend"],\n'
        f'      "mistake_tags": {sorted(MISTAKE_TAXONOMY)},\n'
        '      "entry_rules": ["string"],\n'
        '      "exit_risk_rules": ["string"],\n'
        '      "timestamp_ref": "MM:SS or empty"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Never claim profitability is guaranteed. Treat every claim as unverified.\n\n"
        f"TITLE: {title}\n"
        f"TEXT:\n{text[:18000]}"
    )

    session = http_session if http_session is not None else requests.Session()
    try:
        resp = session.post(
            f"{endpoint}?key={key}",
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.1,
                    "responseMimeType": "application/json",
                },
            },
            timeout=timeout_seconds,
        )
        if resp.status_code != 200:
            return None
        body = resp.json()
        raw_text = (
            body.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
        )
        if not raw_text:
            return None
        parsed = json.loads(raw_text)
        raw_insights = parsed.get("insights")
        if not isinstance(raw_insights, list) or not raw_insights:
            return None
    except Exception:
        return None

    llm_score_raw = parsed.get("credibility_score")
    try:
        llm_score = max(0.0, min(100.0, float(llm_score_raw)))
    except (TypeError, ValueError):
        llm_score = det_credibility_score
    merged_score = round(min(det_credibility_score, llm_score), 2)

    llm_flags = [
        str(f).strip().lower()
        for f in (parsed.get("red_flags") or [])
        if str(f).strip()
    ]
    merged_flags = sorted(set(det_red_flags) | set(llm_flags))
    flags_json = json.dumps(merged_flags)
    now_iso = utc_now_iso()

    insights: list[KnowledgeInsight] = []
    for idx, item in enumerate(raw_insights[:6]):
        if not isinstance(item, dict):
            continue
        cat = str(item.get("category") or "strategy_hypothesis").strip().lower()
        if cat not in VALID_KNOWLEDGE_CATEGORIES:
            cat = "strategy_hypothesis"
        ins_title = str(item.get("title") or title).strip()[:160]
        summary = str(item.get("summary") or ins_title).strip()[:400]
        mistake_tags = [
            str(m).strip().lower()
            for m in (item.get("mistake_tags") or [])
            if str(m).strip().lower() in MISTAKE_TAXONOMY
        ]
        insights.append(
            KnowledgeInsight(
                insight_id=_make_insight_id(source_id, cat, ins_title, idx),
                source_id=source_id,
                source_type=source_type,
                category=cat,
                title=ins_title,
                summary=summary,
                asset_classes_json=json.dumps(_unique_ordered(item.get("asset_classes") or ["forex"])),
                symbols_json=json.dumps(_unique_ordered([str(s).upper() for s in (item.get("symbols") or [])])),
                timeframes_json=json.dumps(_unique_ordered([str(tf).upper() for tf in (item.get("timeframes") or [])])),
                sessions_json=json.dumps(_unique_ordered([str(s).lower() for s in (item.get("sessions") or [])])),
                market_regimes_json=json.dumps(_unique_ordered([str(r).lower() for r in (item.get("market_regimes") or [])])),
                mistake_tags_json=json.dumps(_unique_ordered(mistake_tags)),
                entry_rules_json=json.dumps(_unique_ordered([str(x)[:260] for x in (item.get("entry_rules") or [])], limit=5)),
                exit_risk_rules_json=json.dumps(_unique_ordered([str(x)[:260] for x in (item.get("exit_risk_rules") or [])], limit=5)),
                timestamp_ref=str(item.get("timestamp_ref") or "").strip()[:32],
                credibility_score=merged_score,
                red_flags_json=flags_json,
                validation_status="unverified",
                source_url=source_url,
                created_at_utc=now_iso,
            )
        )
    if not insights:
        return None
    return insights, merged_score, merged_flags


def _insight_to_sync_payload(insight: KnowledgeInsight) -> dict[str, Any]:
    """Serialize a structured insight (never raw transcripts) for isolated cloud sync."""
    return {
        "record_id": insight.insight_id,
        "source_type": insight.source_type.value,
        "source_id": insight.source_id,
        "source_url": insight.source_url,
        "category": insight.category,
        "title": insight.title,
        "summary": insight.summary,
        "asset_classes": json.loads(insight.asset_classes_json),
        "symbols": json.loads(insight.symbols_json),
        "timeframes": json.loads(insight.timeframes_json),
        "sessions": json.loads(insight.sessions_json),
        "market_regimes": json.loads(insight.market_regimes_json),
        "mistake_tags": json.loads(insight.mistake_tags_json),
        "entry_rules": json.loads(insight.entry_rules_json),
        "exit_risk_rules": json.loads(insight.exit_risk_rules_json),
        "timestamp_ref": insight.timestamp_ref,
        "credibility_score": insight.credibility_score,
        "red_flags": json.loads(insight.red_flags_json),
        "validation_status": insight.validation_status,
        "created_at_utc": insight.created_at_utc,
    }


def ingest_knowledge_text(
    db: ATICDatabase,
    consent_manager: ConsentManager,
    text: str,
    *,
    title: str,
    source_type: SourceType = SourceType.RESEARCH_DOC,
    url: str = "",
    author: str = "",
    published_at_utc: str = "",
    use_llm: bool = True,
    gemini_api_key: str | None = None,
    http_session: Any | None = None,
) -> KnowledgeIngestionSummary:
    """Audit, extract structured insights, store locally, and optionally queue for sync."""
    if not consent_manager.is_allowed(ConsentScope.LOCAL_COLLECTION):
        raise PermissionError("Grant local_collection consent before ingesting knowledge sources.")

    cleaned_text = _clean_whitespace(text)
    if not cleaned_text:
        raise ValueError("Knowledge text cannot be empty.")
    clean_title = (title or "").strip() or "Untitled Research Note"
    clean_url = (url or "").strip()

    content_sha256 = hashlib.sha256(cleaned_text.encode("utf-8")).hexdigest()
    id_material = f"{source_type.value}|{clean_url or clean_title}|{content_sha256[:16]}"
    source_id = f"kns-{hashlib.sha256(id_material.encode('utf-8')).hexdigest()[:14]}"

    det_score, det_flags = audit_content_credibility(cleaned_text)
    extractor_mode = "deterministic"
    credibility_score = det_score
    red_flags = det_flags
    insights: list[KnowledgeInsight] = []

    if use_llm:
        llm_res = extract_insights_with_gemini(
            cleaned_text,
            source_id=source_id,
            source_type=source_type,
            title=clean_title,
            source_url=clean_url,
            det_credibility_score=det_score,
            det_red_flags=det_flags,
            api_key=gemini_api_key,
            http_session=http_session,
        )
        if llm_res is not None:
            insights, credibility_score, red_flags = llm_res
            extractor_mode = "gemini_hybrid"

    if not insights:
        insights = extract_insights_deterministic(
            cleaned_text,
            source_id=source_id,
            source_type=source_type,
            title=clean_title,
            source_url=clean_url,
            credibility_score=credibility_score,
            red_flags=red_flags,
        )

    source = KnowledgeSource(
        source_id=source_id,
        source_type=source_type,
        url=clean_url,
        title=clean_title[:200],
        author=(author or "").strip()[:120],
        published_at_utc=(published_at_utc or "").strip()[:64],
        content_sha256=content_sha256,
        word_count=len(cleaned_text.split()),
        extractor_mode=extractor_mode,
        credibility_score=credibility_score,
        red_flags_json=json.dumps(red_flags),
        collected_at_utc=utc_now_iso(),
    )
    db.upsert_knowledge_source(source)

    shared_allowed = (
        consent_manager.is_allowed(ConsentScope.SHARED_TRAINING)
        and consent_manager.is_allowed(ConsentScope.KNOWLEDGE_SHARING)
    )
    inserted = 0
    queued = 0
    for ins in insights:
        if db.insert_knowledge_insight(ins):
            inserted += 1
            if shared_allowed:
                payload = _insight_to_sync_payload(ins)
                if db.enqueue_sync_item(
                    record_type="knowledge_insight",
                    record_id=ins.insight_id,
                    idempotency_key=f"kni:{ins.insight_id}",
                    payload=payload,
                ):
                    queued += 1

    db.log_event(
        "INFO",
        "knowledge",
        (
            f"Ingested {source_type.value} '{clean_title[:60]}' ({extractor_mode}): "
            f"score={credibility_score}, insights={inserted}/{len(insights)}, queued={queued}."
        ),
    )
    return KnowledgeIngestionSummary(
        source_id=source_id,
        source_type=source_type.value,
        title=source.title,
        author=source.author,
        url=source.url,
        extractor_mode=extractor_mode,
        credibility_score=credibility_score,
        red_flags=tuple(red_flags),
        insights_extracted=len(insights),
        insights_inserted=inserted,
        queued_for_sync=queued,
    )


def ingest_knowledge_url(
    db: ATICDatabase,
    consent_manager: ConsentManager,
    url: str,
    *,
    use_llm: bool = True,
    gemini_api_key: str | None = None,
    http_session: Any | None = None,
) -> KnowledgeIngestionSummary:
    """Fetch a public YouTube video URL or web article URL and ingest structured insights."""
    if not consent_manager.is_allowed(ConsentScope.LOCAL_COLLECTION):
        raise PermissionError("Grant local_collection consent before ingesting knowledge URLs.")
    if extract_youtube_video_id(url):
        doc = fetch_youtube_content(url, http_session=http_session)
    else:
        doc = fetch_web_article(url, http_session=http_session)
    return ingest_knowledge_text(
        db,
        consent_manager,
        doc["text"],
        title=doc["title"],
        source_type=doc["source_type"],
        url=doc["url"],
        author=doc["author"],
        published_at_utc=doc["published_at_utc"],
        use_llm=use_llm,
        gemini_api_key=gemini_api_key,
        http_session=http_session,
    )


def ingest_knowledge_file(
    db: ATICDatabase,
    consent_manager: ConsentManager,
    file_path: Path,
    *,
    use_llm: bool = True,
    gemini_api_key: str | None = None,
    http_session: Any | None = None,
) -> KnowledgeIngestionSummary:
    """Read a local research document (.txt, .md, .csv, optional .pdf) and ingest structured insights."""
    if not consent_manager.is_allowed(ConsentScope.LOCAL_COLLECTION):
        raise PermissionError("Grant local_collection consent before ingesting documents.")
    doc = read_local_document(file_path)
    return ingest_knowledge_text(
        db,
        consent_manager,
        doc["text"],
        title=doc["title"],
        source_type=doc["source_type"],
        url=doc["url"],
        author=doc["author"],
        published_at_utc=doc["published_at_utc"],
        use_llm=use_llm,
        gemini_api_key=gemini_api_key,
        http_session=http_session,
    )
