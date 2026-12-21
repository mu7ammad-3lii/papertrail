"""News aggregation with strict point-in-time filtering.

Sources (all free):

* **SEC EDGAR 8-K** (historical + live, via :class:`copilot.ingest.edgar.EdgarProvider`)
  — deterministic materiality from 8-K item codes, timestamped by SEC acceptance time.
* **RSS / Atom feeds** (company IR feeds, Google News RSS, etc.) — live only; every item
  is normalized to UTC and filtered by ``published_at <= as_of``.

The aggregator never returns an item timestamped after the requested ``as_of``. An
item without a parseable timestamp is dropped (no guessing).
"""

from __future__ import annotations

import hashlib
import json
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import UTC, date, datetime
from datetime import time as dt_time
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import httpx

from copilot.config import Settings, get_settings
from copilot.ingest.edgar import EdgarProvider
from copilot.schemas.agents import NewsItem

ATOM_NS = "{http://www.w3.org/2005/Atom}"
GOOGLE_NEWS_RSS = "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"


class NewsError(RuntimeError):
    """Raised when a feed cannot be fetched or parsed."""


def as_of_datetime(as_of: datetime | date | None) -> datetime:
    """Normalize an ``as_of`` to an aware UTC datetime (dates mean end of that UTC day)."""
    if as_of is None:
        return datetime.now(UTC)
    if isinstance(as_of, datetime):
        return as_of.astimezone(UTC) if as_of.tzinfo else as_of.replace(tzinfo=UTC)
    return datetime.combine(as_of, dt_time(23, 59, 59), tzinfo=UTC)


def to_utc(value: datetime | str | None) -> datetime | None:
    """Parse common RSS/Atom/ISO timestamp forms and return an aware UTC datetime."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
    text = value.strip()
    if not text:
        return None
    parsed: datetime | None = None
    try:
        parsed = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        parsed = None
    if parsed is None:
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _item_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}-{digest}"


def _strip_html(text: str | None) -> str | None:
    if not text:
        return None
    out: list[str] = []
    in_tag = False
    for ch in text:
        if ch == "<":
            in_tag = True
        elif ch == ">":
            in_tag = False
        elif not in_tag:
            out.append(ch)
    cleaned = " ".join("".join(out).split())
    return cleaned or None


def parse_rss(
    xml_text: str,
    *,
    source: str,
    tickers: list[str] | None = None,
    feed_url: str | None = None,
    limit: int | None = None,
) -> list[NewsItem]:
    """Parse an RSS 2.0 or Atom feed into :class:`NewsItem` records (UTC timestamps)."""
    try:
        root = ET.fromstring(xml_text.strip())
    except ET.ParseError as exc:
        raise NewsError(f"invalid RSS/Atom XML: {exc}") from exc

    items: list[NewsItem] = []
    tickers = [t.upper() for t in (tickers or [])]

    def text_of(node: ET.Element, *paths: str) -> str | None:
        for path in paths:
            child = node.find(path)
            if child is not None and child.text and child.text.strip():
                return child.text.strip()
        return None

    # --- RSS 2.0 / RDF <item> elements ---
    rss_items = [el for el in root.iter() if el.tag == "item" or el.tag.endswith("}item")]
    for el in rss_items:
        title = text_of(el, "title") or "(untitled)"
        link = text_of(el, "link")
        published = to_utc(text_of(el, "pubDate", "date", "{http://purl.org/dc/elements/1.1/}date"))
        if published is None:
            continue
        summary = _strip_html(text_of(el, "description", "summary"))
        guid = text_of(el, "guid") or link or title
        items.append(
            NewsItem(
                id=_item_id("rss", source, guid),
                source=source,
                url=link,
                published_at=published,
                tickers=list(tickers),
                title=_strip_html(title) or title,
                summary=summary,
                form_type=None,
                accession_no=None,
                materiality=None,
                materiality_reason=None,
            )
        )

    # --- Atom <entry> elements ---
    atom_entries = [el for el in root.iter() if el.tag == f"{ATOM_NS}entry" or el.tag == "entry"]
    for el in atom_entries:
        title = text_of(el, f"{ATOM_NS}title", "title") or "(untitled)"
        link_el = el.find(f"{ATOM_NS}link")
        if link_el is None:
            link_el = el.find("link")
        link = None
        if link_el is not None:
            link = link_el.attrib.get("href") or (link_el.text.strip() if link_el.text else None)
        published = to_utc(
            text_of(
                el,
                f"{ATOM_NS}published",
                f"{ATOM_NS}updated",
                "published",
                "updated",
            )
        )
        if published is None:
            continue
        summary = _strip_html(text_of(el, f"{ATOM_NS}summary", f"{ATOM_NS}content", "summary", "content"))
        guid = text_of(el, f"{ATOM_NS}id", "id") or link or title
        items.append(
            NewsItem(
                id=_item_id("atom", source, guid),
                source=source,
                url=link,
                published_at=published,
                tickers=list(tickers),
                title=_strip_html(title) or title,
                summary=summary,
            )
        )

    items.sort(key=lambda it: it.published_at, reverse=True)
    if limit is not None:
        items = items[:limit]
    _ = feed_url
    return items


@dataclass
class RSSFeed:
    """A configured RSS/Atom feed. ``tickers`` tags items when the feed is ticker-specific."""

    name: str
    url: str
    tickers: list[str] | None = None


def google_news_feeds(
    tickers: list[str], *, suffix: str = "stock OR earnings OR SEC filing"
) -> list[RSSFeed]:
    """Build per-ticker Google News RSS search feeds (live only, no historical archive)."""
    feeds: list[RSSFeed] = []
    for ticker in tickers:
        query = f"{ticker.upper()} {suffix}".replace(" ", "+")
        feeds.append(
            RSSFeed(
                name=f"Google News ({ticker.upper()})",
                url=GOOGLE_NEWS_RSS.format(query=query),
                tickers=[ticker.upper()],
            )
        )
    return feeds


class RSSClient:
    """Fetches and caches RSS/Atom feeds; never touches the network in offline mode.

    Cached raw XML under ``<cache_dir>/news/`` lets tests and replays run offline.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        cache_dir: Path | str | None = None,
        offline: bool = False,
        timeout: float = 30.0,
        cache_ttl_minutes: float = 30.0,
    ) -> None:
        self.settings = settings or get_settings()
        self.cache_dir = Path(cache_dir) if cache_dir is not None else self.settings.cache_dir / "news"
        self.offline = offline
        self.timeout = timeout
        self.cache_ttl_minutes = cache_ttl_minutes
        self.last_error: str | None = None

    def _cache_path(self, url: str) -> Path:
        digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:20]
        return self.cache_dir / f"feed_{digest}.xml"

    def _fresh(self, path: Path) -> bool:
        age_minutes = (time.time() - path.stat().st_mtime) / 60.0
        return age_minutes < self.cache_ttl_minutes

    def fetch(self, url: str, refresh: bool = False) -> str:
        path = self._cache_path(url)
        if path.exists() and (self.offline or (not refresh and self._fresh(path))):
            return path.read_text(encoding="utf-8")
        if self.offline:
            raise NewsError(f"offline mode: no cached feed for {url}")
        try:
            resp = httpx.get(
                url,
                timeout=self.timeout,
                follow_redirects=True,
                headers={
                    "User-Agent": self.settings.sec_user_agent,
                    "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml, */*",
                },
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            if path.exists():
                return path.read_text(encoding="utf-8")  # stale cache fallback
            self.last_error = f"{url}: {exc}"
            raise NewsError(f"feed request failed for {url}: {exc}") from exc
        text = resp.text
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return text


class NewsAggregator:
    """Combines EDGAR 8-K disclosures and RSS feeds into one point-in-time ``NewsProvider``."""

    def __init__(
        self,
        edgar: EdgarProvider | None = None,
        rss_client: RSSClient | None = None,
        rss_feeds: list[RSSFeed] | None = None,
        *,
        offline: bool = False,
    ) -> None:
        self.edgar = edgar
        self.rss_client = rss_client or RSSClient(offline=offline)
        self.rss_feeds = list(rss_feeds or [])

    def get_news(
        self,
        tickers: list[str],
        as_of: datetime | date | None = None,
        since: date | None = None,
        limit: int | None = None,
        *,
        include_edgar: bool = True,
        include_rss: bool = True,
    ) -> list[NewsItem]:
        """All news items for ``tickers`` published at or before ``as_of``, newest first."""
        as_of_dt = as_of_datetime(as_of)
        wanted = [t.upper() for t in tickers]
        collected: list[NewsItem] = []

        if include_edgar and self.edgar is not None:
            for ticker in wanted:
                try:
                    collected.extend(self.edgar.eight_k_news(ticker, as_of=as_of_dt, since=since, limit=200))
                except Exception as exc:  # noqa: BLE001 — one bad source must not kill the digest
                    _ = exc

        if include_rss:
            for feed in self.rss_feeds:
                if feed.tickers:
                    feed_tickers = [t for t in feed.tickers if t.upper() in wanted]
                    if not feed_tickers:
                        continue
                else:
                    feed_tickers = wanted
                try:
                    xml_text = self.rss_client.fetch(feed.url)
                    parsed = parse_rss(xml_text, source=feed.name, tickers=feed_tickers, feed_url=feed.url)
                except NewsError:
                    continue
                collected.extend(parsed)

        # Strict point-in-time filter: drop anything after as_of or before since.
        in_window = [
            it
            for it in collected
            if it.published_at.astimezone(UTC) <= as_of_dt
            and (since is None or it.published_at.astimezone(UTC).date() >= since)
        ]
        deduped: dict[str, NewsItem] = {}
        for it in in_window:
            deduped.setdefault(it.id, it)
        ordered = sorted(deduped.values(), key=lambda it: it.published_at, reverse=True)
        if limit is not None:
            ordered = ordered[:limit]
        return ordered


def news_item_to_dict(item: NewsItem) -> dict[str, Any]:
    """JSON-ready representation (used for fixtures)."""
    return json.loads(item.model_dump_json())


__all__ = [
    "GOOGLE_NEWS_RSS",
    "NewsAggregator",
    "NewsError",
    "RSSClient",
    "RSSFeed",
    "as_of_datetime",
    "google_news_feeds",
    "parse_rss",
    "to_utc",
]
