"""Fetch submissions (filing history) for every watchlist ticker into the EDGAR cache."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from copilot.config import DEFAULT_WATCHLIST  # noqa: E402
from copilot.ingest.edgar import EdgarClient, EdgarProvider  # noqa: E402


def main() -> None:
    client = EdgarClient(min_interval=0.3)
    provider = EdgarProvider(client)
    for ticker in DEFAULT_WATCHLIST:
        for cik in provider.candidate_ciks(ticker):
            path = client.cache_dir / f"submissions_CIK{cik}.json"
            if path.exists():
                print(f"{ticker}: cached submissions CIK {cik}")
                continue
            for attempt in range(5):
                try:
                    sub = client.submissions(cik, refresh=True)
                    recent = sub.get("filings", {}).get("recent", {})
                    print(
                        f"{ticker}: fetched submissions CIK {cik} name={sub.get('name')!r} recent={len(recent.get('form', []))}"
                    )
                    break
                except Exception as exc:  # noqa: BLE001
                    print(f"{ticker}: CIK {cik} attempt {attempt + 1} failed: {exc}")
                    time.sleep(3 * (attempt + 1))
            else:
                print(f"{ticker}: CIK {cik} FAILED")


if __name__ == "__main__":
    main()
