"""Stock quote tool — latest price for a ticker via Yahoo Finance's chart API.

No API key, stdlib only (urllib + json). Tries query1 then query2.
Registered through the normal ToolRegistry path; see patches/0001-*.patch for
the single registration line in src/ultron/tools/__init__.py.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from ultron.core.registry import ToolRegistry
from ultron.core.types import ToolResult
from ultron.tools._stubs import BaseTool, ToolSpec

_TICKER_RE = re.compile(r"^[A-Za-z0-9.\-^=]{1,12}$")
_HOSTS = ("https://query1.finance.yahoo.com", "https://query2.finance.yahoo.com")
_PATH = "/v8/finance/chart/{sym}?range=1d&interval=1d"
_UA = "Mozilla/5.0 (X11; Linux x86_64) ultron-stock-quote/0.2"


@ToolRegistry.register("stock_quote")
class StockQuoteTool(BaseTool):
    """Latest price, day range and previous close. Reads only; safe to auto-run."""

    tool_id = "stock_quote"
    is_local = False

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="stock_quote",
            description=(
                "Get the latest price, daily change, day high/low and volume for a "
                "stock, ETF or index ticker (e.g. NVDA, AAPL, ^GSPC). Use for price "
                "checks and market questions. Returns one line plus the company name."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Ticker symbol, e.g. NVDA or AAPL",
                    }
                },
                "required": ["ticker"],
            },
            category="finance",
            cost_estimate=0.0,
            latency_estimate=1.0,
            timeout_seconds=15.0,
            requires_confirmation=False,
        )

    def _fetch(self, sym: str) -> dict[str, Any]:
        path = _PATH.format(sym=urllib.parse.quote(sym, safe="^=.-"))
        last_exc: Exception | None = None
        for host in _HOSTS:
            req = urllib.request.Request(host + path, headers={"User-Agent": _UA})
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    return json.loads(resp.read().decode("utf-8", errors="replace"))
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    raise LookupError(f"unknown symbol {sym}") from exc
                last_exc = exc
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                last_exc = exc
        raise ConnectionError(str(last_exc) if last_exc else "no host reachable")

    def execute(self, ticker: str = "", **_: Any) -> ToolResult:
        sym = (ticker or "").strip().upper()
        if not sym or not _TICKER_RE.match(sym):
            return ToolResult(
                tool_name="stock_quote",
                content=f"Invalid ticker: {ticker!r}",
                success=False,
            )

        try:
            payload = self._fetch(sym)
        except LookupError:
            return ToolResult(
                tool_name="stock_quote",
                content=f"No quote found for {sym} (unknown symbol).",
                success=False,
            )
        except ConnectionError as exc:
            return ToolResult(
                tool_name="stock_quote",
                content=f"Quote lookup failed for {sym}: {exc}",
                success=False,
            )

        try:
            results = (payload.get("chart") or {}).get("result") or []
            meta = results[0]["meta"]
            price = float(meta["regularMarketPrice"])
        except (IndexError, KeyError, TypeError, ValueError):
            return ToolResult(
                tool_name="stock_quote",
                content=f"No quote available for {sym} (market closed or symbol unsupported).",
                success=False,
            )

        prev = meta.get("chartPreviousClose") or meta.get("previousClose")
        change = ""
        if isinstance(prev, (int, float)) and prev:
            pct = (price - prev) / prev * 100.0
            sign = "+" if pct >= 0 else ""
            change = f", {sign}{pct:.2f}% vs prev close {prev:g}"
        high, low = meta.get("regularMarketDayHigh"), meta.get("regularMarketDayLow")
        vol = meta.get("regularMarketVolume")
        name = meta.get("shortName") or meta.get("longName") or sym
        parts = [f"{sym} ({name}): {price:g}{change}"]
        if isinstance(high, (int, float)) and isinstance(low, (int, float)):
            parts.append(f"day range {low:g}-{high:g}")
        if isinstance(vol, (int, float)) and vol:
            parts.append(f"volume {vol:,.0f}")
        return ToolResult(
            tool_name="stock_quote",
            content="; ".join(parts),
            success=True,
            metadata={
                "ticker": sym,
                "price": price,
                "currency": meta.get("currency", ""),
            },
        )
