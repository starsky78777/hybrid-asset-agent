from datetime import datetime, timedelta, timezone
import json
import logging
import os
import time
from pathlib import Path
from typing import Dict

import ccxt
import httpx
import pandas as pd

logger = logging.getLogger("hybrid-trade-agent.feeds")

CACHE_DIR = Path("/app/data/cache")


class MarketDataError(RuntimeError):
    """Raised when market data is missing, malformed, or stale."""


def _cache_path(symbol: str, venue: str) -> Path:
    safe_sym = symbol.replace("/", "_").replace(":", "_").lower()
    return CACHE_DIR / f"{venue}_{safe_sym}.json"


def _save_cache(symbol: str, venue: str, series: pd.Series) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "dates": [d.strftime("%Y-%m-%d") for d in series.index],
        "closes": [float(v) for v in series.values],
    }
    tmp = _cache_path(symbol, venue).with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    tmp.replace(_cache_path(symbol, venue))


def _load_cache(symbol: str, venue: str, max_age_days: int = 30) -> pd.Series | None:
    path = _cache_path(symbol, venue)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        dates = pd.to_datetime(payload["dates"], utc=True).normalize()
        series = pd.Series(payload["closes"], index=dates, dtype=float).sort_index()
        series = series[~series.index.duplicated(keep="last")]
        if series.empty:
            return None
        last_ts = series.index[-1].to_pydatetime().replace(tzinfo=timezone.utc)
        age_days = (datetime.now(timezone.utc) - last_ts).total_seconds() / 86400.0
        if age_days > max_age_days:
            return None
        return series
    except Exception:
        return None


def _fetch_crypto_closes(symbol: str, lookback_days: int, exchange_id: str) -> pd.Series:
    exchange_cls = getattr(ccxt, exchange_id, None)
    if exchange_cls is None:
        raise MarketDataError(f"Unsupported CCXT exchange: {exchange_id}")

    exchange = exchange_cls({"enableRateLimit": True})
    exchange.load_markets()

    candidate_symbols = [symbol]
    if symbol.endswith("/USD"):
        candidate_symbols.append(symbol[:-4] + "/USDT")

    chosen_symbol = next((s for s in candidate_symbols if s in exchange.markets), None)
    if chosen_symbol is None:
        raise MarketDataError(f"Symbol {symbol} (tried {candidate_symbols}) not found on {exchange_id}")

    limit = max(lookback_days + 40, 90)
    ohlcv = exchange.fetch_ohlcv(chosen_symbol, timeframe="1d", limit=limit)
    if not ohlcv:
        raise MarketDataError(f"Empty OHLCV returned for {chosen_symbol} on {exchange_id}")

    df = pd.DataFrame(ohlcv, columns=["ts_ms", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True).dt.normalize()
    series = df.drop_duplicates("date").set_index("date")["close"].astype(float).sort_index()
    return series


def _fetch_stock_closes_alphavantage(symbol: str, lookback_days: int, api_key: str) -> pd.Series:
    url = "https://www.alphavantage.co/query"
    params = {"function": "TIME_SERIES_DAILY", "symbol": symbol, "outputsize": "compact", "apikey": api_key}
    with httpx.Client(timeout=20.0) as client:
        resp = client.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()

    if "Note" in data or "Information" in data:
        msg = data.get("Note") or data.get("Information")
        raise MarketDataError(f"Alpha Vantage throttle/notice for {symbol}: {msg}")

    ts_block = data.get("Time Series (Daily)")
    if not isinstance(ts_block, dict) or not ts_block:
        raise MarketDataError(f"Alpha Vantage missing daily series for {symbol}: {list(data.keys())}")

    rows = []
    for date_str, ohlc in ts_block.items():
        if "4. close" in ohlc:
            rows.append((pd.to_datetime(date_str, utc=True).normalize(), float(ohlc["4. close"])))
    if not rows:
        raise MarketDataError(f"No close prices parsed for {symbol}")

    series = pd.Series(dict(rows), dtype=float).sort_index()
    cutoff = datetime.now(timezone.utc) - timedelta(days=max(lookback_days * 3, 150))
    return series[series.index >= pd.Timestamp(cutoff)]


def _fetch_stock_closes_yahoo(symbol: str, lookback_days: int) -> pd.Series:
    hosts = ["https://query1.finance.yahoo.com", "https://query2.finance.yahoo.com"]
    params = {"range": "6mo", "interval": "1d", "includePrePost": "false"}
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/127.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
    }

    last_exc: Exception | None = None
    for idx, host in enumerate(hosts):
        if idx > 0:
            time.sleep(2.0)
        url = f"{host}/v8/finance/chart/{symbol}"
        try:
            with httpx.Client(timeout=15.0, headers=headers, follow_redirects=True) as client:
                resp = client.get(url, params=params)
                resp.raise_for_status()
                payload = resp.json()

            chart = payload.get("chart", {})
            if chart.get("error"):
                raise MarketDataError(f"Yahoo chart error for {symbol}: {chart['error']}")

            results = chart.get("result") or []
            if not results:
                raise MarketDataError(f"Empty Yahoo chart result for {symbol}")

            timestamps = results[0].get("timestamp") or []
            quotes = ((results[0].get("indicators") or {}).get("quote") or [{}])[0]
            closes = quotes.get("close") or []
            if not timestamps or not closes:
                raise MarketDataError(f"Missing timestamp/close arrays for {symbol}")

            df = pd.DataFrame({"ts": timestamps, "close": closes}).dropna(subset=["close"])
            df["date"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.normalize()
            series = df.drop_duplicates("date").set_index("date")["close"].astype(float).sort_index()
            cutoff = datetime.now(timezone.utc) - timedelta(days=max(lookback_days * 3, 150))
            return series[series.index >= pd.Timestamp(cutoff)]
        except Exception as exc:
            last_exc = exc

    raise MarketDataError(f"Yahoo endpoints failed for {symbol}: {last_exc}") from last_exc


def fetch_daily_closes(
    assets_cfg: Dict[str, dict],
    lookback_days: int = 30,
    max_staleness_days: int = 10,
) -> Dict[str, pd.Series]:
    """Fetches and validates daily closing price series for all configured assets."""
    exchange_id = os.getenv("CRYPTO_EXCHANGE_ID", "binance")
    av_key = os.getenv("ALPHAVANTAGE_API_KEY", "").strip()
    use_av = bool(av_key and not av_key.startswith("your_"))
    now_utc = datetime.now(timezone.utc)
    closes_by_asset: Dict[str, pd.Series] = {}

    for i, (symbol, meta) in enumerate(assets_cfg.items()):
        venue = meta.get("venue", "alpaca_stock")
        series: pd.Series | None = None
        try:
            if venue == "ccxt_crypto":
                series = _fetch_crypto_closes(symbol, lookback_days, exchange_id)
            elif venue in ("alpaca_stock", "yahoo_etf"):
                if i > 0:
                    time.sleep(13.0 if use_av else 2.5)
                if use_av:
                    series = _fetch_stock_closes_alphavantage(symbol, lookback_days, av_key)
                else:
                    series = _fetch_stock_closes_yahoo(symbol, lookback_days)
            else:
                raise MarketDataError(f"Unsupported venue {venue!r} for {symbol}")
            _save_cache(symbol, venue, series)
        except Exception as exc:
            cached = _load_cache(symbol, venue)
            if cached is not None:
                logger.warning("Live feed failed for %s (%s); using cached series: %s", symbol, venue, exc)
                series = cached
            else:
                raise MarketDataError(f"Failed fetching {symbol} ({venue}): {exc}") from exc

        min_required = max(lookback_days + 2, 15)
        if len(series) < min_required:
            raise MarketDataError(
                f"Insufficient history for {symbol}: got {len(series)} bars, need >= {min_required}"
            )

        last_ts = series.index[-1].to_pydatetime()
        if last_ts.tzinfo is None:
            last_ts = last_ts.replace(tzinfo=timezone.utc)
        age_days = (now_utc - last_ts).total_seconds() / 86400.0
        if age_days > max_staleness_days:
            raise MarketDataError(
                f"Stale data for {symbol}: last bar age is {age_days:.1f}d (> {max_staleness_days}d)"
            )

        closes_by_asset[symbol] = series
        logger.info(
            "Fetched %s (%s): %d daily bars, latest=%.4f on %s",
            symbol,
            venue,
            len(series),
            float(series.iloc[-1]),
            series.index[-1].strftime("%Y-%m-%d"),
        )

    return closes_by_asset
