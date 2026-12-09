"""Market Pulse: crypto prices + news sentiment pipeline.

Fetches live prices (CoinGecko), pulls recent headlines per asset (Google News
RSS), scores them with VADER, merges everything into one table, and exports
CSV + JSON.
"""
from __future__ import annotations

import argparse
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote_plus

import pandas as pd
import requests
from tabulate import tabulate
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

COINGECKO_URL = "https://api.coingecko.com/api/v3/simple/price"
NEWS_URL = "https://news.google.com/rss/search?q={query}+when:1d&hl=en-US&gl=US&ceid=US:en"
HEADERS = {"User-Agent": "market-pulse-pipeline/1.0"}
DEFAULT_COINS = ("bitcoin", "ethereum", "solana")

# VADER is tuned for social media, so it misses common market vocabulary.
FINANCE_LEXICON = {
    "surge": 2.5, "surges": 2.5, "surged": 2.5, "rally": 2.2, "rallies": 2.2,
    "soar": 2.5, "soars": 2.5, "record": 1.5, "breakout": 2.0, "bullish": 2.5,
    "inflows": 1.5, "gains": 1.8, "adoption": 1.5, "approval": 1.5,
    "plunge": -2.8, "plunges": -2.8, "crash": -3.0, "crashes": -3.0, "tumble": -2.3,
    "tumbles": -2.3, "bearish": -2.5, "hack": -2.8, "hacked": -3.0, "outflows": -1.5,
    "selloff": -2.5, "liquidation": -2.2, "liquidations": -2.2, "lawsuit": -2.0,
    "ban": -2.2, "bans": -2.2, "fraud": -3.0, "delay": -1.5, "delays": -1.5,
}

# Used only if the live news feed is unreachable. Flagged as "sample" in output.
SAMPLE_HEADLINES = {
    "bitcoin": ["Bitcoin breaks resistance as institutional inflows hit record highs."],
    "ethereum": ["Ethereum developers delay upgrade amid security concerns."],
    "solana": ["Solana ecosystem sees surge in active daily DEX volume."],
}


def get_with_retry(url, params=None, retries=3, backoff=2.0):
    """GET with simple exponential backoff (handles CoinGecko 429 rate limits)."""
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=10)
            if resp.status_code == 429 and attempt < retries:
                time.sleep(backoff ** attempt)
                continue
            resp.raise_for_status()
            return resp
        except requests.RequestException:
            if attempt == retries:
                raise
            time.sleep(backoff ** attempt)


def fetch_crypto_prices(coin_ids=DEFAULT_COINS) -> pd.DataFrame:
    """Price, 24h change and 24h volume. Values stay numeric."""
    params = {
        "ids": ",".join(coin_ids),
        "vs_currencies": "usd",
        "include_24hr_change": "true",
        "include_24hr_vol": "true",
    }
    data = get_with_retry(COINGECKO_URL, params=params).json()
    records = [
        {
            "asset_id": coin,
            "Asset": coin.capitalize(),
            "Price (USD)": info["usd"],
            "24h Change (%)": round(info.get("usd_24h_change") or 0.0, 2),
            "24h Volume (USD)": round(info.get("usd_24h_vol") or 0.0),
        }
        for coin, info in data.items()
    ]
    return pd.DataFrame(records)


def fetch_headlines(asset_id: str, limit: int = 8) -> list[str]:
    """Recent headlines for an asset from the Google News RSS feed (no API key)."""
    url = NEWS_URL.format(query=quote_plus(f"{asset_id} crypto"))
    root = ET.fromstring(get_with_retry(url).content)
    titles = [item.findtext("title") for item in root.findall("./channel/item")]
    return [t for t in titles if t][:limit]


def label_sentiment(compound: float) -> str:
    if compound >= 0.05:
        return "Bullish"
    if compound <= -0.05:
        return "Bearish"
    return "Neutral"


def score_headlines(headlines_by_asset: dict, source: str = "live") -> pd.DataFrame:
    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update(FINANCE_LEXICON)
    rows = []
    for asset_id, headlines in headlines_by_asset.items():
        for headline in headlines:
            compound = analyzer.polarity_scores(headline)["compound"]
            rows.append(
                {
                    "asset_id": asset_id,
                    "Headline": headline,
                    "Compound Score": compound,
                    "Sentiment": label_sentiment(compound),
                    "Source": source,
                }
            )
    return pd.DataFrame(rows)


def summarize_sentiment(df_sentiment: pd.DataFrame) -> pd.DataFrame:
    """Average sentiment per asset."""
    if df_sentiment.empty:
        return pd.DataFrame(columns=["asset_id", "Avg Sentiment", "Headlines", "Sentiment"])
    summary = (
        df_sentiment.groupby("asset_id")["Compound Score"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "Avg Sentiment", "count": "Headlines"})
    )
    summary["Avg Sentiment"] = summary["Avg Sentiment"].round(3)
    summary["Sentiment"] = summary["Avg Sentiment"].map(label_sentiment)
    return summary


def merge_market_data(df_prices: pd.DataFrame, df_summary: pd.DataFrame) -> pd.DataFrame:
    return df_prices.merge(df_summary, on="asset_id", how="left").drop(columns="asset_id")


def display_table(df: pd.DataFrame) -> str:
    """Format for the terminal only; the underlying data stays numeric."""
    out = df.copy()
    for col, fmt in {"Price (USD)": "${:,.2f}", "24h Volume (USD)": "${:,.0f}"}.items():
        if col in out:
            out[col] = out[col].map(fmt.format)
    return tabulate(out, headers="keys", tablefmt="grid", showindex=False)


def export(df_prices, df_sentiment, df_market, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df_prices.to_csv(out_dir / "live_prices.csv", index=False)
    df_sentiment.to_csv(out_dir / "headline_sentiment.csv", index=False)
    df_market.to_csv(out_dir / "market_summary.csv", index=False)
    df_market.assign(fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds")).to_json(
        out_dir / "market_summary.json", orient="records", indent=2
    )


def run_pipeline(coins=DEFAULT_COINS, limit=8, out_dir="output") -> pd.DataFrame:
    print("\n=== MARKET PULSE DATA PIPELINE ===")

    try:
        df_prices = fetch_crypto_prices(coins)
    except requests.RequestException as e:
        raise SystemExit(f"[!] Could not fetch prices: {e}")

    headlines, source = {}, "live"
    for coin in df_prices["asset_id"]:
        try:
            headlines[coin] = fetch_headlines(coin, limit)
        except (requests.RequestException, ET.ParseError) as e:
            print(f"[!] News feed failed for {coin} ({e}); using sample headlines.")
            headlines[coin] = SAMPLE_HEADLINES.get(coin, [])
            source = "sample"

    df_sentiment = score_headlines(headlines, source)
    df_market = merge_market_data(df_prices, summarize_sentiment(df_sentiment))

    print("\n--- Market Summary (price + sentiment) ---")
    print(display_table(df_market))
    if not df_sentiment.empty:
        print("\n--- Latest Headlines ---")
        top = df_sentiment.drop(columns=["Source"]).copy()
        top["Headline"] = top["Headline"].str.slice(0, 70)
        print(tabulate(top.head(10), headers="keys", tablefmt="grid", showindex=False))

    export(df_prices.drop(columns="asset_id"), df_sentiment, df_market, Path(out_dir))
    print(f"\n[+] Exported CSV + JSON to ./{out_dir}/")
    return df_market


def main():
    parser = argparse.ArgumentParser(description="Crypto price + news sentiment pipeline")
    parser.add_argument("--coins", nargs="+", default=list(DEFAULT_COINS),
                        help="CoinGecko coin ids, e.g. bitcoin ethereum dogecoin")
    parser.add_argument("--limit", type=int, default=8, help="headlines per asset")
    parser.add_argument("--out", default="output", help="output directory")
    args = parser.parse_args()
    run_pipeline(args.coins, args.limit, args.out)


if __name__ == "__main__":
    main()
