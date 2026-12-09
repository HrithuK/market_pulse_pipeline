# Market Pulse: Crypto Price & News Sentiment Pipeline

A Python CLI that pulls live crypto market data, fetches recent news headlines for each asset, scores them with NLP sentiment analysis, and merges everything into one analytics table exported as CSV and JSON.

## What it does

1. **Prices:** fetches price, 24h change, and 24h volume from the [CoinGecko API](https://www.coingecko.com/en/api) (with retry/backoff for rate limits).
2. **News:** pulls recent headlines per asset from the Google News RSS feed (no API key needed).
3. **Sentiment:** scores each headline with [VADER](https://github.com/cjhutto/vaderSentiment), extended with a small finance lexicon (surge, hacked, inflows, etc.), and labels it Bullish / Neutral / Bearish.
4. **Merge:** averages sentiment per asset and joins it to the price table with pandas.
5. **Export:** writes `live_prices.csv`, `headline_sentiment.csv`, `market_summary.csv`, and `market_summary.json` to `output/`.

## Quick start

```bash
git clone https://github.com/<your-username>/market_pulse_pipeline.git
cd market_pulse_pipeline
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Options:

```bash
python main.py --coins bitcoin ethereum dogecoin --limit 5 --out results
```

Run the tests:

```bash
pip install pytest && pytest
```

## Example output

```
+----------+-------------+------------------+--------------------+-----------------+-------------+
| Asset    | Price (USD) |   24h Change (%) | 24h Volume (USD)   |   Avg Sentiment | Sentiment   |
+==========+=============+==================+====================+=================+=============+
| Bitcoin  | $67,123.50  |             1.23 | $25,000,000,000    |           0.412 | Bullish     |
```

*(Replace with a real screenshot of your own run.)*

## Design notes

- Prices stay numeric in the DataFrame and are formatted only for display, so the CSV/JSON are analysis-ready.
- If the news feed is unreachable, the pipeline falls back to sample headlines and marks them `sample` in the `Source` column, so demo data is never passed off as live.
- Network calls use a shared retry helper, and only `requests` exceptions are caught.

## Limitations

- VADER is a lexicon-based model; it is fast and transparent but misses sarcasm and context. A finance-tuned model (e.g. FinBERT) would be a natural upgrade.
- Sentiment is a rough signal, not financial advice or a trading indicator.
- CoinGecko's free tier is rate-limited.

## Roadmap

- [ ] Stock tickers (e.g. via yfinance)
- [ ] FinBERT sentiment option
- [ ] Scheduled runs + history over time
- [ ] Charts of price vs. sentiment

## Tech stack

Python 3.10+, pandas, requests, vaderSentiment, tabulate, pytest
