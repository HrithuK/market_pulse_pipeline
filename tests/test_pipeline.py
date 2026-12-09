import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import main


def test_label_sentiment_thresholds():
    assert main.label_sentiment(0.5) == "Bullish"
    assert main.label_sentiment(-0.5) == "Bearish"
    assert main.label_sentiment(0.0) == "Neutral"


def test_prices_stay_numeric_and_merge_works():
    prices = pd.DataFrame(
        [{"asset_id": "bitcoin", "Asset": "Bitcoin", "Price (USD)": 67000.0}]
    )
    sentiment = main.score_headlines({"bitcoin": ["Bitcoin surges to record high, investors thrilled"]})
    merged = main.merge_market_data(prices, main.summarize_sentiment(sentiment))
    assert pd.api.types.is_numeric_dtype(merged["Price (USD)"])
    assert merged.loc[0, "Sentiment"] == "Bullish"
    assert merged.loc[0, "Headlines"] == 1


def test_display_formats_without_mutating_data():
    df = pd.DataFrame([{"Asset": "Bitcoin", "Price (USD)": 67000.5}])
    assert "$67,000.50" in main.display_table(df)
    assert df.loc[0, "Price (USD)"] == 67000.5


def test_finance_lexicon_catches_market_words():
    df = main.score_headlines({"bitcoin": [
        "Bitcoin surges as ETF inflows hit record",
        "Crypto exchange hacked, millions stolen",
    ]})
    assert list(df["Sentiment"]) == ["Bullish", "Bearish"]
