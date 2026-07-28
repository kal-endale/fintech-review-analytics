"""Unit tests for sentiment interpretation and thematic analysis."""

import pandas as pd

from src.nlp_analysis import (
    add_review_ids,
    classify_theme,
    extract_tfidf_keywords,
    interpret_sentiment_output,
    tokenize_text,
)


def test_positive_sentiment_interpretation() -> None:
    result = interpret_sentiment_output(
        {"label": "POSITIVE", "score": 0.96}
    )

    assert result["sentiment_label"] == "positive"
    assert result["sentiment_polarity"] == 0.96


def test_negative_sentiment_interpretation() -> None:
    result = interpret_sentiment_output(
        {"label": "NEGATIVE", "score": 0.91}
    )

    assert result["sentiment_label"] == "negative"
    assert result["sentiment_polarity"] == -0.91


def test_low_confidence_prediction_becomes_neutral() -> None:
    result = interpret_sentiment_output(
        {"label": "POSITIVE", "score": 0.63},
        neutral_threshold=0.70,
    )

    assert result["sentiment_label"] == "neutral"
    assert result["sentiment_polarity"] == 0.0


def test_review_ids_are_stable_and_unique() -> None:
    data = pd.DataFrame(
        {
            "bank": ["CBE", "Dashen"],
            "date": ["2026-01-01", "2026-01-02"],
            "review": ["Good application", "Fast transfer"],
        }
    )

    first_result = add_review_ids(data)
    second_result = add_review_ids(data)

    assert first_result["review_id"].is_unique
    assert (
        first_result["review_id"].tolist()
        == second_result["review_id"].tolist()
    )


def test_tokenization_removes_stop_words() -> None:
    tokens = tokenize_text(
        "The transfer was very slow and the application failed."
    )

    assert "the" not in tokens
    assert "and" not in tokens
    assert "transfer" in tokens
    assert "slow" in tokens
    assert "failed" in tokens


def test_login_error_theme() -> None:
    theme, keywords = classify_theme(
        "I cannot login because my OTP is never received."
    )

    assert theme == "Account Access & Authentication"
    assert "login" in keywords
    assert "otp" in keywords


def test_slow_transfer_theme() -> None:
    theme, keywords = classify_theme(
        "The money transfer is very slow and frequently pending."
    )

    assert theme == "Transaction Performance & Reliability"
    assert "transfer" in keywords
    assert "slow" in keywords


def test_feature_request_theme() -> None:
    theme, keywords = classify_theme(
        "Please add transaction receipt and dark mode features."
    )

    assert theme == "Features & Functionality"
    assert "receipt" in keywords
    assert "dark mode" in keywords


def test_tfidf_keywords_are_extracted_by_bank() -> None:
    data = pd.DataFrame(
        {
            "bank": ["CBE", "CBE", "Dashen", "Dashen"],
            "review": [
                "Transfer failed and transfer pending",
                "Transfer is slow and failed",
                "Login error and OTP problem",
                "Login failed because OTP missing",
            ],
        }
    )

    keywords = extract_tfidf_keywords(
        data,
        top_n=5,
        min_document_frequency=1,
    )

    assert not keywords.empty
    assert set(keywords["bank"]) == {"CBE", "Dashen"}
    assert keywords.groupby("bank").size().eq(5).all()

def test_identical_reviews_receive_unique_stable_ids() -> None:
    data = pd.DataFrame(
        {
            "bank": ["CBE", "CBE", "CBE"],
            "date": [
                "2026-01-01",
                "2026-01-01",
                "2026-01-01",
            ],
            "review": [
                "Good app",
                "Good app",
                "Good app",
            ],
        }
    )

    first_result = add_review_ids(data)
    second_result = add_review_ids(data)

    assert first_result["review_id"].is_unique
    assert first_result["review_id"].tolist() == (
        second_result["review_id"].tolist()
    )
    assert "occurrence_2" in first_result.loc[1, "review_id"]
    assert "occurrence_3" in first_result.loc[2, "review_id"]