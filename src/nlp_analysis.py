"""Sentiment classification, text processing, and theme analysis."""

import hashlib
import re
import unicodedata
from typing import Any, Sequence

import numpy as np
import pandas as pd
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    TfidfVectorizer,
)

MODEL_NAME = (
    "distilbert/"
    "distilbert-base-uncased-finetuned-sst-2-english"
)

TOKENIZER = RegexpTokenizer(r"[A-Za-z][A-Za-z']+")

THEME_KEYWORDS = {
    "Account Access & Authentication": [
        "login",
        "log in",
        "sign in",
        "otp",
        "pin",
        "password",
        "fingerprint",
        "biometric",
        "register",
        "registration",
        "activation",
        "verify",
        "verification",
        "authentication",
        "access account",
        "locked",
        "unlock",
    ],
    "Transaction Performance & Reliability": [
        "transfer",
        "transaction",
        "payment",
        "send money",
        "receive money",
        "pending",
        "failed",
        "fail",
        "slow",
        "loading",
        "crash",
        "crashes",
        "freeze",
        "freezes",
        "frozen",
        "error",
        "network",
        "server",
        "timeout",
        "balance",
        "debited",
        "credited",
    ],
    "User Experience & General Satisfaction": [
        "easy",
        "easy to use",
        "user friendly",
        "interface",
        "ui",
        "design",
        "navigation",
        "simple",
        "smooth",
        "convenient",
        "good app",
        "great app",
        "best app",
        "bad app",
        "update",
        "version",
    ],
    "Customer Support & Service": [
        "support",
        "customer service",
        "call center",
        "help desk",
        "complaint",
        "branch",
        "contact",
        "response",
        "respond",
        "resolve",
        "resolved",
        "assistance",
    ],
    "Features & Functionality": [
        "feature",
        "add",
        "bill",
        "airtime",
        "statement",
        "notification",
        "history",
        "loan",
        "card",
        "exchange rate",
        "qr",
        "beneficiary",
        "budget",
        "receipt",
        "language",
        "dark mode",
        "screenshot",
    ],
}

DEFAULT_THEME = "User Experience & General Satisfaction"


def normalize_text(text: Any) -> str:
    """Normalize Unicode, whitespace, and letter case."""

    if text is None or pd.isna(text):
        return ""

    normalized = unicodedata.normalize("NFKC", str(text))
    normalized = normalized.lower()
    normalized = re.sub(r"[^a-z0-9']+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)

    return normalized.strip()


def tokenize_text(text: Any) -> list[str]:
    """
    Tokenize text and remove English stop words.

    RegexpTokenizer does not require downloading external NLTK resources.
    """

    normalized = normalize_text(text)
    tokens = TOKENIZER.tokenize(normalized)

    return [
        token
        for token in tokens
        if len(token) > 1 and token not in ENGLISH_STOP_WORDS
    ]


def create_review_id(bank: str, date: str, review: str) -> str:
    """Generate a stable anonymous review ID from existing fields."""

    value = f"{bank}|{date}|{review}".encode("utf-8")
    digest = hashlib.sha256(value).hexdigest()[:20]

    return f"review_{digest}"


def add_review_ids(data: pd.DataFrame) -> pd.DataFrame:
    """
    Add stable analytical review IDs.

    Reviews with identical bank, date, and text are retained as separate
    observations and assigned deterministic occurrence suffixes.
    """

    required = {"bank", "date", "review"}
    missing = required.difference(data.columns)

    if missing:
        raise ValueError(
            f"Cannot create review IDs. Missing columns: {sorted(missing)}"
        )

    result = data.copy()

    base_ids = [
        create_review_id(bank, date, review)
        for bank, date, review in zip(
            result["bank"],
            result["date"],
            result["review"],
        )
    ]

    occurrence_counts: dict[str, int] = {}
    unique_ids: list[str] = []

    for base_id in base_ids:
        occurrence_number = occurrence_counts.get(base_id, 0)
        occurrence_counts[base_id] = occurrence_number + 1

        if occurrence_number == 0:
            unique_id = base_id
        else:
            unique_id = (
                f"{base_id}_occurrence_{occurrence_number + 1}"
            )

        unique_ids.append(unique_id)

    result.insert(0, "review_id", unique_ids)

    if result["review_id"].duplicated().any():
        raise RuntimeError(
            "Review ID disambiguation failed to create unique IDs."
        )

    return result


def interpret_sentiment_output(
    output: dict[str, Any],
    neutral_threshold: float = 0.70,
) -> dict[str, float | str]:
    """
    Convert a binary model output into positive, negative, or neutral.

    DistilBERT SST-2 is a binary classifier. A prediction below the
    confidence threshold is treated as neutral/uncertain.
    """

    if not 0.50 <= neutral_threshold <= 1.00:
        raise ValueError(
            "neutral_threshold must be between 0.50 and 1.00."
        )

    confidence = float(output["score"])
    raw_label = str(output["label"]).upper()

    if raw_label in {"POSITIVE", "LABEL_1"}:
        binary_label = "positive"
    elif raw_label in {"NEGATIVE", "LABEL_0"}:
        binary_label = "negative"
    else:
        raise ValueError(f"Unexpected sentiment label: {raw_label}")

    if confidence < neutral_threshold:
        final_label = "neutral"
        polarity = 0.0
    elif binary_label == "positive":
        final_label = "positive"
        polarity = confidence
    else:
        final_label = "negative"
        polarity = -confidence

    return {
        "sentiment_label": final_label,
        "sentiment_score": round(confidence, 6),
        "sentiment_polarity": round(polarity, 6),
        "model_label": binary_label,
    }


def run_sentiment_analysis(
    texts: Sequence[str],
    neutral_threshold: float = 0.70,
    batch_size: int = 16,
    chunk_size: int = 128,
) -> pd.DataFrame:
    """Run batched DistilBERT sentiment inference on review text."""

    if not texts:
        return pd.DataFrame(
            columns=[
                "sentiment_label",
                "sentiment_score",
                "sentiment_polarity",
                "model_label",
            ]
        )

    # Imported inside the function so unit tests do not load the model.
    import torch
    from transformers import pipeline

    device = 0 if torch.cuda.is_available() else -1
    device_name = "GPU" if device == 0 else "CPU"

    print(f"Loading {MODEL_NAME}")
    print(f"Inference device: {device_name}")

    classifier = pipeline(
        task="text-classification",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        device=device,
    )

    interpreted_results: list[dict[str, float | str]] = []
    total = len(texts)

    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        text_chunk = list(texts[start:end])

        model_outputs = classifier(
            text_chunk,
            batch_size=batch_size,
            truncation=True,
            max_length=512,
        )

        interpreted_results.extend(
            interpret_sentiment_output(
                output,
                neutral_threshold=neutral_threshold,
            )
            for output in model_outputs
        )

        print(f"Sentiment progress: {end}/{total}")

    return pd.DataFrame(interpreted_results)


def _keyword_present(text: str, keyword: str) -> bool:
    """Check for a complete keyword or phrase match."""

    pattern = rf"(?<!\w){re.escape(keyword)}(?!\w)"
    return bool(re.search(pattern, text))


def classify_theme(text: Any) -> tuple[str, str]:
    """
    Assign one business theme based on weighted keyword matches.

    Phrase matches receive weight 2 and individual-word matches weight 1.
    Dictionary order resolves ties consistently.
    """

    normalized = normalize_text(text)
    theme_matches: dict[str, list[str]] = {}
    theme_scores: dict[str, int] = {}

    for theme, keywords in THEME_KEYWORDS.items():
        matched = [
            keyword
            for keyword in keywords
            if _keyword_present(normalized, keyword)
        ]

        theme_matches[theme] = matched
        theme_scores[theme] = sum(
            2 if " " in keyword else 1 for keyword in matched
        )

    best_theme = max(theme_scores, key=theme_scores.get)

    if theme_scores[best_theme] == 0:
        return DEFAULT_THEME, ""

    return best_theme, ", ".join(theme_matches[best_theme])


def assign_themes(data: pd.DataFrame) -> pd.DataFrame:
    """Add identified theme and matching keyword evidence."""

    if "review" not in data.columns:
        raise ValueError("The input dataset must contain a review column.")

    result = data.copy()
    classifications = result["review"].apply(classify_theme)

    result["identified_theme"] = classifications.str[0]
    result["theme_keywords"] = classifications.str[1]

    return result


def extract_tfidf_keywords(
    data: pd.DataFrame,
    top_n: int = 15,
    min_document_frequency: int = 2,
) -> pd.DataFrame:
    """Extract the highest-scoring TF-IDF words and bigrams by bank."""

    required = {"bank", "review"}
    missing = required.difference(data.columns)

    if missing:
        raise ValueError(
            f"Cannot extract keywords. Missing columns: {sorted(missing)}"
        )

    keyword_tables: list[pd.DataFrame] = []

    for bank, bank_data in data.groupby("bank"):
        texts = bank_data["review"].fillna("").astype(str).tolist()

        vectorizer = TfidfVectorizer(
            tokenizer=tokenize_text,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            min_df=min_document_frequency,
            max_df=0.95,
            sublinear_tf=True,
        )

        try:
            matrix = vectorizer.fit_transform(texts)
        except ValueError:
            continue

        terms = vectorizer.get_feature_names_out()
        mean_scores = np.asarray(matrix.mean(axis=0)).ravel()

        top_indices = mean_scores.argsort()[::-1][:top_n]

        bank_keywords = pd.DataFrame(
            {
                "bank": bank,
                "keyword": terms[top_indices],
                "mean_tfidf": mean_scores[top_indices],
                "rank": range(1, len(top_indices) + 1),
            }
        )

        keyword_tables.append(bank_keywords)

    if not keyword_tables:
        return pd.DataFrame(
            columns=["bank", "keyword", "mean_tfidf", "rank"]
        )

    return pd.concat(keyword_tables, ignore_index=True)