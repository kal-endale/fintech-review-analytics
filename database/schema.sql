-- Task 3: PostgreSQL schema for Ethiopian banking app reviews.

CREATE TABLE IF NOT EXISTS banks (
    bank_id SMALLINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    bank_name VARCHAR(120) NOT NULL UNIQUE,
    app_name VARCHAR(120) NOT NULL,
    app_id VARCHAR(150) NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS reviews (
    review_id VARCHAR(80) PRIMARY KEY,
    bank_id SMALLINT NOT NULL,
    review_text TEXT NOT NULL,
    rating SMALLINT NOT NULL,
    review_date DATE NOT NULL,
    sentiment_label VARCHAR(10) NOT NULL,
    sentiment_score NUMERIC(8, 6) NOT NULL,
    sentiment_polarity NUMERIC(8, 6) NOT NULL,
    model_label VARCHAR(10) NOT NULL,
    identified_theme VARCHAR(100) NOT NULL,
    theme_keywords TEXT,
    source VARCHAR(50) NOT NULL DEFAULT 'Google Play',
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_reviews_bank
        FOREIGN KEY (bank_id)
        REFERENCES banks (bank_id)
        ON UPDATE CASCADE
        ON DELETE RESTRICT,

    CONSTRAINT chk_reviews_rating
        CHECK (rating BETWEEN 1 AND 5),

    CONSTRAINT chk_reviews_sentiment_label
        CHECK (
            sentiment_label IN ('positive', 'neutral', 'negative')
        ),

    CONSTRAINT chk_reviews_sentiment_score
        CHECK (
            sentiment_score BETWEEN 0 AND 1
        ),

    CONSTRAINT chk_reviews_sentiment_polarity
        CHECK (
            sentiment_polarity BETWEEN -1 AND 1
        ),

    CONSTRAINT chk_reviews_model_label
        CHECK (
            model_label IN ('positive', 'negative')
        ),

    CONSTRAINT chk_reviews_text_not_blank
        CHECK (
            LENGTH(TRIM(review_text)) > 0
        )
);

CREATE INDEX IF NOT EXISTS idx_reviews_bank_id
    ON reviews (bank_id);

CREATE INDEX IF NOT EXISTS idx_reviews_bank_date
    ON reviews (bank_id, review_date);

CREATE INDEX IF NOT EXISTS idx_reviews_rating
    ON reviews (rating);

CREATE INDEX IF NOT EXISTS idx_reviews_sentiment
    ON reviews (sentiment_label);

CREATE INDEX IF NOT EXISTS idx_reviews_theme
    ON reviews (identified_theme);

CREATE INDEX IF NOT EXISTS idx_reviews_date
    ON reviews (review_date);

CREATE OR REPLACE VIEW review_analytics AS
SELECT
    r.review_id,
    b.bank_id,
    b.bank_name,
    b.app_name,
    b.app_id,
    r.review_text,
    r.rating,
    r.review_date,
    r.sentiment_label,
    r.sentiment_score,
    r.sentiment_polarity,
    r.model_label,
    r.identified_theme,
    r.theme_keywords,
    r.source,
    r.created_at,
    r.updated_at
FROM reviews AS r
INNER JOIN banks AS b
    ON r.bank_id = b.bank_id;

CREATE OR REPLACE VIEW bank_review_summary AS
SELECT
    b.bank_id,
    b.bank_name,
    b.app_name,
    COUNT(r.review_id) AS review_count,
    ROUND(AVG(r.rating), 2) AS average_rating,
    COUNT(r.review_id) FILTER (
        WHERE r.sentiment_label = 'positive'
    ) AS positive_reviews,
    COUNT(r.review_id) FILTER (
        WHERE r.sentiment_label = 'neutral'
    ) AS neutral_reviews,
    COUNT(r.review_id) FILTER (
        WHERE r.sentiment_label = 'negative'
    ) AS negative_reviews,
    ROUND(AVG(r.sentiment_polarity), 4) AS mean_polarity,
    MIN(r.review_date) AS minimum_review_date,
    MAX(r.review_date) AS maximum_review_date
FROM banks AS b
LEFT JOIN reviews AS r
    ON b.bank_id = r.bank_id
GROUP BY
    b.bank_id,
    b.bank_name,
    b.app_name;

COMMENT ON TABLE banks IS
    'Metadata for Ethiopian banks and their mobile applications.';

COMMENT ON TABLE reviews IS
    'Cleaned and NLP-processed Google Play Store reviews.';