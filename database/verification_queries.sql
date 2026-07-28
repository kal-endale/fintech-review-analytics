-- 1. Review counts, ratings, polarity, and date range by bank.

SELECT
    b.bank_name,
    COUNT(r.review_id) AS review_count,
    ROUND(AVG(r.rating), 2) AS average_rating,
    ROUND(AVG(r.sentiment_polarity), 4) AS mean_polarity,
    MIN(r.review_date) AS minimum_review_date,
    MAX(r.review_date) AS maximum_review_date
FROM banks AS b
LEFT JOIN reviews AS r
    ON b.bank_id = r.bank_id
GROUP BY
    b.bank_id,
    b.bank_name
ORDER BY b.bank_name;


-- 2. Sentiment distribution by bank.

SELECT
    b.bank_name,
    r.sentiment_label,
    COUNT(*) AS review_count,
    ROUND(
        100.0 * COUNT(*)
        / SUM(COUNT(*)) OVER (
            PARTITION BY b.bank_id
        ),
        2
    ) AS sentiment_percentage
FROM reviews AS r
INNER JOIN banks AS b
    ON r.bank_id = b.bank_id
GROUP BY
    b.bank_id,
    b.bank_name,
    r.sentiment_label
ORDER BY
    b.bank_name,
    r.sentiment_label;


-- 3. Theme distribution by bank.

SELECT
    b.bank_name,
    r.identified_theme,
    COUNT(*) AS review_count,
    ROUND(
        100.0 * COUNT(*)
        / SUM(COUNT(*)) OVER (
            PARTITION BY b.bank_id
        ),
        2
    ) AS theme_percentage,
    ROUND(
        AVG(r.sentiment_polarity),
        4
    ) AS mean_polarity
FROM reviews AS r
INNER JOIN banks AS b
    ON r.bank_id = b.bank_id
GROUP BY
    b.bank_id,
    b.bank_name,
    r.identified_theme
ORDER BY
    b.bank_name,
    review_count DESC;


-- 4. Null and invalid-value checks.

SELECT
    COUNT(*) AS total_reviews,

    COUNT(*) FILTER (
        WHERE review_text IS NULL
           OR LENGTH(TRIM(review_text)) = 0
    ) AS invalid_review_text,

    COUNT(*) FILTER (
        WHERE rating IS NULL
    ) AS missing_rating,

    COUNT(*) FILTER (
        WHERE review_date IS NULL
    ) AS missing_review_date,

    COUNT(*) FILTER (
        WHERE sentiment_label IS NULL
    ) AS missing_sentiment,

    COUNT(*) FILTER (
        WHERE identified_theme IS NULL
    ) AS missing_theme
FROM reviews;


-- 5. Foreign-key integrity check.

SELECT COUNT(*) AS orphan_reviews
FROM reviews AS r
LEFT JOIN banks AS b
    ON r.bank_id = b.bank_id
WHERE b.bank_id IS NULL;


-- 6. Duplicate review-ID check.

SELECT
    review_id,
    COUNT(*) AS duplicate_count
FROM reviews
GROUP BY review_id
HAVING COUNT(*) > 1;


-- 7. Read from the analytical summary view.

SELECT *
FROM bank_review_summary
ORDER BY bank_name;