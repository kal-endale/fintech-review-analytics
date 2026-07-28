"""Generate stakeholder-ready Task 4 figures and insight tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.business_insights import (
    GENERAL_THEME,
    POSITIVE_DRIVER_KEYWORDS,
    build_monthly_sentiment_trend,
    build_pain_point_summary,
    build_rating_distribution,
    build_satisfaction_driver_summary,
)

INPUT_PATH = Path(
    "data/processed/review_analysis.csv"
)
OUTPUT_DATA_DIR = Path("data/processed")
FIGURE_DIR = Path("reports/figures")

BANK_ORDER = [
    "Commercial Bank of Ethiopia",
    "Bank of Abyssinia",
    "Dashen Bank",
]

BANK_LABELS = {
    "Commercial Bank of Ethiopia": "CBE",
    "Bank of Abyssinia": "BOA",
    "Dashen Bank": "Dashen",
}

BANK_COLORS = {
    "Commercial Bank of Ethiopia": "#1769AA",
    "Bank of Abyssinia": "#E18727",
    "Dashen Bank": "#29966F",
}

SENTIMENT_ORDER = [
    "negative",
    "neutral",
    "positive",
]

SENTIMENT_COLORS = {
    "negative": "#C94C4C",
    "neutral": "#E1AD3D",
    "positive": "#388E5C",
}

RATING_COLORS = {
    1: "#B83A3A",
    2: "#E07845",
    3: "#D5B84D",
    4: "#78A95A",
    5: "#2E7D55",
}

sns.set_theme(
    style="whitegrid",
    context="notebook",
    font_scale=1.05,
)


def save_figure(
    figure: plt.Figure,
    filename: str,
) -> None:
    """Save and close one report figure."""

    output_path = FIGURE_DIR / filename

    figure.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)

    print(f"Saved: {output_path}")


def plot_sentiment_distribution(
    data: pd.DataFrame,
) -> None:
    """Create a 100% stacked sentiment chart."""

    counts = pd.crosstab(
        data["bank"],
        data["sentiment_label"],
    ).reindex(
        index=BANK_ORDER,
        columns=SENTIMENT_ORDER,
        fill_value=0,
    )

    percentages = (
        counts.div(counts.sum(axis=1), axis=0) * 100
    )

    figure, axis = plt.subplots(figsize=(10.5, 6.5))
    bottom = np.zeros(len(BANK_ORDER))

    x_labels = [
        BANK_LABELS[bank]
        for bank in BANK_ORDER
    ]

    for sentiment in SENTIMENT_ORDER:
        values = percentages[sentiment].to_numpy()
        review_counts = counts[sentiment].to_numpy()

        bars = axis.bar(
            x_labels,
            values,
            bottom=bottom,
            label=sentiment.title(),
            color=SENTIMENT_COLORS[sentiment],
            width=0.62,
        )

        for bar, percentage, count, base in zip(
            bars,
            values,
            review_counts,
            bottom,
        ):
            if percentage >= 2:
                text_color = (
                    "black"
                    if sentiment == "neutral"
                    else "white"
                )

                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    base + percentage / 2,
                    f"{percentage:.1f}%\n(n={count})",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=text_color,
                    fontweight="bold",
                )

        bottom += values

    axis.set_title(
        "Sentiment Distribution by Bank",
        fontsize=16,
        fontweight="bold",
        pad=14,
    )
    axis.set_xlabel("")
    axis.set_ylabel("Share of Reviews (%)")
    axis.set_ylim(0, 100)
    axis.legend(
        title="Sentiment",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=3,
        frameon=False,
    )

    figure.tight_layout()
    save_figure(
        figure,
        "01_sentiment_distribution_by_bank.png",
    )


def plot_rating_distribution(
    rating_summary: pd.DataFrame,
) -> None:
    """Create a 100% stacked rating-distribution chart."""

    counts = rating_summary.pivot(
        index="bank",
        columns="rating",
        values="review_count",
    ).reindex(
        index=BANK_ORDER,
        columns=[1, 2, 3, 4, 5],
        fill_value=0,
    )

    percentages = rating_summary.pivot(
        index="bank",
        columns="rating",
        values="rating_percentage",
    ).reindex(
        index=BANK_ORDER,
        columns=[1, 2, 3, 4, 5],
        fill_value=0,
    )

    figure, axis = plt.subplots(figsize=(10.5, 6.5))
    bottom = np.zeros(len(BANK_ORDER))
    x_labels = [BANK_LABELS[bank] for bank in BANK_ORDER]

    for rating in [1, 2, 3, 4, 5]:
        values = percentages[rating].to_numpy()
        review_counts = counts[rating].to_numpy()

        bars = axis.bar(
            x_labels,
            values,
            bottom=bottom,
            label=f"{rating} Star",
            color=RATING_COLORS[rating],
            width=0.62,
        )

        for bar, percentage, count, base in zip(
            bars,
            values,
            review_counts,
            bottom,
        ):
            if percentage >= 3:
                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    base + percentage / 2,
                    f"{percentage:.1f}%\n({count})",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                    fontweight="bold",
                )

        bottom += values

    axis.set_title(
        "Star-Rating Distribution by Bank",
        fontsize=16,
        fontweight="bold",
        pad=14,
    )
    axis.set_xlabel("")
    axis.set_ylabel("Share of Reviews (%)")
    axis.set_ylim(0, 100)
    axis.legend(
        title="Rating",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=5,
        frameon=False,
    )

    figure.tight_layout()
    save_figure(
        figure,
        "02_rating_distribution_by_bank.png",
    )


def plot_pain_points(
    pain_points: pd.DataFrame,
) -> None:
    """Compare specific negative themes across banks."""

    theme_order = [
        "Transaction Performance & Reliability",
        "Account Access & Authentication",
        "Customer Support & Service",
        "Features & Functionality",
    ]

    figure, axis = plt.subplots(figsize=(13, 7.5))

    y_positions = np.arange(len(theme_order))
    bar_height = 0.23

    for bank_position, bank in enumerate(BANK_ORDER):
        bank_data = (
            pain_points[pain_points["bank"] == bank]
            .set_index("identified_theme")
            .reindex(theme_order)
        )

        counts = (
            bank_data["negative_review_count"]
            .fillna(0)
            .to_numpy()
        )
        percentages = (
            bank_data["share_of_negative_reviews"]
            .fillna(0)
            .to_numpy()
        )

        offset = (bank_position - 1) * bar_height

        bars = axis.barh(
            y_positions + offset,
            counts,
            height=bar_height,
            label=BANK_LABELS[bank],
            color=BANK_COLORS[bank],
        )

        for bar, count, percentage in zip(
            bars,
            counts,
            percentages,
        ):
            if count > 0:
                axis.text(
                    count + 0.4,
                    bar.get_y() + bar.get_height() / 2,
                    f"{int(count)} ({percentage:.1f}%)",
                    va="center",
                    fontsize=8.5,
                )

    axis.set_yticks(y_positions)
    axis.set_yticklabels(theme_order)
    axis.invert_yaxis()
    axis.set_xlabel("Negative Reviews")
    axis.set_ylabel("")
    axis.set_title(
        "Specific Pain Points by Bank",
        fontsize=16,
        fontweight="bold",
        pad=14,
    )
    axis.legend(
        title="Bank",
        frameon=False,
    )

    maximum_count = pain_points[
        "negative_review_count"
    ].max()
    axis.set_xlim(0, maximum_count * 1.35)

    figure.tight_layout()
    save_figure(
        figure,
        "03_specific_pain_points_by_bank.png",
    )


def plot_satisfaction_drivers(
    drivers: pd.DataFrame,
) -> None:
    """Compare positive-review drivers across banks."""

    driver_order = list(
        POSITIVE_DRIVER_KEYWORDS.keys()
    )

    figure, axis = plt.subplots(figsize=(13, 8))

    y_positions = np.arange(len(driver_order))
    bar_height = 0.23

    for bank_position, bank in enumerate(BANK_ORDER):
        bank_data = (
            drivers[drivers["bank"] == bank]
            .set_index("satisfaction_driver")
            .reindex(driver_order)
        )

        counts = (
            bank_data["review_count"]
            .fillna(0)
            .to_numpy()
        )
        percentages = (
            bank_data["share_of_positive_reviews"]
            .fillna(0)
            .to_numpy()
        )

        offset = (bank_position - 1) * bar_height

        bars = axis.barh(
            y_positions + offset,
            counts,
            height=bar_height,
            label=BANK_LABELS[bank],
            color=BANK_COLORS[bank],
        )

        for bar, count, percentage in zip(
            bars,
            counts,
            percentages,
        ):
            if count > 0:
                axis.text(
                    count + 1,
                    bar.get_y() + bar.get_height() / 2,
                    f"{int(count)} ({percentage:.1f}%)",
                    va="center",
                    fontsize=8.5,
                )

    axis.set_yticks(y_positions)
    axis.set_yticklabels(driver_order)
    axis.invert_yaxis()
    axis.set_xlabel("Positive Reviews")
    axis.set_ylabel("")
    axis.set_title(
        "Satisfaction Drivers by Bank",
        fontsize=16,
        fontweight="bold",
        pad=14,
    )
    axis.legend(
        title="Bank",
        frameon=False,
    )

    maximum_count = drivers["review_count"].max()
    axis.set_xlim(0, maximum_count * 1.25)

    figure.tight_layout()
    save_figure(
        figure,
        "04_satisfaction_drivers_by_bank.png",
    )


def plot_monthly_sentiment_trend(
    monthly_trend: pd.DataFrame,
) -> None:
    """Plot three-month moving-average sentiment polarity."""

    figure, axis = plt.subplots(figsize=(13, 7))

    available_months = sorted(
        monthly_trend["month"].unique()
    )

    for bank in BANK_ORDER:
        bank_data = (
            monthly_trend[
                monthly_trend["bank"] == bank
            ]
            .sort_values("month")
        )

        axis.plot(
            bank_data["month"],
            bank_data["polarity_ma3"],
            marker="o",
            linewidth=2.4,
            markersize=4.5,
            label=BANK_LABELS[bank],
            color=BANK_COLORS[bank],
        )

        last_row = bank_data.iloc[-1]

        axis.annotate(
            f"{last_row['polarity_ma3']:.2f}",
            (
                last_row["month"],
                last_row["polarity_ma3"],
            ),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            fontweight="bold",
            color=BANK_COLORS[bank],
        )

    axis.axhline(
        0,
        color="#444444",
        linewidth=1,
        linestyle="--",
    )
    axis.set_title(
        "Monthly Sentiment Trend by Bank",
        fontsize=16,
        fontweight="bold",
        pad=14,
    )
    axis.set_xlabel("Review Month")
    axis.set_ylabel(
        "Three-Month Moving-Average Polarity"
    )
    axis.set_xticks(available_months[::2])
    axis.tick_params(axis="x", rotation=45)
    axis.legend(
        title="Bank",
        frameon=False,
    )

    figure.tight_layout()
    save_figure(
        figure,
        "05_monthly_sentiment_trend.png",
    )


def print_insight_summary(
    data: pd.DataFrame,
    drivers: pd.DataFrame,
    pain_points: pd.DataFrame,
) -> None:
    """Print stakeholder KPI, driver, and pain-point tables."""

    overall = (
        data.assign(
            positive=(
                data["sentiment_label"] == "positive"
            ).astype(int),
            negative=(
                data["sentiment_label"] == "negative"
            ).astype(int),
        )
        .groupby("bank")
        .agg(
            reviews=("review_id", "size"),
            average_rating=("rating", "mean"),
            mean_polarity=("sentiment_polarity", "mean"),
            positive_reviews=("positive", "sum"),
            negative_reviews=("negative", "sum"),
        )
        .reset_index()
    )

    overall["positive_percentage"] = (
        100
        * overall["positive_reviews"]
        / overall["reviews"]
    )
    overall["negative_percentage"] = (
        100
        * overall["negative_reviews"]
        / overall["reviews"]
    )

    numeric_columns = [
        "average_rating",
        "mean_polarity",
        "positive_percentage",
        "negative_percentage",
    ]
    overall[numeric_columns] = overall[
        numeric_columns
    ].round(2)

    print("\nTASK 4 EXECUTIVE KPI TABLE")
    print("-" * 100)
    print(overall.to_string(index=False))

    print("\nTOP 2 SATISFACTION DRIVERS PER BANK")
    print("-" * 100)
    print(
        drivers[drivers["driver_rank"] <= 2][
            [
                "bank",
                "driver_rank",
                "satisfaction_driver",
                "review_count",
                "share_of_positive_reviews",
                "keyword_examples",
            ]
        ].to_string(index=False)
    )

    print("\nTOP 3 SPECIFIC PAIN POINTS PER BANK")
    print("-" * 100)
    print(
        pain_points[
            pain_points["pain_point_rank"] <= 3
        ][
            [
                "bank",
                "pain_point_rank",
                "identified_theme",
                "negative_review_count",
                "share_of_negative_reviews",
                "mean_polarity",
                "severity_index",
                "keyword_examples",
            ]
        ].to_string(index=False)
    )


def main() -> None:
    """Generate all Task 4 outputs."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Missing Task 2 dataset: {INPUT_PATH}"
        )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    OUTPUT_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    analysis = pd.read_csv(INPUT_PATH)

    drivers = build_satisfaction_driver_summary(
        analysis
    )
    pain_points = build_pain_point_summary(
        analysis
    )
    rating_summary = build_rating_distribution(
        analysis
    )
    monthly_trend = build_monthly_sentiment_trend(
        analysis
    )

    drivers.to_csv(
        OUTPUT_DATA_DIR
        / "satisfaction_drivers_by_bank.csv",
        index=False,
    )
    pain_points.to_csv(
        OUTPUT_DATA_DIR
        / "specific_pain_points_by_bank.csv",
        index=False,
    )
    rating_summary.to_csv(
        OUTPUT_DATA_DIR
        / "rating_distribution_by_bank.csv",
        index=False,
    )
    monthly_trend.to_csv(
        OUTPUT_DATA_DIR
        / "monthly_sentiment_trend.csv",
        index=False,
    )

    plot_sentiment_distribution(analysis)
    plot_rating_distribution(rating_summary)
    plot_pain_points(pain_points)
    plot_satisfaction_drivers(drivers)
    plot_monthly_sentiment_trend(monthly_trend)

    print_insight_summary(
        analysis,
        drivers,
        pain_points,
    )

    print("\nTASK 4 OUTPUT VALIDATION")
    print("-" * 100)
    print(f"Figures generated: {len(list(FIGURE_DIR.glob('*.png')))}")
    print(f"Driver rows: {len(drivers)}")
    print(f"Pain-point rows: {len(pain_points)}")
    print(f"Monthly trend rows: {len(monthly_trend)}")


if __name__ == "__main__":
    main()