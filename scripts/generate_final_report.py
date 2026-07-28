"""Generate the final Medium-style fintech review report."""

import html
from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import (
    ParagraphStyle,
    getSampleStyleSheet,
)
from reportlab.lib.units import inch, mm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

DATA_DIR = Path("data/processed")
FIGURE_DIR = Path("reports/figures")
OUTPUT_DIR = Path("output/pdf")
OUTPUT_PATH = (
    OUTPUT_DIR
    / "final_fintech_review_analytics_report.pdf"
)

ANALYSIS_PATH = DATA_DIR / "review_analysis.csv"
DRIVER_PATH = (
    DATA_DIR / "satisfaction_drivers_by_bank.csv"
)
PAIN_PATH = (
    DATA_DIR / "specific_pain_points_by_bank.csv"
)
TREND_PATH = DATA_DIR / "monthly_sentiment_trend.csv"

NAVY = colors.HexColor("#183153")
BLUE = colors.HexColor("#1769AA")
LIGHT_BLUE = colors.HexColor("#EAF3FA")
GREEN = colors.HexColor("#29966F")
LIGHT_GREEN = colors.HexColor("#E9F5EF")
ORANGE = colors.HexColor("#E18727")
LIGHT_ORANGE = colors.HexColor("#FFF2E3")
RED = colors.HexColor("#C94C4C")
LIGHT_GREY = colors.HexColor("#F3F5F7")
MID_GREY = colors.HexColor("#6A737D")
DARK_GREY = colors.HexColor("#2F3439")
WHITE = colors.white

PAGE_WIDTH, PAGE_HEIGHT = A4

BANK_ORDER = [
    "Commercial Bank of Ethiopia",
    "Bank of Abyssinia",
    "Dashen Bank",
]

BANK_SHORT = {
    "Commercial Bank of Ethiopia": "CBE",
    "Bank of Abyssinia": "BOA",
    "Dashen Bank": "Dashen",
}


def build_styles() -> dict[str, ParagraphStyle]:
    """Create consistent publication styles."""

    base = getSampleStyleSheet()

    return {
        "CoverTitle": ParagraphStyle(
            "CoverTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=27,
            leading=32,
            textColor=NAVY,
            alignment=TA_LEFT,
            spaceAfter=12,
        ),
        "CoverSubtitle": ParagraphStyle(
            "CoverSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=14,
            leading=20,
            textColor=MID_GREY,
            spaceAfter=18,
        ),
        "Section": ParagraphStyle(
            "Section",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            textColor=NAVY,
            spaceBefore=4,
            spaceAfter=12,
        ),
        "Subsection": ParagraphStyle(
            "Subsection",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=17,
            textColor=BLUE,
            spaceBefore=8,
            spaceAfter=6,
        ),
        "Body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=14,
            textColor=DARK_GREY,
            alignment=TA_LEFT,
            spaceAfter=7,
        ),
        "Small": ParagraphStyle(
            "Small",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7.7,
            leading=10.5,
            textColor=MID_GREY,
            spaceAfter=4,
        ),
        "Callout": ParagraphStyle(
            "Callout",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=16,
            textColor=NAVY,
            spaceAfter=0,
        ),
        "TableHeader": ParagraphStyle(
            "TableHeader",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.2,
            leading=9,
            textColor=WHITE,
            alignment=TA_LEFT,
        ),
        "TableCell": ParagraphStyle(
            "TableCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.1,
            leading=9,
            textColor=DARK_GREY,
            alignment=TA_LEFT,
        ),
        "Reference": ParagraphStyle(
            "Reference",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7.5,
            leading=10,
            textColor=DARK_GREY,
            spaceAfter=5,
        ),
    }


STYLES = build_styles()


def paragraph(
    text: str,
    style: str = "Body",
) -> Paragraph:
    """Create one report paragraph."""

    return Paragraph(text, STYLES[style])


def safe_cell(value: object) -> Paragraph:
    """Create a safely escaped table cell."""

    if pd.isna(value):
        value = "-"

    return Paragraph(
        html.escape(str(value)),
        STYLES["TableCell"],
    )


def make_table(
    headers: list[str],
    rows: list[list[object]],
    column_widths: list[float],
    font_size: float = 7.1,
) -> Table:
    """Create a styled report table."""

    header_cells = [
        Paragraph(
            html.escape(header),
            STYLES["TableHeader"],
        )
        for header in headers
    ]

    table_data = [header_cells]

    for row in rows:
        table_data.append(
            [safe_cell(value) for value in row]
        )

    table = Table(
        table_data,
        colWidths=column_widths,
        repeatRows=1,
        hAlign="LEFT",
    )

    table.setStyle(
        TableStyle(
            [
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    NAVY,
                ),
                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    WHITE,
                ),
                (
                    "FONTNAME",
                    (0, 0),
                    (-1, 0),
                    "Helvetica-Bold",
                ),
                (
                    "FONTSIZE",
                    (0, 0),
                    (-1, -1),
                    font_size,
                ),
                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "TOP",
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.35,
                    colors.HexColor("#D8DDE3"),
                ),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [WHITE, LIGHT_GREY],
                ),
                (
                    "LEFTPADDING",
                    (0, 0),
                    (-1, -1),
                    5,
                ),
                (
                    "RIGHTPADDING",
                    (0, 0),
                    (-1, -1),
                    5,
                ),
                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    5,
                ),
                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    5,
                ),
            ]
        )
    )

    return table


def callout(
    text: str,
    background: colors.Color = LIGHT_BLUE,
) -> Table:
    """Create a highlighted insight box."""

    box = Table(
        [[paragraph(text, "Callout")]],
        colWidths=[6.75 * inch],
        hAlign="LEFT",
    )

    box.setStyle(
        TableStyle(
            [
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, -1),
                    background,
                ),
                (
                    "BOX",
                    (0, 0),
                    (-1, -1),
                    0.8,
                    BLUE,
                ),
                (
                    "LEFTPADDING",
                    (0, 0),
                    (-1, -1),
                    12,
                ),
                (
                    "RIGHTPADDING",
                    (0, 0),
                    (-1, -1),
                    12,
                ),
                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    10,
                ),
                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    10,
                ),
            ]
        )
    )

    return box


def report_image(
    image_path: Path,
    max_width: float = 6.8 * inch,
    max_height: float = 4.65 * inch,
) -> Image:
    """Scale one figure while preserving aspect ratio."""

    if not image_path.exists():
        raise FileNotFoundError(
            f"Report figure not found: {image_path}"
        )

    with PILImage.open(image_path) as source:
        pixel_width, pixel_height = source.size

    scale = min(
        max_width / pixel_width,
        max_height / pixel_height,
    )

    return Image(
        str(image_path),
        width=pixel_width * scale,
        height=pixel_height * scale,
    )


def draw_page(canvas, document) -> None:
    """Draw page header, footer, and page number."""

    canvas.saveState()

    page_number = document.page

    if page_number == 1:
        canvas.setFillColor(NAVY)
        canvas.rect(
            0,
            PAGE_HEIGHT - 22 * mm,
            PAGE_WIDTH,
            22 * mm,
            fill=1,
            stroke=0,
        )
    else:
        canvas.setFillColor(NAVY)
        canvas.setFont("Helvetica-Bold", 8)
        canvas.drawString(
            18 * mm,
            PAGE_HEIGHT - 12 * mm,
            "Customer Experience Analytics for Fintech Apps",
        )

        canvas.setStrokeColor(
            colors.HexColor("#CFD6DE")
        )
        canvas.line(
            18 * mm,
            PAGE_HEIGHT - 15 * mm,
            PAGE_WIDTH - 18 * mm,
            PAGE_HEIGHT - 15 * mm,
        )

    canvas.setStrokeColor(
        colors.HexColor("#CFD6DE")
    )
    canvas.line(
        18 * mm,
        13 * mm,
        PAGE_WIDTH - 18 * mm,
        13 * mm,
    )

    canvas.setFillColor(MID_GREY)
    canvas.setFont("Helvetica", 7.5)
    canvas.drawString(
        18 * mm,
        8 * mm,
        "10 Academy KAIM-9 - Week 2",
    )
    canvas.drawRightString(
        PAGE_WIDTH - 18 * mm,
        8 * mm,
        f"Page {page_number}",
    )

    canvas.restoreState()


def load_inputs():
    """Load and validate report inputs."""

    required_paths = [
        ANALYSIS_PATH,
        DRIVER_PATH,
        PAIN_PATH,
        TREND_PATH,
    ]

    for input_path in required_paths:
        if not input_path.exists():
            raise FileNotFoundError(
                f"Missing report input: {input_path}"
            )

    analysis = pd.read_csv(ANALYSIS_PATH)
    drivers = pd.read_csv(DRIVER_PATH)
    pain_points = pd.read_csv(PAIN_PATH)
    monthly_trend = pd.read_csv(TREND_PATH)

    return (
        analysis,
        drivers,
        pain_points,
        monthly_trend,
    )


def calculate_overall_metrics(
    analysis: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate bank-level report KPIs."""

    working = analysis.assign(
        positive=(
            analysis["sentiment_label"] == "positive"
        ).astype(int),
        neutral=(
            analysis["sentiment_label"] == "neutral"
        ).astype(int),
        negative=(
            analysis["sentiment_label"] == "negative"
        ).astype(int),
    )

    summary = (
        working.groupby("bank")
        .agg(
            reviews=("review_id", "size"),
            average_rating=("rating", "mean"),
            mean_polarity=("sentiment_polarity", "mean"),
            positive_reviews=("positive", "sum"),
            neutral_reviews=("neutral", "sum"),
            negative_reviews=("negative", "sum"),
        )
        .reindex(BANK_ORDER)
        .reset_index()
    )

    summary["positive_percentage"] = (
        100
        * summary["positive_reviews"]
        / summary["reviews"]
    )
    summary["negative_percentage"] = (
        100
        * summary["negative_reviews"]
        / summary["reviews"]
    )

    return summary


def find_pain_point(
    pain_points: pd.DataFrame,
    bank: str,
    rank: int,
) -> pd.Series:
    """Return one ranked pain point."""

    result = pain_points[
        (pain_points["bank"] == bank)
        & (pain_points["pain_point_rank"] == rank)
    ]

    if result.empty:
        raise ValueError(
            f"Pain point rank {rank} missing for {bank}."
        )

    return result.iloc[0]


def build_report() -> Path:
    """Build, validate, and return the final PDF path."""

    (
        analysis,
        drivers,
        pain_points,
        monthly_trend,
    ) = load_inputs()

    metrics = calculate_overall_metrics(analysis)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    document = SimpleDocTemplate(
        str(OUTPUT_PATH),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=20 * mm,
        bottomMargin=18 * mm,
        title=(
            "Customer Experience Analytics "
            "for Fintech Apps"
        ),
        author="Kalkidan Endale",
        subject=(
            "Google Play review analytics for "
            "Ethiopian mobile banking applications"
        ),
    )

    story = []

    # Cover page
    story.extend(
        [
            Spacer(1, 35 * mm),
            paragraph(
                "Customer Experience Analytics "
                "for Fintech Apps",
                "CoverTitle",
            ),
            paragraph(
                "Transforming Google Play reviews into "
                "product priorities for CBE, Bank of "
                "Abyssinia, and Dashen Bank",
                "CoverSubtitle",
            ),
            Spacer(1, 10 * mm),
            callout(
                "1,350 reviews. Three banks. One evidence-based "
                "view of what customers value, what frustrates "
                "them, and what product teams should fix next."
            ),
            Spacer(1, 20 * mm),
            paragraph(
                "<b>Prepared by:</b> Kalkidan Endale",
                "Body",
            ),
            paragraph(
                "<b>Program:</b> 10 Academy KAIM-9",
                "Body",
            ),
            paragraph(
                "<b>Analysis date:</b> July 2026",
                "Body",
            ),
            Spacer(1, 25 * mm),
            paragraph(
                "Omega Consultancy - Customer Experience "
                "Intelligence",
                "Small",
            ),
            PageBreak(),
        ]
    )

    # Executive summary
    story.append(
        paragraph("Executive Summary", "Section")
    )
    story.append(
        paragraph(
            "Mobile banking reviews reveal a market with strong "
            "general satisfaction but severe frustration when "
            "transactions, authentication, or support fail. "
            "Dashen leads overall sentiment, Commercial Bank of "
            "Ethiopia (CBE) follows, and Bank of Abyssinia faces "
            "the greatest negative-review pressure."
        )
    )

    kpi_rows = []

    for row in metrics.itertuples(index=False):
        kpi_rows.append(
            [
                BANK_SHORT[row.bank],
                int(row.reviews),
                f"{row.average_rating:.2f}",
                f"{row.positive_percentage:.2f}%",
                f"{row.negative_percentage:.2f}%",
                f"{row.mean_polarity:.4f}",
            ]
        )

    story.extend(
        [
            Spacer(1, 5 * mm),
            make_table(
                [
                    "Bank",
                    "Reviews",
                    "Avg rating",
                    "Positive",
                    "Negative",
                    "Polarity",
                ],
                kpi_rows,
                [
                    0.75 * inch,
                    0.65 * inch,
                    0.80 * inch,
                    0.85 * inch,
                    0.85 * inch,
                    0.80 * inch,
                ],
            ),
            Spacer(1, 8 * mm),
            callout(
                "Dashen achieved the strongest result: 60.89% "
                "positive sentiment, a 3.81 average rating, and "
                "0.2464 mean polarity.",
                LIGHT_GREEN,
            ),
            Spacer(1, 7 * mm),
            paragraph(
                "<b>The shared risk:</b> technical complaints "
                "carry polarity close to -1.0. These are not mild "
                "preferences; they are high-frustration failures "
                "that can damage retention and trust."
            ),
            paragraph(
                "<b>The strategic opportunity:</b> improve "
                "transaction observability, simplify login and "
                "recovery, and connect recurring complaints to "
                "fast support escalation."
            ),
            PageBreak(),
        ]
    )

    # Data and methodology
    story.append(
        paragraph("From Reviews to Evidence", "Section")
    )
    story.append(
        paragraph(
            "The project built an end-to-end analytics pipeline "
            "covering scraping, preprocessing, transformer-based "
            "sentiment, TF-IDF keywords, business themes, "
            "PostgreSQL storage, verification, and reporting."
        )
    )

    data_rows = [
        ["Source", "Google Play Store"],
        ["Applications", "CBE Mobile, BoA Mobile, Dashen Super App"],
        ["Reviews", "450 per bank; 1,350 total"],
        ["Coverage", "2025-06-27 to 2026-07-27"],
        ["Required-data missing rate", "0.00%"],
        ["Duplicate review IDs", "0"],
        ["Sentiment coverage", "100.00%"],
        ["Database integrity failures", "0"],
    ]

    story.extend(
        [
            make_table(
                ["Data dimension", "Result"],
                data_rows,
                [2.0 * inch, 4.3 * inch],
            ),
            Spacer(1, 7 * mm),
            paragraph(
                "Sentiment was classified using the English "
                "DistilBERT SST-2 checkpoint. Because the model "
                "is binary, confidence below 0.70 was treated as "
                "neutral. A signed polarity score was retained "
                "for aggregation."
            ),
            paragraph(
                "Themes were assigned with transparent, "
                "business-defined keyword rules covering account "
                "access, transaction reliability, user "
                "experience, support, and feature requests. "
                "TF-IDF words and bigrams supplied supporting "
                "keyword evidence."
            ),
            callout(
                "All 1,350 records passed validation and were "
                "loaded into PostgreSQL with zero null, orphan, "
                "or duplicate review records."
            ),
            PageBreak(),
        ]
    )

    # Sentiment
    story.append(
        paragraph(
            "Sentiment: Dashen Leads, BOA Trails",
            "Section",
        )
    )
    story.append(
        report_image(
            FIGURE_DIR
            / "01_sentiment_distribution_by_bank.png"
        )
    )
    story.extend(
        [
            Spacer(1, 5 * mm),
            paragraph(
                "Dashen recorded 60.89% positive sentiment and "
                "36.44% negative sentiment. CBE followed at "
                "58.00% positive and 39.11% negative. BOA had "
                "the weakest profile: 52.44% positive and "
                "42.22% negative."
            ),
            paragraph(
                "Neutral reviews were uncommon because the "
                "underlying transformer is a high-confidence "
                "binary classifier. Neutral therefore represents "
                "uncertain model output, not a separately trained "
                "neutral class."
            ),
            PageBreak(),
        ]
    )

    # Rating
    story.append(
        paragraph(
            "Ratings Confirm the Sentiment Ranking",
            "Section",
        )
    )
    story.append(
        report_image(
            FIGURE_DIR
            / "02_rating_distribution_by_bank.png"
        )
    )
    story.extend(
        [
            Spacer(1, 5 * mm),
            paragraph(
                "Average ratings follow the same ranking as text "
                "sentiment: Dashen at 3.81, CBE at 3.79, and BOA "
                "at 3.61. Text and ratings are strongly related "
                "but do not agree perfectly."
            ),
            paragraph(
                "Between 84.85% and 89.06% of one-star reviews "
                "were classified as negative. Between 77.43% "
                "and 85.41% of five-star reviews were classified "
                "as positive. Differences reflect short text, "
                "ambiguity, multilingual reviews, and occasional "
                "rating-text inconsistency."
            ),
            PageBreak(),
        ]
    )

    # Pain points
    story.append(
        paragraph(
            "Where Customer Frustration Concentrates",
            "Section",
        )
    )
    story.append(
        report_image(
            FIGURE_DIR
            / "03_specific_pain_points_by_bank.png"
        )
    )

    pain_rows = []

    for bank in BANK_ORDER:
        for rank in [1, 2]:
            row = find_pain_point(
                pain_points,
                bank,
                rank,
            )

            pain_rows.append(
                [
                    BANK_SHORT[bank],
                    rank,
                    row["identified_theme"],
                    int(row["negative_review_count"]),
                    (
                        f"{row['share_of_negative_reviews']:.1f}%"
                    ),
                    f"{row['mean_polarity']:.4f}",
                    row["keyword_examples"],
                ]
            )

    story.extend(
        [
            Spacer(1, 4 * mm),
            make_table(
                [
                    "Bank",
                    "Rank",
                    "Pain point",
                    "Count",
                    "Share of negatives",
                    "Polarity",
                    "Keywords",
                ],
                pain_rows,
                [
                    0.55 * inch,
                    0.40 * inch,
                    1.65 * inch,
                    0.45 * inch,
                    0.80 * inch,
                    0.65 * inch,
                    1.55 * inch,
                ],
                font_size=6.7,
            ),
            PageBreak(),
        ]
    )

    # Satisfaction drivers
    story.append(
        paragraph(
            "What Customers Value",
            "Section",
        )
    )
    story.append(
        report_image(
            FIGURE_DIR
            / "04_satisfaction_drivers_by_bank.png"
        )
    )

    driver_rows = []

    for bank in BANK_ORDER:
        top_drivers = drivers[
            (drivers["bank"] == bank)
            & (drivers["driver_rank"] <= 2)
        ].sort_values("driver_rank")

        for row in top_drivers.itertuples(index=False):
            driver_rows.append(
                [
                    BANK_SHORT[bank],
                    int(row.driver_rank),
                    row.satisfaction_driver,
                    int(row.review_count),
                    f"{row.share_of_positive_reviews:.1f}%",
                    row.keyword_examples,
                ]
            )

    story.extend(
        [
            Spacer(1, 4 * mm),
            make_table(
                [
                    "Bank",
                    "Rank",
                    "Satisfaction driver",
                    "Count",
                    "Share of positives",
                    "Keywords",
                ],
                driver_rows,
                [
                    0.55 * inch,
                    0.40 * inch,
                    1.80 * inch,
                    0.55 * inch,
                    0.90 * inch,
                    1.60 * inch,
                ],
            ),
            Spacer(1, 5 * mm),
            paragraph(
                "Dashen's ease-of-use signal is notably stronger: "
                "29 positive reviews, or 10.58% of its positive "
                "feedback. The corresponding shares are only "
                "3.45% for CBE and 2.97% for BOA. Dashen should "
                "protect this usability advantage during future "
                "releases."
            ),
            PageBreak(),
        ]
    )

    # Trend
    story.append(
        paragraph(
            "Sentiment Changes Over Time",
            "Section",
        )
    )
    story.append(
        report_image(
            FIGURE_DIR
            / "05_monthly_sentiment_trend.png"
        )
    )

    latest_trend = (
        monthly_trend.sort_values("month")
        .groupby("bank")
        .tail(1)
        .set_index("bank")
    )

    trend_text = []

    for bank in BANK_ORDER:
        if bank in latest_trend.index:
            value = latest_trend.loc[
                bank,
                "polarity_ma3",
            ]
            trend_text.append(
                f"{BANK_SHORT[bank]} {value:.2f}"
            )

    story.extend(
        [
            Spacer(1, 6 * mm),
            paragraph(
                "The three-month moving average reduces noise "
                "from small monthly samples and highlights the "
                "direction of customer experience. The latest "
                "available values are "
                + ", ".join(trend_text)
                + "."
            ),
            paragraph(
                "Product teams should monitor these values "
                "alongside app releases, service incidents, and "
                "campaign periods. A sharp decline after a "
                "release should trigger review-level root-cause "
                "analysis."
            ),
            PageBreak(),
        ]
    )

    # Recommendations
    story.append(
        paragraph(
            "Prioritized Product Recommendations",
            "Section",
        )
    )

    recommendation_rows = [
        [
            "BOA",
            "P0",
            "Transaction reliability",
            "42 negative reviews; 22.1% of BOA negatives; "
            "polarity -0.9909.",
            "Instrument every transfer stage, show pending and "
            "failure status clearly, reconcile balance updates, "
            "and alert operations when latency or failure rates "
            "breach thresholds.",
        ],
        [
            "BOA",
            "P1",
            "Login and activation",
            "Password, login, and activation form the second "
            "specific pain point.",
            "Simplify activation, add resend and recovery options, "
            "measure authentication drop-off, and route unresolved "
            "cases to assisted support.",
        ],
        [
            "CBE",
            "P0",
            "Authentication reliability",
            "33 negative reviews; 18.75% of CBE negatives; "
            "keywords include PIN, login, and biometric.",
            "Create an authentication funnel dashboard, improve "
            "PIN recovery, strengthen biometric fallback, and "
            "make lockout or retry guidance explicit.",
        ],
        [
            "CBE",
            "P1",
            "Transaction status",
            "14 negative reviews; polarity -0.9930; slow, "
            "transaction, and transfer recur.",
            "Provide real-time transaction state, clear reference "
            "numbers, failure reasons, safe retry guidance, and "
            "automatic incident correlation.",
        ],
        [
            "Dashen",
            "P0",
            "Transaction performance",
            "30 negative reviews; 18.29% of Dashen negatives; "
            "polarity -0.9974.",
            "Preserve the app's usability advantage while reducing "
            "transfer latency, failed requests, and unclear "
            "transaction outcomes.",
        ],
        [
            "Dashen",
            "P1",
            "Support escalation",
            "Nine support complaints with polarity -0.9980; "
            "keywords include branch, service, and response.",
            "Introduce in-app case tracking, service-level targets, "
            "chatbot triage, and rapid human escalation for failed "
            "or disputed transactions.",
        ],
    ]

    story.extend(
        [
            make_table(
                [
                    "Bank",
                    "Priority",
                    "Focus",
                    "Evidence",
                    "Recommended action",
                ],
                recommendation_rows,
                [
                    0.50 * inch,
                    0.55 * inch,
                    1.20 * inch,
                    1.75 * inch,
                    2.40 * inch,
                ],
                font_size=6.6,
            ),
            Spacer(1, 8 * mm),
            callout(
                "Recommended chatbot intents: transfer pending, "
                "transfer failed, OTP not received, login locked, "
                "PIN recovery, balance discrepancy, and complaint "
                "status. High-risk financial cases must escalate "
                "to a human agent.",
                LIGHT_ORANGE,
            ),
            PageBreak(),
        ]
    )

    # Engineering and governance
    story.append(
        paragraph(
            "Database Engineering and Governance",
            "Section",
        )
    )
    story.append(
        paragraph(
            "The PostgreSQL design separates bank metadata from "
            "review observations. The reviews table references "
            "banks through a foreign key and enforces valid "
            "ratings, sentiment labels, confidence values, and "
            "nonblank text."
        )
    )

    engineering_rows = [
        ["Banks", "3", "Unique bank name and app ID"],
        [
            "Reviews",
            "1,350",
            "Primary-key review ID and bank foreign key",
        ],
        ["Missing required values", "0", "Validated after load"],
        ["Orphan reviews", "0", "Foreign-key integrity passed"],
        ["Duplicate IDs", "0", "Primary-key validation passed"],
        [
            "Load design",
            "Upsert",
            "Safe reruns using ON CONFLICT",
        ],
    ]

    story.extend(
        [
            make_table(
                [
                    "Database item",
                    "Result",
                    "Control",
                ],
                engineering_rows,
                [
                    1.50 * inch,
                    1.00 * inch,
                    3.80 * inch,
                ],
            ),
            Spacer(1, 8 * mm),
            paragraph(
                "The loader uses parameterized SQL, chunked "
                "execution, and a single transaction. A failure "
                "rolls back the load, while rerunning the pipeline "
                "updates existing review IDs rather than creating "
                "duplicates."
            ),
            paragraph(
                "Production deployment should add role-based "
                "database access, encrypted connections, scheduled "
                "backups, retention policies, audit logging, and "
                "separate development and production credentials."
            ),
            PageBreak(),
        ]
    )

    # Limitations, ethics, next steps
    story.append(
        paragraph(
            "Ethics, Limitations, and Next Steps",
            "Section",
        )
    )
    story.append(
        paragraph("Ethical considerations", "Subsection")
    )
    story.append(
        paragraph(
            "Only public review content required for aggregate "
            "analysis was retained. Reviewer names, profile images, "
            "and unnecessary identifiers were excluded. Findings "
            "should guide product investigation rather than be "
            "used to profile individual customers."
        )
    )

    story.append(
        paragraph("Analytical limitations", "Subsection")
    )

    limitations = [
        "The sample contains the newest 450 available reviews per bank, not a random historical sample.",
        "English-locale collection may underrepresent Amharic and other local-language experiences.",
        "DistilBERT SST-2 was trained on movie reviews rather than Ethiopian banking feedback.",
        "Neutral sentiment is a confidence rule, not a separately trained model class.",
        "Keyword themes may miss implicit meaning, spelling variation, irony, and mixed-topic reviews.",
        "Review frequency does not directly measure financial impact, operational cost, or customer churn.",
    ]

    for item in limitations:
        story.append(
            paragraph(f"&bull; {html.escape(item)}")
        )

    story.append(
        paragraph("Recommended next steps", "Subsection")
    )

    next_steps = [
        "Create a manually labeled Ethiopian banking-review validation set.",
        "Add Amharic-aware language detection and multilingual sentiment models.",
        "Link review spikes to app versions, incidents, and operational service metrics.",
        "Deploy weekly dashboards for sentiment, themes, ratings, and release regressions.",
        "Measure whether resolved pain points improve retention, ratings, and transaction completion.",
    ]

    for item in next_steps:
        story.append(
            paragraph(f"&bull; {html.escape(item)}")
        )

    story.append(
        paragraph("References", "Subsection")
    )

    references = [
        "Google Play - CBE Mobile: https://play.google.com/store/apps/details?id=com.combanketh.mobilebanking",
        "Google Play - BoA Mobile: https://play.google.com/store/apps/details?id=com.boa.boaMobileBanking",
        "Google Play - Dashen Super App: https://play.google.com/store/apps/details?id=com.dashen.dashensuperapp",
        "Hugging Face DistilBERT SST-2: https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        "Scikit-learn TF-IDF: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html",
        "PostgreSQL INSERT and ON CONFLICT: https://www.postgresql.org/docs/current/sql-insert.html",
    ]

    for reference in references:
        story.append(
            paragraph(
                html.escape(reference),
                "Reference",
            )
        )

    story.append(
        Spacer(1, 5 * mm)
    )
    story.append(
        callout(
            "The evidence points to a simple product strategy: "
            "protect what users already like, make transactions "
            "observable and reliable, remove authentication "
            "friction, and resolve complaints before frustration "
            "becomes churn.",
            LIGHT_GREEN,
        )
    )

    document.build(
        story,
        onFirstPage=draw_page,
        onLaterPages=draw_page,
    )

    reader = PdfReader(str(OUTPUT_PATH))
    page_count = len(reader.pages)

    if page_count > 15:
        raise RuntimeError(
            f"Report has {page_count} pages; maximum is 15."
        )

    extracted_text = "\n".join(
        page.extract_text() or ""
        for page in reader.pages
    )

    normalized_text = " ".join(
    extracted_text.split()
    )

    required_phrases = [
        "Customer Experience Analytics",
        "1,350",
        "Commercial Bank of Ethiopia",
        "Bank of Abyssinia",
        "Dashen",
        "Ethics",
        "References",
    ]

    missing_phrases = [
    phrase
    for phrase in required_phrases
    if phrase not in normalized_text
    ]

    if missing_phrases:
        raise RuntimeError(
            "PDF text validation failed. Missing: "
            f"{missing_phrases}"
        )

    print("\nFINAL REPORT VALIDATION")
    print("-" * 70)
    print(f"Output: {OUTPUT_PATH}")
    print(f"Pages: {page_count}")
    print(
        f"File size: "
        f"{OUTPUT_PATH.stat().st_size / 1_000_000:.2f} MB"
    )
    print("Required sections detected: True")
    print("Maximum page requirement passed: True")

    return OUTPUT_PATH


if __name__ == "__main__":
    build_report()