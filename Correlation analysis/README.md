# Correlation Analysis Demo

This repository contains implementations of advanced correlation and statistical dependency analysis, specifically tailored for financial asset portfolios and time-series data.

## Repository Structure

- **`data/raw/`**: Raw dataset storage (e.g., simulated and pulled asset returns/sentiment).
- **`notebooks/`**: Jupyter Notebooks for exploration, visualization, and validation.
- **`src/`**: Modularized, production-ready Python modules for data loading, preprocessing, and statistical computations.
- **`tests/`**: Unit test suite to ensure correctness of calculations and algorithms.
- **`scripts/`**: Executable scripts for running analysis workflows from the CLI.
- **`.github/workflows/`**: CI/CD automation for running unit tests.

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Explore the advanced correlation methods in the notebooks:
   - `notebooks/correlation_analysis.ipynb` (Basic & intermediate correlations)
   - `notebooks/advanced_correlation_analysis.ipynb` (Dynamic, lagged, partial, non-linear, tail dependencies)
