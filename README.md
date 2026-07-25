# Gemma SQL Copilot

An AI-powered SQL copilot built with Google's Gemma model for translating natural language queries to SQL and evaluating database performance.

## Project Structure

```
gemma-sql-copilot/
├── data/           # Dataset files and database schemas
├── notebooks/      # Jupyter notebooks for experiments and EDA
├── results/        # Evaluation outputs and generated artifacts
├── prepare_data.py # Script for data preprocessing
├── evaluator.py    # Script for evaluating SQL generation quality
├── app.py          # Main application entry point
├── requirements.txt# Project Python dependencies
├── README.md       # Project documentation
├── .env.example    # Example environment variable configuration
└── .gitignore      # Git ignore patterns
```

## Setup & Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and set your credentials.

## Usage

- **Prepare Data**: `python prepare_data.py`
- **Verify Dataset**: `python test_data_prep.py`
- **Evaluate**: `python evaluator.py`
- **Run App**: `python app.py`

## Known Data Quirks

- **Inherently Ambiguous Queries**: Out of 66,788 training rows (~0.0015%), 1 conflicting prompt exists in the source dataset (`b-mc2/sql-create-context`) where identical question/schema prompts map to different aggregate SQL queries (e.g. `MIN` vs `MAX`).

