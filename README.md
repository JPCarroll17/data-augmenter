# Data Augmenter

Generate synthetic data from pandas DataFrames that preserves statistical properties while containing none of the original data.

## Installation

```bash
pip install git+https://github.com/JPCarroll17/data-augmenter.git
```

## Usage

### Single Table

```python
from data_augmenter import augment

synthetic_df = augment(df)

# With options
synthetic_df = augment(
    df,
    n_rows=1000,              # Output size (default: same as input)
    use_llm=True,             # Use Ollama for text columns
    ollama_model="llama3.2",  # Ollama model
    synthesizer="copula",     # "copula" (fast) or "ctgan" (more accurate)
    seed=42                   # Reproducibility
)
```

### Multiple Relational Tables

```python
from data_augmenter import augment_multi

tables = {
    "customers": customers_df,
    "orders": orders_df,
}

relationships = [{
    "parent_table": "customers",
    "parent_key": "customer_id",
    "child_table": "orders",
    "child_key": "customer_id"
}]

synthetic_tables = augment_multi(tables, relationships)
```

### Compare Original vs Synthetic

```python
from data_augmenter import compare

result = compare(original_df, synthetic_df)

print(result["quality_score"])           # 0-1 overall score
print(result["correlation_similarity"])  # How well correlations match
print(result["distribution_similarity"]) # How well distributions match
print(result["statistics"])              # Side-by-side stats table
```

## Features

- **Auto type detection**: Identifies numeric, categorical, datetime, boolean, and free-form text columns
- **Statistical preservation**: Uses SDV GaussianCopula to maintain distributions and correlations
- **LLM text generation**: Optional Ollama integration for realistic free-form text
- **Relational support**: Preserves foreign key relationships across multiple tables
- **Comparison tools**: Assess synthetic data quality with statistical metrics

## Requirements

- Python 3.10+
- Ollama (optional, for LLM-based text generation)
