"""
Data Augmenter - Generate synthetic data from pandas DataFrames.

Usage:
    from data_augmenter import augment, augment_multi, compare

    # Single table
    synthetic_df = augment(df)

    # Multiple relational tables
    synthetic_tables = augment_multi(tables, relationships)

    # Compare original vs synthetic
    comparison = compare(original_df, synthetic_df)
"""

from data_augmenter.core import (
    augment,
    augment_multi,
    compare,
    detect_column_types,
    ColumnType,
    OllamaTextGenerator,
)

__version__ = "0.1.0"

__all__ = [
    "augment",
    "augment_multi",
    "compare",
    "detect_column_types",
    "ColumnType",
    "OllamaTextGenerator",
    "__version__",
]
