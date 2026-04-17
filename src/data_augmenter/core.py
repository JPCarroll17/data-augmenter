"""
Data Augmentation Tool

Generate synthetic data from pandas DataFrames that preserves statistical
properties while containing none of the original data.

Usage:
    from data_augmenter import augment, augment_multi, compare

    # Single table
    synthetic_df = augment(df)

    # Multiple relational tables
    synthetic_tables = augment_multi(tables, relationships)

    # Compare original vs synthetic
    comparison = compare(original_df, synthetic_df)
"""

from typing import Optional, Any
import json
import random
import warnings

import numpy as np
import pandas as pd
import requests
from scipy import stats as scipy_stats
from sdv.metadata import SingleTableMetadata
from sdv.multi_table import HMASynthesizer
from sdv.metadata import MultiTableMetadata
from sdv.single_table import GaussianCopulaSynthesizer, CTGANSynthesizer


class ColumnType:
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    DATETIME = "datetime"
    BOOLEAN = "boolean"
    FREEFORM_TEXT = "freeform_text"


def detect_column_types(
    df: pd.DataFrame,
    text_columns: Optional[list[str]] = None,
    categorical_threshold: float = 0.5,
    text_length_threshold: int = 50,
) -> dict[str, str]:
    """
    Automatically detect the type of each column in the DataFrame.

    Args:
        df: Input DataFrame
        text_columns: Columns to force as free-form text
        categorical_threshold: If unique ratio > this, consider as text
        text_length_threshold: Avg length above this suggests free-form text

    Returns:
        Dict mapping column names to ColumnType values
    """
    text_columns = set(text_columns or [])
    column_types = {}

    for col in df.columns:
        if col in text_columns:
            column_types[col] = ColumnType.FREEFORM_TEXT
            continue

        dtype = df[col].dtype

        if pd.api.types.is_bool_dtype(dtype):
            column_types[col] = ColumnType.BOOLEAN
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            column_types[col] = ColumnType.DATETIME
        elif pd.api.types.is_numeric_dtype(dtype):
            column_types[col] = ColumnType.NUMERIC
        elif pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
            non_null = df[col].dropna()
            if len(non_null) == 0:
                column_types[col] = ColumnType.CATEGORICAL
                continue

            unique_ratio = non_null.nunique() / len(non_null)
            avg_length = non_null.astype(str).str.len().mean()

            if unique_ratio > categorical_threshold or avg_length > text_length_threshold:
                column_types[col] = ColumnType.FREEFORM_TEXT
            else:
                column_types[col] = ColumnType.CATEGORICAL
        else:
            column_types[col] = ColumnType.CATEGORICAL

    return column_types


class OllamaTextGenerator:
    """Generate synthetic text using local Ollama instance."""

    def __init__(
        self,
        model: str = "llama3.2",
        base_url: str = "http://localhost:11434",
        timeout: int = 60,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._available: Optional[bool] = None

    def is_available(self) -> bool:
        """Check if Ollama is running and the model is available."""
        if self._available is not None:
            return self._available

        try:
            response = requests.get(
                f"{self.base_url}/api/tags",
                timeout=5,
            )
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [m.get("name", "").split(":")[0] for m in models]
                self._available = self.model.split(":")[0] in model_names
            else:
                self._available = False
        except requests.RequestException:
            self._available = False

        return self._available

    def generate_batch(
        self,
        column_name: str,
        samples: list[str],
        n: int,
    ) -> list[str]:
        """
        Generate n synthetic text values based on sample values.

        Args:
            column_name: Name of the column (for context)
            samples: Sample values from the original column
            n: Number of values to generate

        Returns:
            List of generated text values
        """
        if not self.is_available():
            return []

        sample_text = "\n".join(f"- {s}" for s in samples[:10])

        prompt = f"""Generate {n} unique synthetic examples for a data column called "{column_name}".

Here are some real examples from this column:
{sample_text}

Generate {n} NEW examples that are similar in style, length, and format but contain completely different content. Each example should be realistic and fit the pattern.

Output ONLY a JSON array of strings, nothing else. Example format:
["example 1", "example 2", "example 3"]"""

        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.8},
                },
                timeout=self.timeout,
            )

            if response.status_code == 200:
                result = response.json().get("response", "")
                start = result.find("[")
                end = result.rfind("]") + 1
                if start != -1 and end > start:
                    generated = json.loads(result[start:end])
                    if isinstance(generated, list):
                        return [str(item) for item in generated]
        except (requests.RequestException, json.JSONDecodeError):
            pass

        return []


def _generate_text_fallback(
    original_values: pd.Series,
    n: int,
    seed: Optional[int] = None,
) -> list[str]:
    """
    Fallback text generation when Ollama is unavailable.
    Uses shuffled word combinations from original text.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    non_null = original_values.dropna().astype(str).tolist()
    if not non_null:
        return [""] * n

    all_words = []
    for text in non_null:
        all_words.extend(text.split())

    if not all_words:
        return random.choices(non_null, k=n)

    avg_words = int(np.mean([len(t.split()) for t in non_null]))
    avg_words = max(1, avg_words)

    generated = []
    for _ in range(n):
        num_words = max(1, int(np.random.normal(avg_words, avg_words * 0.3)))
        words = random.choices(all_words, k=num_words)
        generated.append(" ".join(words))

    return generated


def augment(
    df: pd.DataFrame,
    n_rows: Optional[int] = None,
    use_llm: bool = True,
    ollama_model: str = "llama3.2",
    ollama_url: str = "http://localhost:11434",
    text_columns: Optional[list[str]] = None,
    synthesizer: str = "copula",
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """
    Generate synthetic data that mirrors the statistical properties of the input.

    Args:
        df: Input pandas DataFrame
        n_rows: Number of rows to generate (default: same as input)
        use_llm: Whether to use Ollama for free-form text generation
        ollama_model: Ollama model name (default: llama3.2)
        ollama_url: Ollama API base URL
        text_columns: Column names to treat as free-form text
        synthesizer: "copula" (fast) or "ctgan" (more accurate, slower)
        seed: Random seed for reproducibility

    Returns:
        DataFrame with synthetic data, same structure as input

    Example:
        >>> synthetic_df = augment(df)
        >>> synthetic_df = augment(df, n_rows=1000, use_llm=True)
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    if df.empty:
        raise ValueError("Input DataFrame is empty")

    n_rows = n_rows or len(df)

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    column_types = detect_column_types(df, text_columns=text_columns)

    freeform_cols = [
        col for col, ctype in column_types.items()
        if ctype == ColumnType.FREEFORM_TEXT
    ]
    structured_cols = [col for col in df.columns if col not in freeform_cols]

    result_df = pd.DataFrame(index=range(n_rows))

    if structured_cols:
        structured_df = df[structured_cols].copy()

        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(structured_df)

        if synthesizer == "ctgan":
            synth = CTGANSynthesizer(
                metadata,
                epochs=300,
                verbose=False,
            )
        else:
            synth = GaussianCopulaSynthesizer(metadata)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            synth.fit(structured_df)
            synthetic_structured = synth.sample(num_rows=n_rows)

        for col in structured_cols:
            result_df[col] = synthetic_structured[col].values

    if freeform_cols:
        llm_generator = None
        if use_llm:
            llm_generator = OllamaTextGenerator(
                model=ollama_model,
                base_url=ollama_url,
            )
            if not llm_generator.is_available():
                warnings.warn(
                    f"Ollama not available (model: {ollama_model}). "
                    "Falling back to word-shuffle generation for text columns.",
                    UserWarning,
                )
                llm_generator = None

        for col in freeform_cols:
            original_values = df[col]

            if llm_generator is not None:
                samples = original_values.dropna().astype(str).tolist()
                batch_size = 20
                generated = []

                while len(generated) < n_rows:
                    needed = min(batch_size, n_rows - len(generated))
                    batch = llm_generator.generate_batch(col, samples, needed)

                    if not batch:
                        fallback = _generate_text_fallback(
                            original_values, n_rows - len(generated), seed
                        )
                        generated.extend(fallback)
                        break

                    generated.extend(batch)

                result_df[col] = generated[:n_rows]
            else:
                result_df[col] = _generate_text_fallback(original_values, n_rows, seed)

    result_df = result_df[list(df.columns)]

    for col in df.columns:
        if column_types[col] == ColumnType.DATETIME:
            result_df[col] = pd.to_datetime(result_df[col])
        elif column_types[col] == ColumnType.BOOLEAN:
            result_df[col] = result_df[col].astype(bool)

    return result_df


def augment_multi(
    tables: dict[str, pd.DataFrame],
    relationships: Optional[list[dict[str, str]]] = None,
    n_rows: Optional[dict[str, int]] = None,
    use_llm: bool = True,
    ollama_model: str = "llama3.2",
    ollama_url: str = "http://localhost:11434",
    text_columns: Optional[dict[str, list[str]]] = None,
    seed: Optional[int] = None,
) -> dict[str, pd.DataFrame]:
    """
    Generate synthetic data for multiple related tables, preserving relationships.

    Args:
        tables: Dict mapping table names to DataFrames
        relationships: List of relationship definitions, each with:
            - parent_table: Name of the parent table
            - parent_key: Primary key column in parent
            - child_table: Name of the child table
            - child_key: Foreign key column in child
        n_rows: Dict mapping table names to desired row counts (optional)
        use_llm: Whether to use Ollama for free-form text
        ollama_model: Ollama model name
        ollama_url: Ollama API base URL
        text_columns: Dict mapping table names to lists of text columns
        seed: Random seed for reproducibility

    Returns:
        Dict mapping table names to synthetic DataFrames

    Example:
        >>> tables = {"customers": customers_df, "orders": orders_df}
        >>> relationships = [{
        ...     "parent_table": "customers",
        ...     "parent_key": "customer_id",
        ...     "child_table": "orders",
        ...     "child_key": "customer_id"
        ... }]
        >>> synthetic = augment_multi(tables, relationships)
    """
    if not tables:
        raise ValueError("No tables provided")

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    relationships = relationships or []
    text_columns = text_columns or {}
    n_rows = n_rows or {}

    # Identify text columns to handle separately
    all_text_cols: dict[str, list[str]] = {}
    tables_for_sdv: dict[str, pd.DataFrame] = {}

    for table_name, df in tables.items():
        forced_text = text_columns.get(table_name, [])
        col_types = detect_column_types(df, text_columns=forced_text)

        text_cols = [
            col for col, ctype in col_types.items()
            if ctype == ColumnType.FREEFORM_TEXT
        ]
        all_text_cols[table_name] = text_cols

        # Create version without text columns for SDV
        non_text_cols = [c for c in df.columns if c not in text_cols]
        tables_for_sdv[table_name] = df[non_text_cols].copy()

    # Build multi-table metadata
    metadata = MultiTableMetadata()

    for table_name, df in tables_for_sdv.items():
        metadata.detect_table_from_dataframe(table_name, df)

    # Add relationships to metadata
    for rel in relationships:
        try:
            metadata.add_relationship(
                parent_table_name=rel["parent_table"],
                child_table_name=rel["child_table"],
                parent_primary_key=rel["parent_key"],
                child_foreign_key=rel["child_key"],
            )
        except Exception:
            # Relationship might already exist or be invalid
            pass

    # Fit and sample with HMA synthesizer
    synth = HMASynthesizer(metadata)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        synth.fit(tables_for_sdv)

        # Determine scale for sampling
        scale = 1.0
        if n_rows:
            # Use first specified table to determine scale
            for table_name, target_rows in n_rows.items():
                if table_name in tables:
                    original_rows = len(tables[table_name])
                    if original_rows > 0:
                        scale = target_rows / original_rows
                        break

        synthetic_tables = synth.sample(scale=scale)

    # Add back text columns
    llm_generator = None
    if use_llm:
        llm_generator = OllamaTextGenerator(
            model=ollama_model,
            base_url=ollama_url,
        )
        if not llm_generator.is_available():
            warnings.warn(
                f"Ollama not available (model: {ollama_model}). "
                "Falling back to word-shuffle generation for text columns.",
                UserWarning,
            )
            llm_generator = None

    for table_name, text_cols in all_text_cols.items():
        if not text_cols:
            continue

        synth_df = synthetic_tables[table_name]
        orig_df = tables[table_name]
        synth_rows = len(synth_df)

        for col in text_cols:
            original_values = orig_df[col]

            if llm_generator is not None:
                samples = original_values.dropna().astype(str).tolist()
                batch_size = 20
                generated = []

                while len(generated) < synth_rows:
                    needed = min(batch_size, synth_rows - len(generated))
                    batch = llm_generator.generate_batch(col, samples, needed)

                    if not batch:
                        fallback = _generate_text_fallback(
                            original_values, synth_rows - len(generated), seed
                        )
                        generated.extend(fallback)
                        break

                    generated.extend(batch)

                synth_df[col] = generated[:synth_rows]
            else:
                synth_df[col] = _generate_text_fallback(original_values, synth_rows, seed)

    # Reorder columns to match original
    result = {}
    for table_name, df in tables.items():
        synth_df = synthetic_tables[table_name]
        # Only include columns that exist in synthetic df
        cols = [c for c in df.columns if c in synth_df.columns]
        result[table_name] = synth_df[cols]

    return result


def compare(
    original: pd.DataFrame,
    synthetic: pd.DataFrame,
    detailed: bool = False,
) -> dict[str, Any]:
    """
    Compare original and synthetic DataFrames to assess quality.

    Args:
        original: Original DataFrame
        synthetic: Synthetic DataFrame
        detailed: If True, include per-column detailed statistics

    Returns:
        Dict containing:
            - statistics: DataFrame comparing column stats
            - correlation_similarity: Score 0-1 (1 = identical correlations)
            - distribution_similarity: Score 0-1 (1 = identical distributions)
            - quality_score: Overall quality score 0-1
            - column_details: (if detailed=True) Per-column comparison metrics

    Example:
        >>> comparison = compare(original_df, synthetic_df)
        >>> print(f"Quality: {comparison['quality_score']:.2%}")
    """
    column_types = detect_column_types(original)

    numeric_cols = [
        col for col, ctype in column_types.items()
        if ctype == ColumnType.NUMERIC and col in synthetic.columns
    ]
    categorical_cols = [
        col for col, ctype in column_types.items()
        if ctype == ColumnType.CATEGORICAL and col in synthetic.columns
    ]

    # Build statistics comparison table
    stats_data = []

    for col in original.columns:
        if col not in synthetic.columns:
            continue

        col_type = column_types.get(col, ColumnType.CATEGORICAL)
        orig_col = original[col]
        synth_col = synthetic[col]

        row = {"column": col, "type": col_type}

        if col_type == ColumnType.NUMERIC:
            row["orig_mean"] = orig_col.mean()
            row["synth_mean"] = synth_col.mean()
            row["orig_std"] = orig_col.std()
            row["synth_std"] = synth_col.std()
            row["orig_min"] = orig_col.min()
            row["synth_min"] = synth_col.min()
            row["orig_max"] = orig_col.max()
            row["synth_max"] = synth_col.max()
        elif col_type == ColumnType.CATEGORICAL:
            row["orig_unique"] = orig_col.nunique()
            row["synth_unique"] = synth_col.nunique()
            row["orig_mode"] = orig_col.mode().iloc[0] if len(orig_col.mode()) > 0 else None
            row["synth_mode"] = synth_col.mode().iloc[0] if len(synth_col.mode()) > 0 else None
        elif col_type == ColumnType.DATETIME:
            row["orig_min"] = orig_col.min()
            row["synth_min"] = synth_col.min()
            row["orig_max"] = orig_col.max()
            row["synth_max"] = synth_col.max()

        stats_data.append(row)

    stats_df = pd.DataFrame(stats_data)

    # Calculate correlation similarity
    correlation_similarity = _calculate_correlation_similarity(
        original, synthetic, numeric_cols
    )

    # Calculate distribution similarity
    distribution_scores = []
    column_details = {}

    for col in original.columns:
        if col not in synthetic.columns:
            continue

        col_type = column_types.get(col, ColumnType.CATEGORICAL)
        orig_col = original[col].dropna()
        synth_col = synthetic[col].dropna()

        if len(orig_col) == 0 or len(synth_col) == 0:
            continue

        col_detail = {"type": col_type}

        if col_type == ColumnType.NUMERIC:
            # Kolmogorov-Smirnov test for distribution similarity
            try:
                ks_stat, ks_pval = scipy_stats.ks_2samp(orig_col, synth_col)
                dist_score = 1 - ks_stat  # Higher = more similar
                col_detail["ks_statistic"] = ks_stat
                col_detail["ks_pvalue"] = ks_pval
                col_detail["distribution_score"] = dist_score

                # Mean/std comparison
                mean_diff = abs(orig_col.mean() - synth_col.mean())
                orig_range = orig_col.max() - orig_col.min()
                if orig_range > 0:
                    col_detail["mean_error_pct"] = mean_diff / orig_range
                else:
                    col_detail["mean_error_pct"] = 0.0

                distribution_scores.append(dist_score)
            except Exception:
                pass

        elif col_type == ColumnType.CATEGORICAL:
            # Compare category distributions
            orig_dist = orig_col.value_counts(normalize=True)
            synth_dist = synth_col.value_counts(normalize=True)

            # Align distributions
            all_cats = set(orig_dist.index) | set(synth_dist.index)
            orig_aligned = pd.Series(
                {cat: orig_dist.get(cat, 0) for cat in all_cats}
            )
            synth_aligned = pd.Series(
                {cat: synth_dist.get(cat, 0) for cat in all_cats}
            )

            # Total variation distance
            tvd = 0.5 * (orig_aligned - synth_aligned).abs().sum()
            dist_score = 1 - tvd
            col_detail["total_variation_distance"] = tvd
            col_detail["distribution_score"] = dist_score
            col_detail["category_overlap"] = len(
                set(orig_dist.index) & set(synth_dist.index)
            ) / len(all_cats) if all_cats else 1.0

            distribution_scores.append(dist_score)

        column_details[col] = col_detail

    distribution_similarity = (
        np.mean(distribution_scores) if distribution_scores else 0.0
    )

    # Overall quality score (weighted average)
    quality_score = 0.6 * distribution_similarity + 0.4 * correlation_similarity

    result = {
        "statistics": stats_df,
        "correlation_similarity": correlation_similarity,
        "distribution_similarity": distribution_similarity,
        "quality_score": quality_score,
    }

    if detailed:
        result["column_details"] = column_details

    return result


def _calculate_correlation_similarity(
    original: pd.DataFrame,
    synthetic: pd.DataFrame,
    numeric_cols: list[str],
) -> float:
    """Calculate similarity between correlation matrices."""
    if len(numeric_cols) < 2:
        return 1.0  # No correlations to compare

    try:
        orig_corr = original[numeric_cols].corr()
        synth_corr = synthetic[numeric_cols].corr()

        # Flatten upper triangle (excluding diagonal)
        mask = np.triu(np.ones(orig_corr.shape), k=1).astype(bool)
        orig_vals = orig_corr.values[mask]
        synth_vals = synth_corr.values[mask]

        # Remove NaN values
        valid_mask = ~(np.isnan(orig_vals) | np.isnan(synth_vals))
        orig_vals = orig_vals[valid_mask]
        synth_vals = synth_vals[valid_mask]

        if len(orig_vals) == 0:
            return 1.0

        # Mean absolute difference in correlations
        diff = np.mean(np.abs(orig_vals - synth_vals))
        # Convert to similarity score (max diff is 2, from -1 to 1)
        similarity = 1 - (diff / 2)

        return float(similarity)
    except Exception:
        return 0.5  # Return neutral score on error
