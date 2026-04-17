"""
Test script for the data augmentation tool.

Run with: python test_augmenter.py
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from data_augmenter import augment, augment_multi, compare


def create_sample_data():
    """Create a sample DataFrame with various column types."""
    np.random.seed(42)
    n = 100

    # Generate sample data
    data = {
        # Numeric columns
        "age": np.random.randint(18, 80, n),
        "salary": np.random.normal(60000, 20000, n).round(2),
        "score": np.random.uniform(0, 100, n).round(1),

        # Categorical columns
        "department": np.random.choice(
            ["Engineering", "Sales", "Marketing", "HR", "Finance"],
            n
        ),
        "status": np.random.choice(["Active", "Inactive", "Pending"], n),

        # Boolean column
        "is_manager": np.random.choice([True, False], n, p=[0.2, 0.8]),

        # DateTime column
        "hire_date": [
            datetime(2015, 1, 1) + timedelta(days=np.random.randint(0, 3000))
            for _ in range(n)
        ],

        # Free-form text column
        "bio": [
            f"Experienced professional with {np.random.randint(1, 20)} years in the industry. "
            f"Specializes in {np.random.choice(['data analysis', 'project management', 'software development', 'customer relations'])}. "
            f"Known for {np.random.choice(['leadership skills', 'technical expertise', 'creative problem solving', 'team collaboration'])}."
            for _ in range(n)
        ],
    }

    return pd.DataFrame(data)


def create_relational_data():
    """Create sample relational tables (customers, orders, products)."""
    np.random.seed(42)

    # Customers table
    customers = pd.DataFrame({
        "customer_id": range(1, 51),
        "name": [f"Customer {i}" for i in range(1, 51)],
        "email": [f"customer{i}@example.com" for i in range(1, 51)],
        "region": np.random.choice(["North", "South", "East", "West"], 50),
        "signup_date": [
            datetime(2020, 1, 1) + timedelta(days=np.random.randint(0, 1000))
            for _ in range(50)
        ],
    })

    # Products table
    products = pd.DataFrame({
        "product_id": range(1, 21),
        "product_name": [f"Product {i}" for i in range(1, 21)],
        "category": np.random.choice(["Electronics", "Clothing", "Food", "Books"], 20),
        "price": np.random.uniform(10, 500, 20).round(2),
    })

    # Orders table (references customers and products)
    n_orders = 200
    orders = pd.DataFrame({
        "order_id": range(1, n_orders + 1),
        "customer_id": np.random.choice(customers["customer_id"], n_orders),
        "product_id": np.random.choice(products["product_id"], n_orders),
        "quantity": np.random.randint(1, 10, n_orders),
        "order_date": [
            datetime(2022, 1, 1) + timedelta(days=np.random.randint(0, 730))
            for _ in range(n_orders)
        ],
    })

    return {"customers": customers, "products": products, "orders": orders}


def test_single_table():
    """Test single table augmentation."""
    print("=" * 60)
    print("TEST: Single Table Augmentation")
    print("=" * 60)

    df = create_sample_data()
    print(f"\nOriginal DataFrame: {len(df)} rows, {len(df.columns)} columns")
    print(f"Columns: {list(df.columns)}")
    print("\nOriginal sample:")
    print(df.head(3).to_string())

    # Generate synthetic data
    print("\nGenerating synthetic data...")
    synthetic_df = augment(df, n_rows=100, use_llm=False, seed=42)

    print(f"\nSynthetic DataFrame: {len(synthetic_df)} rows")
    print("\nSynthetic sample:")
    print(synthetic_df.head(3).to_string())

    # Compare results
    print("\n" + "-" * 40)
    print("Comparing original vs synthetic:")
    print("-" * 40)
    comparison = compare(df, synthetic_df)

    print("\nColumn Statistics Comparison:")
    print(comparison["statistics"].to_string())

    print("\nCorrelation Similarity Score:", f"{comparison['correlation_similarity']:.3f}")
    print("Overall Quality Score:", f"{comparison['quality_score']:.3f}")

    return synthetic_df


def test_multi_table():
    """Test multi-table relational augmentation."""
    print("\n" + "=" * 60)
    print("TEST: Multi-Table Relational Augmentation")
    print("=" * 60)

    tables = create_relational_data()

    print("\nOriginal tables:")
    for name, df in tables.items():
        print(f"  {name}: {len(df)} rows, {len(df.columns)} columns")

    # Define relationships
    relationships = [
        {
            "parent_table": "customers",
            "parent_key": "customer_id",
            "child_table": "orders",
            "child_key": "customer_id",
        },
        {
            "parent_table": "products",
            "parent_key": "product_id",
            "child_table": "orders",
            "child_key": "product_id",
        },
    ]

    print("\nGenerating synthetic relational data...")
    synthetic_tables = augment_multi(
        tables,
        relationships=relationships,
        use_llm=False,
        seed=42,
    )

    print("\nSynthetic tables:")
    for name, df in synthetic_tables.items():
        print(f"  {name}: {len(df)} rows")

    # Verify referential integrity
    print("\nVerifying referential integrity:")
    synth_customer_ids = set(synthetic_tables["customers"]["customer_id"])
    order_customer_ids = set(synthetic_tables["orders"]["customer_id"])
    integrity_ok = order_customer_ids.issubset(synth_customer_ids)
    print(f"  Orders -> Customers: {'✓ Valid' if integrity_ok else '✗ Invalid'}")

    synth_product_ids = set(synthetic_tables["products"]["product_id"])
    order_product_ids = set(synthetic_tables["orders"]["product_id"])
    integrity_ok = order_product_ids.issubset(synth_product_ids)
    print(f"  Orders -> Products: {'✓ Valid' if integrity_ok else '✗ Invalid'}")

    return synthetic_tables


def test_comparison_tool():
    """Test the comparison functionality in detail."""
    print("\n" + "=" * 60)
    print("TEST: Detailed Comparison Analysis")
    print("=" * 60)

    df = create_sample_data()
    synthetic_df = augment(df, use_llm=False, seed=123)

    comparison = compare(df, synthetic_df, detailed=True)

    print("\nDistribution Comparison (per column):")
    for col, stats in comparison["column_details"].items():
        print(f"\n  {col}:")
        for key, value in stats.items():
            if isinstance(value, float):
                print(f"    {key}: {value:.4f}")
            else:
                print(f"    {key}: {value}")

    print("\nOverall Metrics:")
    print(f"  Quality Score: {comparison['quality_score']:.3f}")
    print(f"  Correlation Similarity: {comparison['correlation_similarity']:.3f}")
    print(f"  Distribution Similarity: {comparison['distribution_similarity']:.3f}")


if __name__ == "__main__":
    print("Data Augmentation Tool - Test Suite")
    print("====================================\n")

    try:
        test_single_table()
        test_multi_table()
        test_comparison_tool()
        print("\n" + "=" * 60)
        print("All tests completed successfully!")
        print("=" * 60)
    except Exception as e:
        print(f"\nError during testing: {e}")
        raise
