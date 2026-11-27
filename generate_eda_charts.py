"""
generate_eda_charts.py

Exploratory Data Analysis for the Ladies' Dress dataset.
Generates chart images (from the ACTUAL cleaned dataset) into ../visualizations/

This script mirrors the analysis shown in dress_recommendation.ipynb, kept
as a standalone script so charts can be regenerated without a notebook
environment.
"""

import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
import config                          # noqa: E402
from preprocessing import load_and_clean  # noqa: E402

sns.set_theme(style="whitegrid")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "visualizations")
os.makedirs(OUT_DIR, exist_ok=True)


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, bbox_inches="tight", dpi=120)
    plt.close(fig)
    print("Saved:", path)


def main():
    df = load_and_clean(config.DATASET_PATH)

    # 1. Number of products by category
    fig, ax = plt.subplots(figsize=(8, 5))
    order = df["Category"].value_counts().index
    sns.countplot(data=df, y="Category", order=order, color="#7a2e3a", ax=ax)
    ax.set_title("Number of Products by Category")
    ax.set_xlabel("Count")
    ax.set_ylabel("Category")
    save(fig, "category_distribution.png")

    # 2. Price distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["Price"], bins=30, color="#b08d57", ax=ax)
    ax.set_title("Price Distribution")
    ax.set_xlabel("Price (INR)")
    save(fig, "price_distribution.png")

    # 3. Rating distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["Rating"], bins=15, color="#5c2029", ax=ax)
    ax.set_title("Rating Distribution")
    ax.set_xlabel("Rating (out of 5)")
    save(fig, "rating_distribution.png")

    # 4. Popular colors
    fig, ax = plt.subplots(figsize=(8, 5))
    order = df["Color"].value_counts().index
    sns.countplot(data=df, y="Color", order=order, color="#7a2e3a", ax=ax)
    ax.set_title("Product Count by Color")
    save(fig, "color_popularity.png")

    # 5. Products by occasion
    fig, ax = plt.subplots(figsize=(8, 5))
    order = df["Occasion"].value_counts().index
    sns.countplot(data=df, y="Occasion", order=order, color="#b08d57", ax=ax)
    ax.set_title("Products by Occasion")
    save(fig, "occasion_distribution.png")

    # 6. Products by season
    fig, ax = plt.subplots(figsize=(8, 5))
    order = df["Season"].value_counts().index
    sns.countplot(data=df, y="Season", order=order, color="#5c2029", ax=ax)
    ax.set_title("Products by Season")
    save(fig, "season_distribution.png")

    # 7. Average price by category
    fig, ax = plt.subplots(figsize=(8, 5))
    avg_price = df.groupby("Category")["Price"].mean().sort_values(ascending=False)
    sns.barplot(x=avg_price.values, y=avg_price.index, color="#7a2e3a", ax=ax)
    ax.set_title("Average Price by Category")
    ax.set_xlabel("Average Price (INR)")
    save(fig, "avg_price_by_category.png")

    print("\nEDA chart generation complete.")


if __name__ == "__main__":
    main()
