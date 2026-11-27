"""
test_recommendation.py

Basic automated tests that actually exercise the recommendation pipeline:
dataset loading, cleaning, budget filtering, size filtering, top-k
behaviour, empty-result handling, and invalid-input handling.

Run from the project root:
    python -m pytest tests/test_recommendation.py -v
or:
    python tests/test_recommendation.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import config                      # noqa: E402
from preprocessing import load_and_clean, get_available_options  # noqa: E402
from recommender import DressRecommender                          # noqa: E402


class TestPreprocessing(unittest.TestCase):
    def setUp(self):
        self.df = load_and_clean(config.DATASET_PATH)

    def test_dataset_loads(self):
        self.assertGreater(len(self.df), 0, "Dataset should not be empty after cleaning.")

    def test_no_missing_values_in_key_columns(self):
        key_cols = ["Category", "Dress_Type", "Color", "Fabric", "Occasion", "Season", "Style"]
        for col in key_cols:
            self.assertFalse(self.df[col].isna().any(), f"{col} should have no missing values after cleaning.")

    def test_prices_are_positive(self):
        self.assertTrue((self.df["Price"] > 0).all(), "All prices should be positive after cleaning.")

    def test_ratings_within_range(self):
        self.assertTrue(((self.df["Rating"] >= 0) & (self.df["Rating"] <= 5)).all(),
                         "All ratings should be within [0, 5] after cleaning.")

    def test_no_duplicate_product_ids(self):
        self.assertEqual(self.df["Product_ID"].duplicated().sum(), 0,
                          "There should be no duplicate Product_ID values after cleaning.")

    def test_options_derived_from_dataset(self):
        options = get_available_options(self.df)
        self.assertTrue(set(options["categories"]).issubset(set(self.df["Category"].unique())))


class TestRecommender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = load_and_clean(config.DATASET_PATH)
        cls.rec = DressRecommender(df)

    def test_basic_recommendation_returns_results(self):
        result = self.rec.recommend(category="Kurti", color="Black", occasion="Casual",
                                     max_price=2000, top_k=5)
        self.assertLessEqual(len(result["results"]), 5)
        self.assertGreater(len(result["results"]), 0)

    def test_top_k_respected_when_enough_products_exist(self):
        result = self.rec.recommend(top_k=10)  # no filters -> plenty of products
        self.assertEqual(len(result["results"]), 10)

    def test_budget_filter_is_respected(self):
        max_price = 1500
        result = self.rec.recommend(max_price=max_price, top_k=10)
        for product in result["results"]:
            self.assertLessEqual(product["Price"], max_price)

    def test_zero_budget_gives_no_match_message(self):
        result = self.rec.recommend(category="Lehenga", max_price=1, top_k=5)
        self.assertEqual(len(result["results"]), 0)
        self.assertIn("budget", result["message"].lower())

    def test_invalid_size_gives_no_match_message(self):
        result = self.rec.recommend(size="NOT_A_REAL_SIZE", top_k=5)
        self.assertEqual(len(result["results"]), 0)
        self.assertIn("size", result["message"].lower())

    def test_changing_preferences_changes_results(self):
        result_a = self.rec.recommend(category="Kurti", top_k=5)
        result_b = self.rec.recommend(category="Saree", top_k=5)
        ids_a = {p["Product_ID"] for p in result_a["results"]}
        ids_b = {p["Product_ID"] for p in result_b["results"]}
        self.assertNotEqual(ids_a, ids_b, "Different preferences should generally yield different results.")

    def test_any_preferences_still_returns_results(self):
        result = self.rec.recommend(category="Any", color="Any", top_k=5)
        self.assertGreater(len(result["results"]), 0)

    def test_similarity_score_within_valid_range(self):
        result = self.rec.recommend(category="Gown", occasion="Party", top_k=5)
        for product in result["results"]:
            self.assertGreaterEqual(product["Similarity_Score"], 0)
            self.assertLessEqual(product["Similarity_Score"], 100)

    def test_each_result_has_an_explanation(self):
        result = self.rec.recommend(category="Dress", color="Red", top_k=3)
        for product in result["results"]:
            self.assertTrue(product["Match_Explanation"])

    def test_rating_breaks_ties_between_equal_similarity(self):
        result = self.rec.recommend(category="Kurti", top_k=10)
        top = result["results"]
        for a, b in zip(top, top[1:]):
            if a["Similarity_Score"] == b["Similarity_Score"]:
                self.assertGreaterEqual(a["Rating"], b["Rating"])

    def test_invalid_top_k_falls_back_gracefully(self):
        result = self.rec.recommend(category="Kurti", top_k="not-a-number")
        self.assertGreater(len(result["results"]), 0)


if __name__ == "__main__":
    unittest.main()
