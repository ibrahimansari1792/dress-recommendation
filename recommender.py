"""
recommender.py

Implements the core Content-Based Recommendation logic:

    Product attributes  --(OneHotEncoding)-->  Product Feature Vectors
    User preferences     --(same encoder)-->    User Preference Vector
    Cosine Similarity(User Vector, Each Product Vector)
    -> Rank products by similarity (Rating as secondary tie-breaker)
    -> Apply hard filters (budget, size) BEFORE ranking
    -> Return Top-K recommendations with an explanation per product

This is NOT a classification/regression model. There is no ground-truth
label being predicted. It is a similarity-based content recommender, and
similarity scores should never be described as "accuracy" or "probability".
"""

from typing import Optional
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics.pairwise import cosine_similarity

from preprocessing import CATEGORICAL_FEATURES, get_available_options


class DressRecommender:
    """
    Content-based recommender for the ladies' dress dataset.

    The encoder is FIT ONCE on the full product dataset. User preferences
    are transformed using this SAME fitted encoder, guaranteeing the user
    vector lives in the same feature space as the product vectors.
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)
        self.encoder = OneHotEncoder(handle_unknown="ignore")
        # Fit on the categorical similarity features only.
        self._feature_matrix = self.encoder.fit_transform(
            self.df[CATEGORICAL_FEATURES]
        ).toarray()
        self.options = get_available_options(self.df)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def get_options(self) -> dict:
        return self.options

    def recommend(
        self,
        category: Optional[str] = None,
        dress_type: Optional[str] = None,
        color: Optional[str] = None,
        fabric: Optional[str] = None,
        size: Optional[str] = None,
        occasion: Optional[str] = None,
        season: Optional[str] = None,
        style: Optional[str] = None,
        max_price: Optional[float] = None,
        top_k: int = 5,
    ) -> dict:
        """
        Main entry point. Returns a dict:
            {
              "results": [ {...product + Similarity_Score + Match_Explanation}, ... ],
              "message": "" or a helpful message,
              "relaxed": bool  (True if soft filters had to be relaxed as a fallback)
            }
        """
        top_k = self._sanitize_top_k(top_k)

        working_df = self.df.copy()
        feature_matrix = self._feature_matrix.copy()

        # ---------- HARD FILTERS (strictly respected) ----------
        # 1. Size availability
        if size and size.lower() != "any":
            mask = working_df["Size"].apply(lambda sizes: size in sizes)
            working_df = working_df[mask]
            feature_matrix = feature_matrix[mask.values]

        if working_df.empty:
            return {
                "results": [],
                "message": ("No products are currently available in the selected size. "
                            "Try another size or remove the size filter."),
                "relaxed": False,
            }

        # 2. Budget (max price)
        if max_price is not None:
            try:
                max_price = float(max_price)
            except (TypeError, ValueError):
                max_price = None

        if max_price is not None and max_price > 0:
            mask = (working_df["Price"] <= max_price).values
            filtered_df = working_df[mask]
            filtered_matrix = feature_matrix[mask]
            if filtered_df.empty:
                return {
                    "results": [],
                    "message": ("No dresses matched your selected budget. "
                                "Try increasing your maximum budget or changing another preference."),
                    "relaxed": False,
                }
            working_df = filtered_df
            feature_matrix = filtered_matrix

        # ---------- BUILD USER PREFERENCE VECTOR (SOFT PREFERENCES) ----------
        prefs = {
            "Category": category,
            "Dress_Type": dress_type,
            "Color": color,
            "Fabric": fabric,
            "Occasion": occasion,
            "Season": season,
            "Style": style,
        }
        # Track which preferences were actually specified (not None / "any" / "")
        active_prefs = {
            k: v for k, v in prefs.items()
            if v and str(v).strip().lower() not in ("", "any")
        }

        results_df, similarities, relaxed = self._similarity_rank(
            working_df, feature_matrix, active_prefs
        )

        if results_df.empty:
            return {
                "results": [],
                "message": ("No dresses matched your selected preferences. "
                            "Try increasing your budget, changing the size, or relaxing another filter."),
                "relaxed": False,
            }

        top_results = self._to_output(results_df, similarities, active_prefs, top_k)

        message = ""
        if len(top_results) < top_k:
            message = (f"Only {len(top_results)} matching product(s) were found for your "
                       f"preferences (requested {top_k}).")
        if relaxed:
            message = (message + " " if message else "") + \
                "Some preferences were relaxed to still show you relevant results."

        return {"results": top_results, "message": message, "relaxed": relaxed}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _sanitize_top_k(self, top_k) -> int:
        try:
            top_k = int(top_k)
        except (TypeError, ValueError):
            top_k = 5
        if top_k not in (3, 5, 10):
            # allow custom values too, but keep within a sane range
            top_k = max(1, min(top_k, 20))
        return top_k

    def _build_user_vector(self, active_prefs: dict) -> np.ndarray:
        """
        Build a single-row DataFrame representing the user's preferences,
        filling unspecified fields with a neutral placeholder so the
        SAME fitted encoder can transform it. Unspecified categorical
        columns contribute an all-zero one-hot slice (via handle_unknown='ignore'),
        meaning they do not push similarity toward any specific value.
        """
        row = {}
        for col in CATEGORICAL_FEATURES:
            if col in active_prefs:
                row[col] = active_prefs[col]
            else:
                row[col] = "__UNSPECIFIED__"  # unknown token -> encoder ignores it -> all zeros
        user_df = pd.DataFrame([row])
        user_vector = self.encoder.transform(user_df[CATEGORICAL_FEATURES]).toarray()
        return user_vector

    def _similarity_rank(self, working_df: pd.DataFrame, feature_matrix: np.ndarray,
                          active_prefs: dict):
        """
        Calculate cosine similarity between the user vector and all
        remaining (hard-filtered) products, then sort by similarity
        (descending), using Rating as a secondary tie-breaker.

        If NO soft preferences were specified at all, similarity is
        undefined (zero vector) -- fall back to Rating-based ranking only.
        """
        relaxed = False

        if not active_prefs:
            # No soft preferences given -> rank by rating only.
            sims = np.zeros(len(working_df))
            out_df = working_df.copy()
            out_df["_similarity"] = sims
            out_df = out_df.sort_values(by=["Rating"], ascending=False)
            return out_df, out_df["_similarity"].values, relaxed

        user_vector = self._build_user_vector(active_prefs)
        sims = cosine_similarity(user_vector, feature_matrix)[0]
        # Round to remove floating-point noise, so products with the same
        # similarity are truly tied and Rating can act as the tie-breaker.
        sims = np.round(sims, 6)

        out_df = working_df.copy()
        out_df["_similarity"] = sims

        # If every similarity is 0 (no product shares any attribute with the
        # user's soft preferences), relax by falling back to rating-only order
        # instead of returning nothing (hard filters like budget/size already applied).
        if np.all(sims == 0):
            relaxed = True
            out_df = out_df.sort_values(by=["Rating"], ascending=False)
        else:
            out_df = out_df.sort_values(by=["_similarity", "Rating"], ascending=[False, False])

        return out_df, out_df["_similarity"].values, relaxed

    def _to_output(self, ranked_df: pd.DataFrame, similarities, active_prefs: dict, top_k: int):
        top_df = ranked_df.head(top_k)
        results = []
        for _, row in top_df.iterrows():
            sim_score = float(row["_similarity"])
            explanation = self._build_explanation(row, active_prefs, sim_score)
            results.append({
                "Product_ID": row["Product_ID"],
                "Product_Name": row["Product_Name"],
                "Category": row["Category"],
                "Dress_Type": row["Dress_Type"],
                "Color": row["Color"],
                "Fabric": row["Fabric"],
                "Size": row["Size"],
                "Occasion": row["Occasion"],
                "Season": row["Season"],
                "Style": row["Style"],
                "Price": round(float(row["Price"]), 2),
                "Rating": round(float(row["Rating"]), 1),
                "Similarity_Score": round(sim_score * 100, 1),  # displayed as a percentage
                "Match_Explanation": explanation,
            })
        return results

    def _build_explanation(self, row, active_prefs: dict, sim_score: float) -> str:
        """Generate a per-product explanation from the ATTRIBUTES THAT ACTUALLY MATCH."""
        matched = [col.replace("_", " ").lower() for col, val in active_prefs.items()
                   if str(row[col]).lower() == str(val).lower()]

        if matched:
            if len(matched) == 1:
                joined = matched[0]
            else:
                joined = ", ".join(matched[:-1]) + " and " + matched[-1]
            return f"Recommended because it matches your selected {joined}."
        elif active_prefs and sim_score == 0:
            return "Shown as a close alternative since no products matched every selected preference."
        else:
            return f"Recommended based on its high customer rating ({row['Rating']}/5)."
