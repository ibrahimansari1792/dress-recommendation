"""
streamlit_app.py

Streamlit version of the Ladies' Dress Recommendation System, for deployment on
Streamlit Community Cloud. It is only a user interface: all ML logic (cleaning,
one-hot encoding, cosine similarity, ranking) is in preprocessing.py and recommender.py.

Run locally:
    streamlit run streamlit_app.py

Note: Similarity Score is cosine similarity shown as a percentage. It is NOT
accuracy or purchase probability. Dataset is synthetic (demonstration only).
"""

import os
import sys

import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from preprocessing import load_and_clean       # noqa: E402
from recommender import DressRecommender       # noqa: E402

# Flat layout: the CSV sits in the same folder as this file.
DATASET_PATH = os.path.join(BASE_DIR, "ladies_dresses.csv")

st.set_page_config(page_title="Ladies' Dress Recommendation System", page_icon="👗", layout="wide")


@st.cache_resource(show_spinner="Loading dataset and building feature vectors...")
def get_recommender():
    """Load + clean the dataset and fit the encoder once; reused across reruns."""
    return DressRecommender(load_and_clean(DATASET_PATH))


st.title("Ladies' Dress Recommendation System")
st.caption(
    "Content-based recommendation using one-hot encoding and cosine similarity. "
    "Uses a synthetic demonstration dataset."
)

try:
    rec = get_recommender()
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

opts = rec.get_options()
ANY = "Any"

with st.form("preferences"):
    c1, c2, c3, c4 = st.columns(4)
    category = c1.selectbox("Category", [ANY] + opts["categories"])
    dress_type = c2.selectbox("Dress Type", [ANY] + opts["dress_types"])
    color = c3.selectbox("Color", [ANY] + opts["colors"])
    fabric = c4.selectbox("Fabric", [ANY] + opts["fabrics"])

    c5, c6, c7, c8 = st.columns(4)
    size = c5.selectbox("Size", [ANY] + opts["sizes"])
    occasion = c6.selectbox("Occasion", [ANY] + opts["occasions"])
    season = c7.selectbox("Season", [ANY] + opts["seasons"])
    style = c8.selectbox("Style", [ANY] + opts["styles"])

    c9, c10, c11 = st.columns(3)
    budget_choice = c9.selectbox(
        "Maximum Budget (₹)",
        ["No limit", "500", "1000", "2000", "3000", "5000", "10000", "Custom"],
        index=3,
    )
    custom_budget = c10.number_input("Custom budget (₹, used if 'Custom')", min_value=0, value=2500, step=100)
    top_k = c11.selectbox("Number of Recommendations", [3, 5, 10], index=1)

    submitted = st.form_submit_button("Recommend Dresses", type="primary")


def resolve_budget():
    if budget_choice == "No limit":
        return None
    if budget_choice == "Custom":
        return float(custom_budget) if custom_budget > 0 else None
    return float(budget_choice)


def pick(value):
    return None if value == ANY else value


if submitted:
    result = rec.recommend(
        category=pick(category), dress_type=pick(dress_type), color=pick(color),
        fabric=pick(fabric), size=pick(size), occasion=pick(occasion),
        season=pick(season), style=pick(style),
        max_price=resolve_budget(), top_k=top_k,
    )

    products = result["results"]
    if result["message"]:
        (st.warning if not products else st.info)(result["message"])

    if products:
        st.subheader(f"Recommended for you ({len(products)})")
        cols = st.columns(3)
        for i, p in enumerate(products):
            with cols[i % 3].container(border=True):
                st.markdown(f"**{p['Product_Name']}**")
                st.caption(f"{p['Category']} · {p['Dress_Type']}")
                st.write(f"{p['Color']} · {p['Fabric']} · {p['Style']}")
                st.write(f"{p['Occasion']} · {p['Season']} · Sizes: {', '.join(p['Size'])}")
                m1, m2, m3 = st.columns(3)
                m1.metric("Price", f"₹{p['Price']:,.0f}")
                m2.metric("Rating", f"{p['Rating']}★")
                m3.metric("Similarity", f"{p['Similarity_Score']}%")
                st.caption(p["Match_Explanation"])
else:
    st.info("Choose your preferences and click **Recommend Dresses**.")

st.divider()
st.caption(
    "Similarity Score is the cosine similarity between your preference vector and the product vector. "
    "It is not model accuracy or purchase probability."
)
