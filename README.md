# Ladies' Dress Recommendation System using Machine Learning

A content-based recommendation system that suggests ladies' dresses/products
based on user-selected preferences (category, color, fabric, occasion,
season, style, budget, size), built with Python, Flask, scikit-learn, and a
plain HTML/CSS/JavaScript frontend.

> **Status:** Fully functional, tested, and **deployed** on Streamlit Community Cloud.

> **Live app:** https://dress-recommender.streamlit.app/#ladies-dress-recommendation-system

---

## Quick Start (no installation)

**Just double-click `index.html`** in the project root. It opens in your browser and works
immediately — no Python, no server, no internet needed (apart from optional web fonts).

This standalone version (`standalone/` folder) embeds the cleaned dataset (`data.js`) and runs
the same content-based algorithm — one-hot encoding + cosine similarity, hard filters for size and
budget, rating as tie-breaker — in JavaScript (`engine.js`, a direct port of `backend/recommender.py`).
It was checked to give identical results to the Python backend on 300 random preference combinations.

The full Flask version (Python backend + API, as described below) is still included and is the
reference implementation for the ML methodology.

---

## Streamlit Version (for Streamlit Community Cloud)

`streamlit_app.py` is a Streamlit interface over the same Python recommender in `backend/`.

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

This version is **deployed on Streamlit Community Cloud**: **[YOUR-STREAMLIT-LINK]**

To deploy your own copy: push the project to a GitHub repo, then at
https://share.streamlit.io choose **Create app**, select the repo and branch, and set the main
file path to `streamlit_app.py`.

---

## 1. Introduction

Online shoppers browsing large dress catalogs often struggle to find items
that match several preferences at once (e.g. a black cotton kurti for a
casual outing, under a fixed budget, in a specific size). This project
builds a small, explainable Machine Learning system that recommends the
most relevant products from a catalog by comparing a user's stated
preferences against each product's attributes.

## 2. Problem Statement

Given a catalog of hundreds of dress products with multiple attributes
(category, type, color, fabric, size, occasion, season, style, price,
rating), and a user who specifies some or all of these preferences, return
the Top-K most relevant products — dynamically, without hardcoded rules.

## 3. Objectives

- Build a genuine **content-based recommendation system** (not a static
  filter page).
- Use real feature engineering, encoding, and **cosine similarity**.
- Treat budget and size as **hard filters**, and category/color/fabric/
  occasion/season/style as **soft preferences** that shape ranking.
- Provide a clean Flask API and a responsive web frontend.
- Keep the system simple, explainable, and beginner-friendly for a college
  viva.

## 4. Features Implemented

- Synthetic, diverse dataset of 420+ dress products (see Dataset section).
- Full preprocessing pipeline: missing-value handling, duplicate removal,
  invalid-value correction, type enforcement.
- Content-based recommender using **OneHotEncoding + Cosine Similarity**.
- Hard filters: **maximum budget** and **size availability**.
- Soft preferences: category, dress type, color, fabric, occasion, season,
  style — all optional ("Any").
- Secondary ranking by **rating** when similarity scores tie.
- Per-product **match explanation** generated from actually-matching
  attributes (never hardcoded).
- Flask REST API (`/api/health`, `/api/options`, `/api/recommend`).
- Responsive HTML/CSS/JS frontend with product cards.
- Graceful handling of "no results" cases (bad budget, unavailable size,
  no matching preferences).
- EDA notebook + standalone chart-generation script.
- 17 automated unit tests covering the real recommendation logic.

## 5. Technologies Used

| Layer            | Technology                              |
|-------------------|------------------------------------------|
| Backend            | Python, Flask                            |
| ML / Data          | pandas, NumPy, scikit-learn              |
| Similarity         | Cosine Similarity (scikit-learn)         |
| Encoding           | OneHotEncoder (scikit-learn)             |
| Visualization      | Matplotlib, Seaborn                      |
| Frontend           | HTML, CSS, JavaScript (vanilla, no framework) |
| Testing            | Python `unittest`                        |

No deep learning, neural networks, or LLMs are used — this is a classical,
explainable content-based recommender, appropriate for a college ML
micro-project.

## 6. Dataset

- **File:** `dataset/ladies_dresses.csv`
- **Size:** ~420 product records (plus a few intentionally duplicated/
  invalid rows to demonstrate cleaning).
- **Source:** **Synthetic demonstration dataset**, generated
  programmatically by `dataset/generate_dataset.py`. It does **not**
  represent real customer or sales data, and is intended purely for
  educational demonstration of the recommendation pipeline.
- **Columns:**

  | Column        | Type        | Description                                  |
  |---------------|-------------|-----------------------------------------------|
  | Product_ID    | string      | Unique product identifier                     |
  | Product_Name  | string      | Generated display name                        |
  | Category      | categorical | e.g. Kurti, Saree, Dress, Gown...             |
  | Dress_Type    | categorical | e.g. Anarkali, Bodycon, A-Line...             |
  | Color         | categorical | e.g. Black, Red, Navy...                      |
  | Fabric        | categorical | e.g. Cotton, Silk, Georgette...               |
  | Size          | list        | Available sizes, e.g. S, M, L                 |
  | Occasion      | categorical | e.g. Casual, Party, Wedding...                |
  | Season        | categorical | e.g. Summer, Winter, All Season               |
  | Style         | categorical | e.g. Traditional, Western, Bohemian...        |
  | Price         | numeric     | Price in INR                                  |
  | Rating        | numeric     | Rating out of 5                               |
  | Brand         | string      | Generated brand name                          |

  The dataset intentionally contains a few missing values, duplicate rows,
  and invalid values (negative price, out-of-range rating, empty category)
  to demonstrate that `preprocessing.py` handles them correctly.

To regenerate the dataset:

```bash
cd dataset
python generate_dataset.py
```

## 7. Machine Learning Methodology

**This is a Content-Based Recommendation System — not a classification or
regression model.** There is no train/test split and no predicted label;
instead, products are ranked by similarity to a user-defined preference
vector.

### 7.1 Feature Selection

Only attributes that meaningfully describe product *character* are used as
similarity features:

```
Category, Dress_Type, Color, Fabric, Occasion, Season, Style
```

- `Size` → treated as a **hard availability filter**, not a similarity
  feature.
- `Price` → treated as a **hard budget filter**.
- `Rating` → treated as a **secondary ranking factor** (tie-breaker), not
  a similarity feature.
- `Product_ID`, `Product_Name` → excluded entirely from recommendation
  logic.

### 7.2 Encoding

The seven categorical similarity features are transformed using
scikit-learn's `OneHotEncoder`, **fit once on the full product dataset**.
The exact same fitted encoder is then used to transform the user's
preference selections, guaranteeing the user vector lives in the same
feature space as every product vector.

Unspecified ("Any") preferences are encoded as an unknown token, which
`OneHotEncoder(handle_unknown="ignore")` maps to an all-zero slice —
so leaving a preference blank does not bias the similarity calculation
toward any particular value.

### 7.3 Similarity Calculation

```
Similarity(user, product) = CosineSimilarity(user_vector, product_vector)
```

Cosine similarity measures the angle between two vectors: with the
non-negative one-hot vectors used here, it ranges from 0 (no shared
attributes) to 1 (identical selected attributes). It is displayed to the
user as a **Similarity Score / Match Score percentage** — this is **not**
model accuracy or purchase probability.

### 7.4 Ranking Logic

1. Apply **hard filters** first: size availability, then maximum budget.
2. Build the user preference vector from the soft preferences supplied.
3. Compute cosine similarity against every remaining product.
4. Sort by similarity (descending); use **Rating** as a secondary
   tie-breaker.
5. If literally no soft preferences were given, rank by Rating alone.
6. If soft preferences share zero overlap with every remaining product,
   fall back to Rating-based ranking rather than returning nothing
   (hard filters are still respected) — the response tells the user this
   happened.
7. Return the Top-K products with a per-product similarity score and a
   generated match explanation.

### 7.5 Hard Filters vs. Soft Preferences

| Type          | Fields                                                   | Behaviour                          |
|---------------|-----------------------------------------------------------|-------------------------------------|
| Hard filter   | Size, Maximum Budget                                       | Products violating these are excluded entirely |
| Soft preference | Category, Dress Type, Color, Fabric, Occasion, Season, Style | Influence ranking via similarity, don't strictly eliminate |

## 8. System Architecture

```
Frontend (HTML/CSS/JS)
        |
        v
Flask REST API  (/api/health, /api/options, /api/recommend)
        |
        v
Recommendation Engine (recommender.py) -- OneHotEncoding + Cosine Similarity
        |
        v
Preprocessing (preprocessing.py) -- cleaning, validation
        |
        v
Dataset (dataset/ladies_dresses.csv)
```

## 9. Project Structure

```
Ladies-Dress-Recommendation-System/
├── index.html              # Standalone version: double-click to open
├── standalone/             # data.js, engine.js (JS port of recommender), app.js, style.css
├── backend/
│   ├── app.py              # Flask app & API endpoints
│   ├── preprocessing.py    # Data loading & cleaning
│   ├── recommender.py      # Content-based recommendation engine
│   └── config.py           # Paths & simple config
│
├── dataset/
│   ├── ladies_dresses.csv        # Generated dataset (420+ records)
│   └── generate_dataset.py       # Synthetic dataset generator
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── notebooks/
│   ├── dress_recommendation.ipynb   # EDA + methodology walkthrough
│   └── generate_eda_charts.py       # Standalone chart generator
│
├── visualizations/          # Generated PNG charts
│
├── tests/
│   └── test_recommendation.py   # 17 automated tests
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 10. Installation

```bash
# 1. Clone / copy the project, then move into it
cd Ladies-Dress-Recommendation-System

# 2. Create a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

## 11. Execution

**One command runs the whole project** — the Flask backend also serves the
frontend directly, so there's a single server and a single URL:

```bash
cd backend
python app.py
```

Then open **http://127.0.0.1:5000/** in a browser. That's it — no separate
step needed to open `index.html`, and no CORS setup required, since the
page and the API are served from the same origin.

> Technical note: `frontend/script.js` calls the API using the relative
> path `/api/...`, which resolves correctly regardless of host/port because
> the frontend is served by the same Flask app. If you ever split the
> frontend onto a separate static server, either keep the backend at
> `127.0.0.1:5000` and set an absolute `API_BASE` in `script.js`, or rely on
> the CORS headers already enabled in `app.py`.

**Optional — Regenerate EDA charts:**

```bash
cd notebooks
python generate_eda_charts.py
```

## 12. Sample Input / Output

**Sample request** (`POST /api/recommend`):

```json
{
  "category": "Kurti",
  "color": "Black",
  "occasion": "Casual",
  "size": "M",
  "max_price": 2000,
  "top_k": 5
}
```

**Sample response (abridged):**

```json
{
  "message": "",
  "relaxed": false,
  "results": [
    {
      "Product_ID": "P0404",
      "Product_Name": "Rangrez Red Crepe Straight Cut",
      "Category": "Kurti",
      "Occasion": "Casual",
      "Price": 1000.0,
      "Rating": 4.2,
      "Similarity_Score": 43.6,
      "Match_Explanation": "Recommended because it matches your selected category and occasion."
    }
  ]
}
```

Changing `category` to `"Saree"` and `occasion` to `"Wedding"` returns a
completely different set of products — this is demonstrated in the
notebook and in the automated tests.

## 13. Testing

### 13.1 Manual Test Cases

| # | Scenario | Expected Result |
|---|----------|------------------|
| 1 | Kurti, Black, Casual, ≤ ₹2,000, Top 5 | Relevant kurtis/similar items ranked by similarity |
| 2 | Saree, Wedding, ≤ ₹5,000, Top 5 | Relevant sarees for weddings |
| 3 | Dress, Red, Party, ≤ ₹3,000, Top 5 | Relevant party dresses |
| 4 | Change preferences substantially | Result set changes accordingly |
| 5 | Extremely low budget | Clear "no dresses matched your budget" message |
| 6 | Size with no stock | Clear "no products available in this size" message |
| 7 | Several preferences left as "Any" | Recommendations are still generated |

### 13.2 Automated Tests

Run:

```bash
python -m pytest tests/test_recommendation.py -v
# or
python tests/test_recommendation.py
```

17 tests cover: dataset loading, missing-value/duplicate/invalid-value
cleaning, budget filtering, size filtering, top-K behaviour, empty-result
messaging, changing preferences changing results, and invalid-input
handling. All 17 tests pass in this repository as delivered.

## 14. System Evaluation

Because this is a recommendation system (not a classifier), it is
evaluated using recommendation-appropriate characteristics rather than
accuracy/precision/recall:

- **Top-K Relevance** — verified manually and via automated tests that
  returned products actually share the requested attributes.
- **Coverage** — every product in the cleaned dataset is reachable by some
  combination of preferences (nothing is hardcoded out).
- **Diversity** — Top-K results are drawn from distinct products; no
  duplicate entries.
- **Response Time** — recommendations are computed in milliseconds for a
  ~400-row dataset.
- **Similarity Score** — reported per product as a transparency measure,
  not as a probability or accuracy figure.

No fabricated accuracy/precision/recall/F1 figures are reported, since no
supervised ground-truth labels exist for this task.

## 15. Limitations

- Recommendations are based purely on structured product attributes, not
  images or free-text descriptions.
- The system does not learn from individual purchase or browsing history.
- The dataset is synthetic; it does not reflect real customer behavior or
  real market inventory.
- Content-based filtering can under-expose genuinely novel styles the user
  has never selected before (the "filter bubble" limitation).
- Preferences are not persisted across sessions — there is no user-account
  system.

## 16. Future Scope

- User accounts with saved preference history.
- Collaborative filtering or a hybrid recommender (content + collaborative).
- Purchase-history-based personalization.
- Image-based recommendation using computer vision.
- Real-time inventory and pricing integration with a live e-commerce API.
- Like/dislike feedback loop to refine recommendations over time.

## 17. Deployment

- **Frontend** could be hosted on GitHub Pages or any static host.
- **Backend** (Flask) requires a Python-capable host (e.g. Render, Railway,
  PythonAnywhere) — GitHub Pages **cannot** execute the Flask backend.
- **Deployed:** the Streamlit version (`streamlit_app.py`) is live on Streamlit
  Community Cloud at **[YOUR-STREAMLIT-LINK]**. The Flask version can still be run
  locally via the Installation/Execution steps above. Free-tier Streamlit apps
  sleep after a period of inactivity, so the first visit may take a moment to wake.

## 18. Viva Preparation

**1. What is this project?**
A web application that recommends ladies' dresses to a user based on
their stated preferences, using a content-based Machine Learning
recommendation technique.

**2. Why did you choose this project?**
It combines practical ML (feature engineering, similarity-based
recommendation) with a full-stack web application, and models a real
e-commerce problem in an explainable way.

**3. What is a recommendation system?**
A system that suggests items to a user that are likely to be relevant to
them, based on some notion of similarity or past behavior.

**4. What type of recommendation system is used here?**
A **content-based** recommendation system — it compares product attributes
to user-stated preferences, not to other users' behavior.

**5. What is content-based recommendation?**
Recommending items whose *own attributes* are similar to what the user
has said they want, as opposed to collaborative filtering, which uses
other users' behavior.

**6. What is cosine similarity?**
A measure of how similar two vectors are, based on the cosine of the angle
between them. For the non-negative one-hot vectors used here, it ranges
from 0 (no shared attributes) to 1 (identical attributes).

**7. Why is cosine similarity used?**
It works well for sparse, high-dimensional one-hot encoded vectors and is
simple to explain and implement.

**8. What is preprocessing?**
Cleaning the raw dataset: handling missing values, removing duplicates,
fixing invalid values, and ensuring correct data types before it is used
by the model.

**9. Why is encoding required?**
Machine learning similarity calculations work on numbers, not text, so
categorical attributes like "Color" must be converted into a numeric
(one-hot) representation.

**10. What is feature selection?**
Choosing which columns actually describe product similarity (e.g.
Category, Color, Fabric) and excluding columns that don't (e.g.
Product_ID).

**11. What dataset is used?**
A synthetic dataset of ~420 dress products, generated programmatically for
this project, with realistic attribute variation.

**12. What are the important features?**
Category, Dress_Type, Color, Fabric, Occasion, Season, Style.

**13. How does the system generate recommendations?**
It encodes both products and the user's preferences into the same
one-hot feature space, computes cosine similarity between them, applies
hard filters (budget, size), and returns the highest-similarity products.

**14. How is the user's preference converted into a vector?**
The same fitted `OneHotEncoder` used on the product dataset is applied to
a single-row DataFrame built from the user's selections, so the vector is
guaranteed to be in the same feature space as the products.

**15. What happens when there are no matching products?**
The system shows a clear, specific message (e.g. about budget or size)
instead of silently returning irrelevant products.

**16. Why is budget treated as a filter, not a similarity feature?**
Because a product 10% over budget isn't "90% acceptable" — budget is a
hard constraint the user actually needs respected, not a preference to be
softly weighed.

**17. Why is size treated mainly as an availability filter?**
A product not available in the user's size is not useful regardless of
how well it otherwise matches, so it's filtered out rather than merely
down-ranked.

**18. Why is rating not the main similarity feature?**
Rating reflects general product quality, not whether it matches a user's
specific stated *preferences* — using it as the primary factor would
recommend generically "popular" items instead of relevant ones.

**19. What is the difference between similarity score and accuracy?**
Similarity score measures how closely a product's attributes match the
user's preferences. Accuracy is a supervised-learning metric comparing
predictions to ground-truth labels — this project has no such labels, so
no accuracy is reported.

**20. Why did you not use deep learning?**
The dataset and task (structured attribute similarity) don't require it;
a simpler, explainable model is more appropriate and easier to justify
for a college project.

**21. What are the limitations?**
See Section 15 above (no images/history, synthetic data, filter-bubble
effect, no persisted user accounts).

**22. What is the future scope?**
See Section 16 above (collaborative filtering, user accounts, computer
vision, live inventory).

**23. How is this different from a normal search/filter system?**
A plain filter system returns only exact matches and can return zero
results easily. This system ranks products by *degree* of similarity, so
it can still surface the closest available options.

**24. Why is this called a content-based recommendation system?**
Because recommendations are derived from the *content* (attributes) of the
products themselves, matched against the user's stated preferences.

**25. What technologies are used?**
Python, Flask, pandas, NumPy, scikit-learn (OneHotEncoder, cosine
similarity), Matplotlib/Seaborn for EDA, and HTML/CSS/JavaScript for the
frontend.

## 19. Conclusion

This project demonstrates a complete, working content-based recommendation
pipeline — from raw synthetic data through cleaning, feature engineering,
cosine-similarity ranking, a Flask API, and a responsive web frontend —
while remaining simple and explainable enough for a college-level ML
micro-project and viva.
# Ladies' Dress Recommendation System using Machine Learning

A content-based recommendation system that suggests ladies' dresses/products
based on user-selected preferences (category, color, fabric, occasion,
season, style, budget, size), built with Python, Flask, scikit-learn, and a
plain HTML/CSS/JavaScript frontend.

> **Status:** Fully functional, tested, and **deployed** on Streamlit Community Cloud.
> **Live app:** [YOUR-STREAMLIT-LINK]

---

## Quick Start (no installation)

**Just double-click `index.html`** in the project root. It opens in your browser and works
immediately — no Python, no server, no internet needed (apart from optional web fonts).

This standalone version (`standalone/` folder) embeds the cleaned dataset (`data.js`) and runs
the same content-based algorithm — one-hot encoding + cosine similarity, hard filters for size and
budget, rating as tie-breaker — in JavaScript (`engine.js`, a direct port of `backend/recommender.py`).
It was checked to give identical results to the Python backend on 300 random preference combinations.

The full Flask version (Python backend + API, as described below) is still included and is the
reference implementation for the ML methodology.

---

## Streamlit Version (for Streamlit Community Cloud)

`streamlit_app.py` is a Streamlit interface over the same Python recommender in `backend/`.

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

This version is **deployed on Streamlit Community Cloud**: **[YOUR-STREAMLIT-LINK]**

To deploy your own copy: push the project to a GitHub repo, then at
https://share.streamlit.io choose **Create app**, select the repo and branch, and set the main
file path to `streamlit_app.py`.

---

## 1. Introduction

Online shoppers browsing large dress catalogs often struggle to find items
that match several preferences at once (e.g. a black cotton kurti for a
casual outing, under a fixed budget, in a specific size). This project
builds a small, explainable Machine Learning system that recommends the
most relevant products from a catalog by comparing a user's stated
preferences against each product's attributes.

## 2. Problem Statement

Given a catalog of hundreds of dress products with multiple attributes
(category, type, color, fabric, size, occasion, season, style, price,
rating), and a user who specifies some or all of these preferences, return
the Top-K most relevant products — dynamically, without hardcoded rules.

## 3. Objectives

- Build a genuine **content-based recommendation system** (not a static
  filter page).
- Use real feature engineering, encoding, and **cosine similarity**.
- Treat budget and size as **hard filters**, and category/color/fabric/
  occasion/season/style as **soft preferences** that shape ranking.
- Provide a clean Flask API and a responsive web frontend.
- Keep the system simple, explainable, and beginner-friendly for a college
  viva.

## 4. Features Implemented

- Synthetic, diverse dataset of 420+ dress products (see Dataset section).
- Full preprocessing pipeline: missing-value handling, duplicate removal,
  invalid-value correction, type enforcement.
- Content-based recommender using **OneHotEncoding + Cosine Similarity**.
- Hard filters: **maximum budget** and **size availability**.
- Soft preferences: category, dress type, color, fabric, occasion, season,
  style — all optional ("Any").
- Secondary ranking by **rating** when similarity scores tie.
- Per-product **match explanation** generated from actually-matching
  attributes (never hardcoded).
- Flask REST API (`/api/health`, `/api/options`, `/api/recommend`).
- Responsive HTML/CSS/JS frontend with product cards.
- Graceful handling of "no results" cases (bad budget, unavailable size,
  no matching preferences).
- EDA notebook + standalone chart-generation script.
- 17 automated unit tests covering the real recommendation logic.

## 5. Technologies Used

| Layer            | Technology                              |
|-------------------|------------------------------------------|
| Backend            | Python, Flask                            |
| ML / Data          | pandas, NumPy, scikit-learn              |
| Similarity         | Cosine Similarity (scikit-learn)         |
| Encoding           | OneHotEncoder (scikit-learn)             |
| Visualization      | Matplotlib, Seaborn                      |
| Frontend           | HTML, CSS, JavaScript (vanilla, no framework) |
| Testing            | Python `unittest`                        |

No deep learning, neural networks, or LLMs are used — this is a classical,
explainable content-based recommender, appropriate for a college ML
micro-project.

## 6. Dataset

- **File:** `dataset/ladies_dresses.csv`
- **Size:** ~420 product records (plus a few intentionally duplicated/
  invalid rows to demonstrate cleaning).
- **Source:** **Synthetic demonstration dataset**, generated
  programmatically by `dataset/generate_dataset.py`. It does **not**
  represent real customer or sales data, and is intended purely for
  educational demonstration of the recommendation pipeline.
- **Columns:**

  | Column        | Type        | Description                                  |
  |---------------|-------------|-----------------------------------------------|
  | Product_ID    | string      | Unique product identifier                     |
  | Product_Name  | string      | Generated display name                        |
  | Category      | categorical | e.g. Kurti, Saree, Dress, Gown...             |
  | Dress_Type    | categorical | e.g. Anarkali, Bodycon, A-Line...             |
  | Color         | categorical | e.g. Black, Red, Navy...                      |
  | Fabric        | categorical | e.g. Cotton, Silk, Georgette...               |
  | Size          | list        | Available sizes, e.g. S, M, L                 |
  | Occasion      | categorical | e.g. Casual, Party, Wedding...                |
  | Season        | categorical | e.g. Summer, Winter, All Season               |
  | Style         | categorical | e.g. Traditional, Western, Bohemian...        |
  | Price         | numeric     | Price in INR                                  |
  | Rating        | numeric     | Rating out of 5                               |
  | Brand         | string      | Generated brand name                          |

  The dataset intentionally contains a few missing values, duplicate rows,
  and invalid values (negative price, out-of-range rating, empty category)
  to demonstrate that `preprocessing.py` handles them correctly.

To regenerate the dataset:

```bash
cd dataset
python generate_dataset.py
```

## 7. Machine Learning Methodology

**This is a Content-Based Recommendation System — not a classification or
regression model.** There is no train/test split and no predicted label;
instead, products are ranked by similarity to a user-defined preference
vector.

### 7.1 Feature Selection

Only attributes that meaningfully describe product *character* are used as
similarity features:

```
Category, Dress_Type, Color, Fabric, Occasion, Season, Style
```

- `Size` → treated as a **hard availability filter**, not a similarity
  feature.
- `Price` → treated as a **hard budget filter**.
- `Rating` → treated as a **secondary ranking factor** (tie-breaker), not
  a similarity feature.
- `Product_ID`, `Product_Name` → excluded entirely from recommendation
  logic.

### 7.2 Encoding

The seven categorical similarity features are transformed using
scikit-learn's `OneHotEncoder`, **fit once on the full product dataset**.
The exact same fitted encoder is then used to transform the user's
preference selections, guaranteeing the user vector lives in the same
feature space as every product vector.

Unspecified ("Any") preferences are encoded as an unknown token, which
`OneHotEncoder(handle_unknown="ignore")` maps to an all-zero slice —
so leaving a preference blank does not bias the similarity calculation
toward any particular value.

### 7.3 Similarity Calculation

```
Similarity(user, product) = CosineSimilarity(user_vector, product_vector)
```

Cosine similarity measures the angle between two vectors: with the
non-negative one-hot vectors used here, it ranges from 0 (no shared
attributes) to 1 (identical selected attributes). It is displayed to the
user as a **Similarity Score / Match Score percentage** — this is **not**
model accuracy or purchase probability.

### 7.4 Ranking Logic

1. Apply **hard filters** first: size availability, then maximum budget.
2. Build the user preference vector from the soft preferences supplied.
3. Compute cosine similarity against every remaining product.
4. Sort by similarity (descending); use **Rating** as a secondary
   tie-breaker.
5. If literally no soft preferences were given, rank by Rating alone.
6. If soft preferences share zero overlap with every remaining product,
   fall back to Rating-based ranking rather than returning nothing
   (hard filters are still respected) — the response tells the user this
   happened.
7. Return the Top-K products with a per-product similarity score and a
   generated match explanation.

### 7.5 Hard Filters vs. Soft Preferences

| Type          | Fields                                                   | Behaviour                          |
|---------------|-----------------------------------------------------------|-------------------------------------|
| Hard filter   | Size, Maximum Budget                                       | Products violating these are excluded entirely |
| Soft preference | Category, Dress Type, Color, Fabric, Occasion, Season, Style | Influence ranking via similarity, don't strictly eliminate |

## 8. System Architecture

```
Frontend (HTML/CSS/JS)
        |
        v
Flask REST API  (/api/health, /api/options, /api/recommend)
        |
        v
Recommendation Engine (recommender.py) -- OneHotEncoding + Cosine Similarity
        |
        v
Preprocessing (preprocessing.py) -- cleaning, validation
        |
        v
Dataset (dataset/ladies_dresses.csv)
```

## 9. Project Structure

```
Ladies-Dress-Recommendation-System/
├── index.html              # Standalone version: double-click to open
├── standalone/             # data.js, engine.js (JS port of recommender), app.js, style.css
├── backend/
│   ├── app.py              # Flask app & API endpoints
│   ├── preprocessing.py    # Data loading & cleaning
│   ├── recommender.py      # Content-based recommendation engine
│   └── config.py           # Paths & simple config
│
├── dataset/
│   ├── ladies_dresses.csv        # Generated dataset (420+ records)
│   └── generate_dataset.py       # Synthetic dataset generator
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── notebooks/
│   ├── dress_recommendation.ipynb   # EDA + methodology walkthrough
│   └── generate_eda_charts.py       # Standalone chart generator
│
├── visualizations/          # Generated PNG charts
│
├── tests/
│   └── test_recommendation.py   # 17 automated tests
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 10. Installation

```bash
# 1. Clone / copy the project, then move into it
cd Ladies-Dress-Recommendation-System

# 2. Create a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

## 11. Execution

**One command runs the whole project** — the Flask backend also serves the
frontend directly, so there's a single server and a single URL:

```bash
cd backend
python app.py
```

Then open **http://127.0.0.1:5000/** in a browser. That's it — no separate
step needed to open `index.html`, and no CORS setup required, since the
page and the API are served from the same origin.

> Technical note: `frontend/script.js` calls the API using the relative
> path `/api/...`, which resolves correctly regardless of host/port because
> the frontend is served by the same Flask app. If you ever split the
> frontend onto a separate static server, either keep the backend at
> `127.0.0.1:5000` and set an absolute `API_BASE` in `script.js`, or rely on
> the CORS headers already enabled in `app.py`.

**Optional — Regenerate EDA charts:**

```bash
cd notebooks
python generate_eda_charts.py
```

## 12. Sample Input / Output

**Sample request** (`POST /api/recommend`):

```json
{
  "category": "Kurti",
  "color": "Black",
  "occasion": "Casual",
  "size": "M",
  "max_price": 2000,
  "top_k": 5
}
```

**Sample response (abridged):**

```json
{
  "message": "",
  "relaxed": false,
  "results": [
    {
      "Product_ID": "P0404",
      "Product_Name": "Rangrez Red Crepe Straight Cut",
      "Category": "Kurti",
      "Occasion": "Casual",
      "Price": 1000.0,
      "Rating": 4.2,
      "Similarity_Score": 43.6,
      "Match_Explanation": "Recommended because it matches your selected category and occasion."
    }
  ]
}
```

Changing `category` to `"Saree"` and `occasion` to `"Wedding"` returns a
completely different set of products — this is demonstrated in the
notebook and in the automated tests.

## 13. Testing

### 13.1 Manual Test Cases

| # | Scenario | Expected Result |
|---|----------|------------------|
| 1 | Kurti, Black, Casual, ≤ ₹2,000, Top 5 | Relevant kurtis/similar items ranked by similarity |
| 2 | Saree, Wedding, ≤ ₹5,000, Top 5 | Relevant sarees for weddings |
| 3 | Dress, Red, Party, ≤ ₹3,000, Top 5 | Relevant party dresses |
| 4 | Change preferences substantially | Result set changes accordingly |
| 5 | Extremely low budget | Clear "no dresses matched your budget" message |
| 6 | Size with no stock | Clear "no products available in this size" message |
| 7 | Several preferences left as "Any" | Recommendations are still generated |

### 13.2 Automated Tests

Run:

```bash
python -m pytest tests/test_recommendation.py -v
# or
python tests/test_recommendation.py
```

17 tests cover: dataset loading, missing-value/duplicate/invalid-value
cleaning, budget filtering, size filtering, top-K behaviour, empty-result
messaging, changing preferences changing results, and invalid-input
handling. All 17 tests pass in this repository as delivered.

## 14. System Evaluation

Because this is a recommendation system (not a classifier), it is
evaluated using recommendation-appropriate characteristics rather than
accuracy/precision/recall:

- **Top-K Relevance** — verified manually and via automated tests that
  returned products actually share the requested attributes.
- **Coverage** — every product in the cleaned dataset is reachable by some
  combination of preferences (nothing is hardcoded out).
- **Diversity** — Top-K results are drawn from distinct products; no
  duplicate entries.
- **Response Time** — recommendations are computed in milliseconds for a
  ~400-row dataset.
- **Similarity Score** — reported per product as a transparency measure,
  not as a probability or accuracy figure.

No fabricated accuracy/precision/recall/F1 figures are reported, since no
supervised ground-truth labels exist for this task.

## 15. Limitations

- Recommendations are based purely on structured product attributes, not
  images or free-text descriptions.
- The system does not learn from individual purchase or browsing history.
- The dataset is synthetic; it does not reflect real customer behavior or
  real market inventory.
- Content-based filtering can under-expose genuinely novel styles the user
  has never selected before (the "filter bubble" limitation).
- Preferences are not persisted across sessions — there is no user-account
  system.

## 16. Future Scope

- User accounts with saved preference history.
- Collaborative filtering or a hybrid recommender (content + collaborative).
- Purchase-history-based personalization.
- Image-based recommendation using computer vision.
- Real-time inventory and pricing integration with a live e-commerce API.
- Like/dislike feedback loop to refine recommendations over time.

## 17. Deployment

- **Frontend** could be hosted on GitHub Pages or any static host.
- **Backend** (Flask) requires a Python-capable host (e.g. Render, Railway,
  PythonAnywhere) — GitHub Pages **cannot** execute the Flask backend.
- **Deployed:** the Streamlit version (`streamlit_app.py`) is live on Streamlit
  Community Cloud at **[YOUR-STREAMLIT-LINK]**. The Flask version can still be run
  locally via the Installation/Execution steps above. Free-tier Streamlit apps
  sleep after a period of inactivity, so the first visit may take a moment to wake.

## 18. Viva Preparation

**1. What is this project?**
A web application that recommends ladies' dresses to a user based on
their stated preferences, using a content-based Machine Learning
recommendation technique.

**2. Why did you choose this project?**
It combines practical ML (feature engineering, similarity-based
recommendation) with a full-stack web application, and models a real
e-commerce problem in an explainable way.

**3. What is a recommendation system?**
A system that suggests items to a user that are likely to be relevant to
them, based on some notion of similarity or past behavior.

**4. What type of recommendation system is used here?**
A **content-based** recommendation system — it compares product attributes
to user-stated preferences, not to other users' behavior.

**5. What is content-based recommendation?**
Recommending items whose *own attributes* are similar to what the user
has said they want, as opposed to collaborative filtering, which uses
other users' behavior.

**6. What is cosine similarity?**
A measure of how similar two vectors are, based on the cosine of the angle
between them. For the non-negative one-hot vectors used here, it ranges
from 0 (no shared attributes) to 1 (identical attributes).

**7. Why is cosine similarity used?**
It works well for sparse, high-dimensional one-hot encoded vectors and is
simple to explain and implement.

**8. What is preprocessing?**
Cleaning the raw dataset: handling missing values, removing duplicates,
fixing invalid values, and ensuring correct data types before it is used
by the model.

**9. Why is encoding required?**
Machine learning similarity calculations work on numbers, not text, so
categorical attributes like "Color" must be converted into a numeric
(one-hot) representation.

**10. What is feature selection?**
Choosing which columns actually describe product similarity (e.g.
Category, Color, Fabric) and excluding columns that don't (e.g.
Product_ID).

**11. What dataset is used?**
A synthetic dataset of ~420 dress products, generated programmatically for
this project, with realistic attribute variation.

**12. What are the important features?**
Category, Dress_Type, Color, Fabric, Occasion, Season, Style.

**13. How does the system generate recommendations?**
It encodes both products and the user's preferences into the same
one-hot feature space, computes cosine similarity between them, applies
hard filters (budget, size), and returns the highest-similarity products.

**14. How is the user's preference converted into a vector?**
The same fitted `OneHotEncoder` used on the product dataset is applied to
a single-row DataFrame built from the user's selections, so the vector is
guaranteed to be in the same feature space as the products.

**15. What happens when there are no matching products?**
The system shows a clear, specific message (e.g. about budget or size)
instead of silently returning irrelevant products.

**16. Why is budget treated as a filter, not a similarity feature?**
Because a product 10% over budget isn't "90% acceptable" — budget is a
hard constraint the user actually needs respected, not a preference to be
softly weighed.

**17. Why is size treated mainly as an availability filter?**
A product not available in the user's size is not useful regardless of
how well it otherwise matches, so it's filtered out rather than merely
down-ranked.

**18. Why is rating not the main similarity feature?**
Rating reflects general product quality, not whether it matches a user's
specific stated *preferences* — using it as the primary factor would
recommend generically "popular" items instead of relevant ones.

**19. What is the difference between similarity score and accuracy?**
Similarity score measures how closely a product's attributes match the
user's preferences. Accuracy is a supervised-learning metric comparing
predictions to ground-truth labels — this project has no such labels, so
no accuracy is reported.

**20. Why did you not use deep learning?**
The dataset and task (structured attribute similarity) don't require it;
a simpler, explainable model is more appropriate and easier to justify
for a college project.

**21. What are the limitations?**
See Section 15 above (no images/history, synthetic data, filter-bubble
effect, no persisted user accounts).

**22. What is the future scope?**
See Section 16 above (collaborative filtering, user accounts, computer
vision, live inventory).

**23. How is this different from a normal search/filter system?**
A plain filter system returns only exact matches and can return zero
results easily. This system ranks products by *degree* of similarity, so
it can still surface the closest available options.

**24. Why is this called a content-based recommendation system?**
Because recommendations are derived from the *content* (attributes) of the
products themselves, matched against the user's stated preferences.

**25. What technologies are used?**
Python, Flask, pandas, NumPy, scikit-learn (OneHotEncoder, cosine
similarity), Matplotlib/Seaborn for EDA, and HTML/CSS/JavaScript for the
frontend.

## 19. Conclusion

This project demonstrates a complete, working content-based recommendation
pipeline — from raw synthetic data through cleaning, feature engineering,
cosine-similarity ranking, a Flask API, and a responsive web frontend —
while remaining simple and explainable enough for a college-level ML
micro-project and viva.
