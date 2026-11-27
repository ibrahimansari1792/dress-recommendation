/*
 * engine.js
 * Browser version of backend/recommender.py (same logic, same results).
 *
 * Content-based recommendation:
 *   1. One-hot encode the 7 categorical similarity features of every product.
 *   2. Build the user preference vector in the SAME feature space.
 *   3. Cosine similarity(user vector, product vector).
 *   4. Hard filters first (size, budget); then rank by similarity, rating as tie-breaker.
 *
 * Similarity Score is NOT accuracy or purchase probability.
 */

const FEATURES = [
  ["Category", "category"], ["Dress_Type", "dress_type"], ["Color", "color"],
  ["Fabric", "fabric"], ["Occasion", "occasion"], ["Season", "season"], ["Style", "style"],
];

// ---- Build vocabulary (the "fitted encoder") from the dataset ----
const VOCAB = {};            // column -> sorted list of unique values
const DIM_INDEX = {};        // "Column=Value" -> position in the one-hot vector
let VECTOR_LENGTH = 0;
FEATURES.forEach(([col]) => {
  VOCAB[col] = [...new Set(PRODUCTS.map((p) => p[col]))].sort();
  VOCAB[col].forEach((val) => { DIM_INDEX[col + "=" + val] = VECTOR_LENGTH++; });
});

function encodeProduct(p) {
  const v = new Array(VECTOR_LENGTH).fill(0);
  FEATURES.forEach(([col]) => { v[DIM_INDEX[col + "=" + p[col]]] = 1; });
  return v;
}

const PRODUCT_VECTORS = PRODUCTS.map(encodeProduct);

function encodeUser(activePrefs) {
  // Unspecified preferences contribute zeros (same as handle_unknown="ignore").
  const v = new Array(VECTOR_LENGTH).fill(0);
  Object.entries(activePrefs).forEach(([col, val]) => {
    const idx = DIM_INDEX[col + "=" + val];
    if (idx !== undefined) v[idx] = 1;
  });
  return v;
}

function cosineSimilarity(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  // Rounded to 6 decimals (same as the Python backend) so equal scores tie cleanly.
  return na === 0 || nb === 0 ? 0 : Math.round((dot / (Math.sqrt(na) * Math.sqrt(nb))) * 1e6) / 1e6;
}

function getOptions() {
  const sizes = [...new Set(PRODUCTS.flatMap((p) => p.Size))];
  const order = ["XS", "S", "M", "L", "XL", "XXL"];
  sizes.sort((a, b) => (order.indexOf(a) - order.indexOf(b)));
  return {
    categories: VOCAB.Category, dress_types: VOCAB.Dress_Type, colors: VOCAB.Color,
    fabrics: VOCAB.Fabric, sizes: sizes, occasions: VOCAB.Occasion,
    seasons: VOCAB.Season, styles: VOCAB.Style,
  };
}

function sanitizeTopK(topK) {
  let k = parseInt(topK, 10);
  if (!Number.isFinite(k)) k = 5;
  if (![3, 5, 10].includes(k)) k = Math.max(1, Math.min(k, 20));
  return k;
}

function buildExplanation(product, activePrefs, sim) {
  const matched = Object.entries(activePrefs)
    .filter(([col, val]) => String(product[col]).toLowerCase() === String(val).toLowerCase())
    .map(([col]) => col.replace("_", " ").toLowerCase());
  if (matched.length) {
    const joined = matched.length === 1 ? matched[0]
      : matched.slice(0, -1).join(", ") + " and " + matched[matched.length - 1];
    return "Recommended because it matches your selected " + joined + ".";
  }
  if (Object.keys(activePrefs).length && sim === 0) {
    return "Shown as a close alternative since no products matched every selected preference.";
  }
  return "Recommended based on its high customer rating (" + product.Rating + "/5).";
}

function recommend(input) {
  const topK = sanitizeTopK(input.top_k);
  let idxs = PRODUCTS.map((_, i) => i);

  // ---- HARD FILTER 1: size availability ----
  const size = input.size;
  if (size && size.toLowerCase() !== "any") {
    idxs = idxs.filter((i) => PRODUCTS[i].Size.includes(size));
  }
  if (!idxs.length) {
    return { results: [], relaxed: false,
      message: "No products are currently available in the selected size. Try another size or remove the size filter." };
  }

  // ---- HARD FILTER 2: maximum budget ----
  let maxPrice = input.max_price;
  maxPrice = (maxPrice === null || maxPrice === undefined || maxPrice === "") ? null : Number(maxPrice);
  if (maxPrice !== null && Number.isFinite(maxPrice) && maxPrice > 0) {
    idxs = idxs.filter((i) => PRODUCTS[i].Price <= maxPrice);
    if (!idxs.length) {
      return { results: [], relaxed: false,
        message: "No dresses matched your selected budget. Try increasing your maximum budget or changing another preference." };
    }
  }

  // ---- SOFT PREFERENCES -> user vector ----
  const activePrefs = {};
  FEATURES.forEach(([col, key]) => {
    const v = input[key];
    if (v && String(v).trim() !== "" && String(v).trim().toLowerCase() !== "any") activePrefs[col] = v;
  });

  let rows, relaxed = false;
  if (!Object.keys(activePrefs).length) {
    rows = idxs.map((i) => ({ i, sim: 0 }));
    rows.sort((a, b) => PRODUCTS[b.i].Rating - PRODUCTS[a.i].Rating || a.i - b.i);
  } else {
    const userVec = encodeUser(activePrefs);
    rows = idxs.map((i) => ({ i, sim: cosineSimilarity(userVec, PRODUCT_VECTORS[i]) }));
    if (rows.every((r) => r.sim === 0)) {
      relaxed = true;
      rows.sort((a, b) => PRODUCTS[b.i].Rating - PRODUCTS[a.i].Rating || a.i - b.i);
    } else {
      rows.sort((a, b) => b.sim - a.sim || PRODUCTS[b.i].Rating - PRODUCTS[a.i].Rating || a.i - b.i);
    }
  }

  const results = rows.slice(0, topK).map(({ i, sim }) => {
    const p = PRODUCTS[i];
    return {
      Product_ID: p.Product_ID, Product_Name: p.Product_Name, Category: p.Category,
      Dress_Type: p.Dress_Type, Color: p.Color, Fabric: p.Fabric, Size: p.Size,
      Occasion: p.Occasion, Season: p.Season, Style: p.Style,
      Price: p.Price, Rating: p.Rating,
      Similarity_Score: Math.round(sim * 1000) / 10,
      Match_Explanation: buildExplanation(p, activePrefs, sim),
    };
  });

  let message = "";
  if (results.length < topK) {
    message = "Only " + results.length + " matching product(s) were found for your preferences (requested " + topK + ").";
  }
  if (relaxed) {
    message = (message ? message + " " : "") + "Some preferences were relaxed to still show you relevant results.";
  }
  return { results, message, relaxed };
}
