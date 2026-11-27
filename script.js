/*
 * script.js
 * Handles: fetching filter options from the backend, submitting user
 * preferences to /api/recommend, and rendering the results as cards.
 *
 * IMPORTANT: This file contains NO recommendation logic itself.
 * All ML logic (encoding, similarity, ranking) happens in the Flask backend.
 */

// Relative path: works automatically whether the app is opened at
// 127.0.0.1:5000, localhost:5000, or any other host/port, since the
// frontend is now served BY the same Flask server as the API.
const API_BASE = "/api";

const els = {
  form: document.getElementById("pref-form"),
  category: document.getElementById("category"),
  dressType: document.getElementById("dress_type"),
  color: document.getElementById("color"),
  fabric: document.getElementById("fabric"),
  size: document.getElementById("size"),
  occasion: document.getElementById("occasion"),
  season: document.getElementById("season"),
  style: document.getElementById("style"),
  maxPrice: document.getElementById("max_price"),
  customPrice: document.getElementById("custom_price"),
  topK: document.getElementById("top_k"),
  recommendBtn: document.getElementById("recommend-btn"),
  resetBtn: document.getElementById("reset-btn"),
  statusBanner: document.getElementById("backend-status"),
  resultsSection: document.getElementById("results-section"),
  resultsGrid: document.getElementById("results-grid"),
  resultsCount: document.getElementById("results-count"),
  resultsMessage: document.getElementById("results-message"),
  loading: document.getElementById("loading"),
  errorState: document.getElementById("error-state"),
  errorText: document.getElementById("error-text"),
};

function showStatus(message) {
  els.statusBanner.textContent = message;
  els.statusBanner.hidden = false;
}

function hideStatus() {
  els.statusBanner.hidden = true;
}

function populateSelect(selectEl, values) {
  values.forEach((v) => {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = v;
    selectEl.appendChild(opt);
  });
}

async function loadOptions() {
  try {
    const res = await fetch(`${API_BASE}/options`);
    if (!res.ok) throw new Error("Backend returned an error while loading filters.");
    const data = await res.json();

    populateSelect(els.category, data.categories || []);
    populateSelect(els.dressType, data.dress_types || []);
    populateSelect(els.color, data.colors || []);
    populateSelect(els.fabric, data.fabrics || []);
    populateSelect(els.size, data.sizes || []);
    populateSelect(els.occasion, data.occasions || []);
    populateSelect(els.season, data.seasons || []);
    populateSelect(els.style, data.styles || []);
    hideStatus();
  } catch (err) {
    showStatus(
      "Could not load filter options from the backend. Make sure the Flask server " +
      "is running (python app.py inside the backend folder), then reload this page."
    );
  }
}

els.maxPrice.addEventListener("change", () => {
  els.customPrice.hidden = els.maxPrice.value !== "custom";
  if (els.maxPrice.value === "custom") els.customPrice.focus();
});

function resolveMaxPrice() {
  if (els.maxPrice.value === "custom") {
    const val = parseFloat(els.customPrice.value);
    return Number.isFinite(val) && val > 0 ? val : null;
  }
  return els.maxPrice.value ? parseFloat(els.maxPrice.value) : null;
}

function buildProductCard(product) {
  const card = document.createElement("article");
  card.className = "product-card";

  const sizeList = Array.isArray(product.Size) ? product.Size.join(", ") : product.Size;

  card.innerHTML = `
    <div class="card-top">
      <h3>${escapeHtml(product.Product_Name)}</h3>
      <span class="similarity-badge">${product.Similarity_Score}% match</span>
    </div>
    <div class="attr-line"><strong>${escapeHtml(product.Category)}</strong> &middot; ${escapeHtml(product.Dress_Type)}</div>
    <div class="attr-line">${escapeHtml(product.Color)} &middot; ${escapeHtml(product.Fabric)} &middot; ${escapeHtml(product.Style)}</div>
    <div class="attr-line">${escapeHtml(product.Occasion)} &middot; ${escapeHtml(product.Season)} &middot; Sizes: ${escapeHtml(sizeList)}</div>
    <div class="price-rating">
      <span class="price">₹${Number(product.Price).toLocaleString("en-IN")}</span>
      <span class="rating">★ ${product.Rating}</span>
    </div>
    <div class="explanation">${escapeHtml(product.Match_Explanation)}</div>
  `;
  return card;
}

function escapeHtml(str) {
  if (str === null || str === undefined) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function setLoading(isLoading) {
  els.loading.hidden = !isLoading;
  els.recommendBtn.disabled = isLoading;
  if (isLoading) {
    els.resultsSection.hidden = true;
    els.errorState.hidden = true;
  }
}

function showError(message) {
  els.errorState.hidden = false;
  els.errorText.textContent = message;
  els.resultsSection.hidden = true;
}

async function handleSubmit(e) {
  e.preventDefault();
  els.errorState.hidden = true;

  const payload = {
    category: els.category.value || null,
    dress_type: els.dressType.value || null,
    color: els.color.value || null,
    fabric: els.fabric.value || null,
    size: els.size.value || null,
    occasion: els.occasion.value || null,
    season: els.season.value || null,
    style: els.style.value || null,
    max_price: resolveMaxPrice(),
    top_k: parseInt(els.topK.value, 10),
  };

  setLoading(true);

  try {
    const res = await fetch(`${API_BASE}/recommend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.error || "The backend returned an unexpected error.");
    }

    renderResults(data);
  } catch (err) {
    showError(
      err.message.includes("fetch")
        ? "Could not reach the backend. Make sure the Flask server is running."
        : err.message
    );
  } finally {
    setLoading(false);
  }
}

function renderResults(data) {
  els.resultsGrid.innerHTML = "";
  const results = data.results || [];

  els.resultsSection.hidden = false;
  els.resultsCount.textContent = results.length
    ? `${results.length} result${results.length !== 1 ? "s" : ""}`
    : "";

  if (data.message) {
    els.resultsMessage.hidden = false;
    els.resultsMessage.textContent = data.message;
  } else {
    els.resultsMessage.hidden = true;
  }

  if (!results.length) {
    return;
  }

  results.forEach((product) => {
    els.resultsGrid.appendChild(buildProductCard(product));
  });

  els.resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

els.resetBtn.addEventListener("click", () => {
  els.form.reset();
  els.customPrice.hidden = true;
  els.resultsSection.hidden = true;
  els.errorState.hidden = true;
});

els.form.addEventListener("submit", handleSubmit);

// Kick things off
loadOptions();
