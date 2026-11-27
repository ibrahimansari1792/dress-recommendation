"""
app.py

Flask backend for the Ladies' Dress Recommendation System.

This single server serves BOTH the frontend (HTML/CSS/JS) and the JSON API,
so the whole project runs from one command and one URL:

    python app.py
    -> open http://127.0.0.1:5000/  in a browser

Endpoints:
    GET  /               -> the web frontend (frontend/index.html)
    GET  /<file>          -> frontend static files (style.css, script.js)
    GET  /api/health     -> check backend status
    GET  /api/options    -> filter options derived from the actual dataset
    POST /api/recommend  -> returns Top-K content-based recommendations
"""

import os
import traceback
from flask import Flask, jsonify, request, send_from_directory

import config
from preprocessing import load_and_clean
from recommender import DressRecommender

FRONTEND_DIR = os.path.join(config.BASE_DIR, "frontend")

app = Flask(__name__, static_folder=None)

# ----------------------------------------------------------------------
# Simple CORS handling (no external dependency required).
# Kept in place in case the frontend is ever opened from a different
# origin/port than the backend (e.g. a separate static file server).
# ----------------------------------------------------------------------
@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


@app.route("/api/<path:_any>", methods=["OPTIONS"])
def cors_preflight(_any):
    return "", 204


# ----------------------------------------------------------------------
# Frontend routes -- serve the HTML/CSS/JS directly from this server.
# ----------------------------------------------------------------------
@app.route("/", methods=["GET"])
def serve_frontend():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/<path:filename>", methods=["GET"])
def serve_frontend_assets(filename):
    """
    Serves style.css, script.js, etc. Falls through to a proper 404 for
    anything that isn't an API route and isn't a real frontend file,
    instead of a confusing blank page.
    """
    file_path = os.path.join(FRONTEND_DIR, filename)
    if os.path.isfile(file_path):
        return send_from_directory(FRONTEND_DIR, filename)
    return jsonify({"error": f"Not found: /{filename}"}), 404

# ----------------------------------------------------------------------
# Load & clean the dataset once at startup, and build the recommender.
# ----------------------------------------------------------------------
_load_error = None
recommender = None

try:
    _clean_df = load_and_clean(config.DATASET_PATH)
    recommender = DressRecommender(_clean_df)
except Exception as exc:  # noqa: BLE001
    _load_error = str(exc)
    print(f"[STARTUP ERROR] Failed to load dataset/recommender: {_load_error}")


@app.route("/api/health", methods=["GET"])
def health():
    if recommender is None:
        return jsonify({
            "status": "error",
            "message": f"Backend is running but dataset failed to load: {_load_error}"
        }), 500
    return jsonify({
        "status": "ok",
        "message": "Backend is running.",
        "products_loaded": int(len(recommender.df))
    })


@app.route("/api/options", methods=["GET"])
def options():
    if recommender is None:
        return jsonify({"error": f"Dataset not loaded: {_load_error}"}), 500
    return jsonify(recommender.get_options())


@app.route("/api/recommend", methods=["POST"])
def recommend():
    if recommender is None:
        return jsonify({"error": f"Dataset not loaded: {_load_error}"}), 500

    if not request.is_json:
        return jsonify({"error": "Request body must be JSON."}), 400

    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Invalid or malformed JSON."}), 400

    # ---- Basic input validation ----
    top_k = data.get("top_k", 5)
    try:
        top_k = int(top_k)
        if top_k <= 0:
            raise ValueError
    except (TypeError, ValueError):
        return jsonify({"error": "top_k must be a positive integer."}), 400

    max_price = data.get("max_price", None)
    if max_price is not None:
        try:
            max_price = float(max_price)
            if max_price < 0:
                return jsonify({"error": "max_price cannot be negative."}), 400
        except (TypeError, ValueError):
            return jsonify({"error": "max_price must be a number."}), 400

    try:
        result = recommender.recommend(
            category=data.get("category"),
            dress_type=data.get("dress_type"),
            color=data.get("color"),
            fabric=data.get("fabric"),
            size=data.get("size"),
            occasion=data.get("occasion"),
            season=data.get("season"),
            style=data.get("style"),
            max_price=max_price,
            top_k=top_k,
        )
        return jsonify(result)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        return jsonify({"error": f"An internal error occurred while generating recommendations: {exc}"}), 500


if __name__ == "__main__":
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG)
