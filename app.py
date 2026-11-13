"""Customer lookup web app.

    python train.py      # once, builds model/segments.json and results/
    python app.py        # http://127.0.0.1:5000
"""
import json
import time
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from sakila_seg.features import (LABELS, MODEL_FEATURES, build_features, connect, customer_info, load_rentals)
from sakila_seg.segments import describe, fmt, load_reference

BASE = Path(__file__).resolve().parent
DB_PATH = BASE / "sqlite-sakila.db"
REF = load_reference(BASE / "model" / "segments.json")
_ev = BASE / "results" / "evidence.json"
EVIDENCE = json.loads(_ev.read_text()) if _ev.exists() else None
MAX_ID = REF["n_customers"]          # ids are 1..599 in Sakila; real validation is the DB lookup below

app = Flask(__name__)


def lookup_customer(customer_id: int) -> dict:
    t0 = time.time()
    conn = connect(DB_PATH)
    try:
        info = customer_info(conn, customer_id)
        if info is None:
            return {"error": f"No customer with ID {customer_id}."}
        feats = build_features(load_rentals(conn, customer_id))
    finally:
        conn.close()
    if feats.empty:
        return {"error": f"Customer {customer_id} has no rentals in the observation window."}
    row = feats.iloc[0]
    d = describe(REF, row)
    return {
        "customer_id": customer_id, "customer_name": info["name"], "email": info["email"],
        "tier": d["tier"], "summary": d["summary"], "traits": d["traits"],
        "metrics": [{"key": f, "label": LABELS[f], "value": fmt(f, float(row[f])),
                     "percentile": d["percentiles"][f]} for f in ["total_spend"] + MODEL_FEATURES],
        "elapsed_seconds": round(time.time() - t0, 3),
    }


@app.route("/")
def index():
    note = None
    if EVIDENCE:
        nt, hold = EVIDENCE["null_test"], EVIDENCE["stability_kmeans"]
        note = {
            "p_value": round(nt["p_value"], 2),
            "best_holdout_ari": round(max(v["holdout_mean_ari"] for v in hold.values()), 2),
            "dispersion": round(EVIDENCE["rental_count_vs_poisson"]["dispersion"], 2),
        }
    return render_template("index.html", n_customers=REF["n_customers"], note=note, tier_rule=REF["tier_rule"])


@app.route("/api/lookup", methods=["POST"])
def lookup():
    data = request.get_json(silent=True) or {}
    raw = str(data.get("customer_id", "")).strip()
    if not raw:
        return jsonify({"error": "Customer ID cannot be blank."}), 400
    if not raw.isdigit() or int(raw) < 1:
        return jsonify({"error": f"Customer ID must be a whole number (1-{MAX_ID})."}), 400
    result = lookup_customer(int(raw))
    return (jsonify(result), 404) if "error" in result else jsonify(result)


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
