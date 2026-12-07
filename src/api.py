
from flask import Flask, request, jsonify
from pathlib import Path
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "random_forest_model.joblib"

model = joblib.load(MODEL_PATH)

FEATURES = [
    "duration",
    "src_bytes",
    "dst_bytes",
    "packet_count",
    "failed_connections",
    "unique_ports",
    "protocol",
    "connection_rate"
]

PROTOCOLS = {"TCP", "UDP", "ICMP"}


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "online",
        "model": "Random Forest",
        "message": "Intrusion Detection API is running"
    }), 200


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({"error": "A valid JSON object is required"}), 400

    missing = [key for key in FEATURES if key not in data]
    extra = [key for key in data if key not in FEATURES]

    if missing or extra:
        return jsonify({
            "error": "Invalid feature fields",
            "missing": missing,
            "unexpected": extra
        }), 400

    if not isinstance(data["protocol"], str) or data["protocol"] not in PROTOCOLS:
        return jsonify({
            "error": "Protocol must be TCP, UDP or ICMP"
        }), 400

    numeric_features = [
        key for key in FEATURES if key != "protocol"
    ]

    try:
        for key in numeric_features:
            value = data[key]

            if isinstance(value, bool):
                raise ValueError(f"{key} must be numeric")

            value = float(value)

            if not np.isfinite(value) or value < 0:
                raise ValueError(
                    f"{key} must be a finite non-negative number"
                )

            data[key] = value

    except (ValueError, TypeError):
        return jsonify({
            "error": "Numeric features must contain valid "
                     "non-negative numbers"
        }), 400

    # Preserve the feature order expected by the model
    import pandas as pd

    flow = pd.DataFrame(
        [[data[feature] for feature in FEATURES]],
        columns=FEATURES
    )

    prediction = int(model.predict(flow)[0])
    probabilities = model.predict_proba(flow)[0]

    confidence = float(probabilities[prediction])

    result = "Intrusion" if prediction == 1 else "Normal"

    return jsonify({
        "prediction": result,
        "is_intrusion": bool(prediction),
        "confidence": round(confidence, 4),
        "probabilities": {
            "normal": round(float(probabilities[0]), 4),
            "intrusion": round(float(probabilities[1]), 4)
        }
    }), 200


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
