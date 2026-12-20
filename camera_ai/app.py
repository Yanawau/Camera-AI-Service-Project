from services.rag_service import answer_question, get_rag_info
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)

DATA_PATH = BASE_DIR / "data" / "cameras_clean.csv"
MODEL_PATH = BASE_DIR / "models" / "camera_model.pkl"

df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

FEATURES = list(model.feature_names_in_)
CLASS_NAMES = {
    0: "Дешевая камера",
    1: "Средняя стоимость",
    2: "Дорогая камера"
}

CONFIDENCE_THRESHOLD = 0.55


def camera_to_dict(row):
    result = {}
    for key, value in row.items():
        if pd.isna(value):
            result[key] = None
        elif isinstance(value, np.generic):
            result[key] = value.item()
        else:
            result[key] = value
    return result


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/stats")
def stats():
    prices = df["Price"].dropna()

    return jsonify({
        "total_cameras": int(len(df)),
        "features": len(FEATURES),
        "average_price": round(float(prices.mean()), 2),
        "min_price": float(prices.min()),
        "max_price": float(prices.max()),
        "classes": 3
    })


@app.route("/api/cameras")
def cameras():
    query = request.args.get("q", "").strip().lower()

    result = df.copy()

    if query:
        result = result[
            result["Model"].astype(str).str.lower().str.contains(
                query, regex=False
            )
        ]

    result = result.head(100)

    items = []
    for index, row in result.iterrows():
        items.append({
            "id": int(index),
            "model": str(row["Model"]),
            "price": float(row["Price"]) if pd.notna(row["Price"]) else None
        })

    return jsonify(items)


@app.route("/api/cameras/<int:camera_id>")
def camera_details(camera_id):
    if camera_id not in df.index:
        return jsonify({"error": "Камера не найдена"}), 404

    return jsonify(camera_to_dict(df.loc[camera_id]))


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}

    try:
        record = {}

        for feature in FEATURES:
            value = data.get(feature)

            if value is None or str(value).strip() == "":
                return jsonify({
                    "error": f"Заполните поле: {feature}"
                }), 400

            number = float(value)

            if not np.isfinite(number):
                raise ValueError()

            record[feature] = number

        input_df = pd.DataFrame([record], columns=FEATURES)

        probabilities = model.predict_proba(input_df)[0]
        predicted_class = int(model.predict(input_df)[0])
        confidence = float(max(probabilities))

        results = []
        for class_id, probability in zip(model.classes_, probabilities):
            class_id = int(class_id)
            results.append({
                "class_id": class_id,
                "name": CLASS_NAMES.get(class_id, f"Класс {class_id}"),
                "probability": round(float(probability) * 100, 2)
            })

        return jsonify({
            "prediction": CLASS_NAMES.get(
                predicted_class, f"Класс {predicted_class}"
            ),
            "class_id": predicted_class,
            "confidence": round(confidence * 100, 2),
            "accepted": confidence >= CONFIDENCE_THRESHOLD,
            "threshold": CONFIDENCE_THRESHOLD * 100,
            "probabilities": results
        })

    except (ValueError, TypeError):
        return jsonify({
            "error": "Проверьте введённые значения. Нужны числовые данные."
        }), 400



@app.route("/api/assistant", methods=["POST"])
def assistant():
    data = request.get_json(silent=True) or {}
    query = data.get("question", "")

    print("\n===== RAG DEBUG =====")
    print("QUESTION:", query)
    print("RAG FILE:", __import__("services.rag_service", fromlist=["x"]).__file__)

    result = answer_question(query)

    print("RAG RESULT:", result)
    print("=====================\n")

    if "error" in result:
        return jsonify(result), 400

    return jsonify(result)


@app.route("/api/assistant/info")
def assistant_info():
    return jsonify(get_rag_info())


if __name__ == "__main__":
    app.run(debug=True)
