from flask import Flask, request, jsonify
from joblib import load
import pandas as pd

app = Flask(__name__, static_folder='static')

# Load model
model = load("model/water_potability_model.pkl")

@app.route('/')
def index():
    return app.send_static_file('index.html')

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        required_fields = [
            "ph", "Hardness", "Solids", "Chloramines",
            "Sulfate", "Conductivity", "Organic_carbon",
            "Trihalomethanes", "Turbidity"
        ]

        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400

        # Convert ke DataFrame untuk model
        df = pd.DataFrame([data])

        prediction = model.predict(df)[0]
        label = "Layak Minum" if prediction == 1 else "Tidak Layak Minum"

        return jsonify({
            "prediction": int(prediction),
            "label": label
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
