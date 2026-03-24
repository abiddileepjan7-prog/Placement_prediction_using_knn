from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load model and scaler
model = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")


# Homepage
@app.route("/")
def home():
    return render_template("index.html")


# Prediction API
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get data from frontend
        data = request.json["features"]

        # Convert to numpy array
        data = np.array(data).reshape(1, -1)

        # Scale input
        data = scaler.transform(data)

        # Predict
        prediction = model.predict(data)

        # Convert output to readable text
        result = "Eligible For Placement ✅" if prediction[0] == 1 else "Not Eligible For Placement ❌"

        return jsonify({"prediction": result})

    except Exception as e:
        print("ERROR:", e)
        return jsonify({"error": str(e)})


if __name__ == "__main__":
    app.run(debug=True)