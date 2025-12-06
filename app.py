#importing required libraries
from flask import Flask, request, render_template
import numpy as np
import warnings
import pickle
import os
from feature import FeatureExtraction

warnings.filterwarnings("ignore")

# Load Model
model_path = os.path.join("pickle", "model.pkl")
with open(model_path, "rb") as file:
    gbc = pickle.load(file)

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        url = request.form["url"]

        # Extract features
        obj = FeatureExtraction(url)
        features = np.array(obj.getFeaturesList()).reshape(1, 30)

        # Predictions
        y_pred = gbc.predict(features)[0]
        y_prob_phishing = gbc.predict_proba(features)[0][0]
        y_prob_safe = gbc.predict_proba(features)[0][1]

        result = "Safe" if y_pred == 1 else "Phishing"

        return render_template(
            "index.html",
            prediction=result,
            safe_prob=round(y_prob_safe * 100, 2),
            phishing_prob=round(y_prob_phishing * 100, 2),
            url=url
        )
    
    return render_template("index.html", prediction=None)
    

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
