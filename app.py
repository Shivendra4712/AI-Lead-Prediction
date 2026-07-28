from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model
model = joblib.load("models/lead_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Get input values from HTML form
    visits = float(request.form["visits"])
    time_spent = float(request.form["time"])
    page_views = float(request.form["pages"])

    # Create input DataFrame
    input_data = pd.DataFrame(
        [[visits, time_spent, page_views]],
        columns=[
            "TotalVisits",
            "Total Time Spent on Website",
            "Page Views Per Visit"
        ]
    )

    # Make prediction
    prediction = model.predict(input_data)

    # Get prediction probability
    probability = model.predict_proba(input_data)

    # Probability of class 1
    conversion_probability = probability[0][1] * 100

    # Round probability
    probability_percent = round(conversion_probability, 2)

    # Prediction result
    if prediction[0] == 1:
        result = "✅ Lead Will Convert"
    else:
        result = "❌ Lead Will Not Convert"

    # Lead potential category
    if probability_percent >= 70:
        potential = "🔥 High Potential Lead"
    elif probability_percent >= 40:
        potential = "⚡ Medium Potential Lead"
    else:
        potential = "🔴 Low Potential Lead"

    # Send all results to HTML
    return render_template(
        "index.html",
        prediction_text=result,
        probability=probability_percent,
        potential=potential
    )

import os

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))