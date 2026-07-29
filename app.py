from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("models/lead_model.pkl")


@app.route("/")
def home():
    return render_template(
        "index.html",
        visits="",
        time="",
        pages="",
        prediction_text=None,
        probability=None,
        potential=None
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        visits = float(request.form["visits"])
        time_spent = float(request.form["time"])
        page_views = float(request.form["pages"])

        input_data = pd.DataFrame(
            [[visits, time_spent, page_views]],
            columns=[
                "TotalVisits",
                "Total Time Spent on Website",
                "Page Views Per Visit"
            ]
        )

        prediction = model.predict(input_data)
        probability = model.predict_proba(input_data)

        probability_percent = round(probability[0][1] * 100, 2)

        if prediction[0] == 1:
            result = "✅ Lead Will Convert"
        else:
            result = "❌ Lead Will Not Convert"

        if probability_percent >= 70:
            potential = "🔥 High Potential Lead"
        elif probability_percent >= 40:
            potential = "⚡ Medium Potential Lead"
        else:
            potential = "🔴 Low Potential Lead"

        return render_template(
            "index.html",
            prediction_text=result,
            probability=probability_percent,
            potential=potential,
            visits=visits,
            time=time_spent,
            pages=page_views
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Error: {e}",
            visits=request.form.get("visits", ""),
            time=request.form.get("time", ""),
            pages=request.form.get("pages", ""),
            probability=0,
            potential=""
        )


if __name__ == "__main__":
    app.run(debug=True)