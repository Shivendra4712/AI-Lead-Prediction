from flask import Flask

app = Flask(__name__)

@app.route("/")
def home():
    return "MRM AI Lead Prediction Project is Running!"

if __name__ == "__main__":
    app.run(debug=True)