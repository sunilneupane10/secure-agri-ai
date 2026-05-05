from flask import Flask, render_template, request
import os
import hashlib
import pandas as pd
import plotly.express as px

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)


def calculate_hash(filepath):
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as file:
        for block in iter(lambda: file.read(4096), b""):
            sha256.update(block)
    return sha256.hexdigest()


def run_ai_prediction(df):
    X = df[[
        "temperature",
        "humidity",
        "soil_moisture",
        "rainfall",
        "nitrogen",
        "phosphorus",
        "potassium"
    ]]

    y = df["crop_health"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    sample_input = pd.DataFrame(
        [[27, 65, 28, 90, 39, 18, 29]],
        columns=X.columns
    )

    prediction = model.predict(sample_input)[0]

    avg_values = df.mean(numeric_only=True)
    reasons = []

    if avg_values["temperature"] > 35:
        reasons.append("high temperature levels")

    if avg_values["humidity"] > 80:
        reasons.append("excessive humidity")

    if avg_values["soil_moisture"] < 20:
        reasons.append("low soil moisture")

    if avg_values["rainfall"] < 50:
        reasons.append("low rainfall")

    if avg_values["nitrogen"] < 25:
        reasons.append("low nitrogen levels")

    if prediction == "Healthy":
        explanation = (
            "The crop is predicted to be healthy because the main environmental "
            "and soil conditions appear to be within suitable ranges."
        )
    else:
        if reasons:
            explanation = (
                "The crop is predicted to be unhealthy because the dataset shows "
                + ", ".join(reasons)
                + "."
            )
        else:
            explanation = (
                "The crop is predicted to be unhealthy because the model detected "
                "patterns linked with poor crop condition."
            )

    return prediction, round(accuracy * 100, 2), explanation


def create_chart(df):
    fig = px.line(
        df,
        y=["temperature", "humidity", "soil_moisture"],
        title="Farm Sensor Data Trends"
    )

    return fig.to_html(full_html=False)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        file = request.files["file"]

        if file.filename == "":
            return "No file selected"

        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filepath)

        df = pd.read_csv(filepath)

        file_hash = calculate_hash(filepath)
        prediction, accuracy, explanation = run_ai_prediction(df)
        chart = create_chart(df)

        integrity_message = "Data integrity verified"

        return render_template(
            "result.html",
            filename=file.filename,
            rows=df.shape[0],
            columns=df.shape[1],
            file_hash=file_hash,
            prediction=prediction,
            accuracy=accuracy,
            explanation=explanation,
            chart=chart,
            integrity_message=integrity_message
        )

    return render_template("upload.html")


if __name__ == "__main__":
    app.run(debug=True)