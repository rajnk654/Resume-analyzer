from flask import Flask, render_template, request
import pickle
import pdfplumber
import numpy as np
import os

app = Flask(__name__)

# ---------------- LOAD MODEL ----------------
MODEL_PATH = "resume_model.pkl"

with open(MODEL_PATH, "rb") as file:
    data = pickle.load(file)

model = data["model"]
vectorizer = data["vectorizer"]
label_encoder = data["label_encoder"]

# ---------------- PDF TEXT EXTRACTION ----------------
def extract_text_from_pdf(uploaded_file):
    text = ""
    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text.strip()

# ---------------- HOME ROUTE ----------------
@app.route("/", methods=["GET", "POST"])
def home():

    if request.method == "POST":

        job_desc = request.form.get("job_desc")
        uploaded_file = request.files.get("resume")

        if uploaded_file and job_desc:

            resume_text = extract_text_from_pdf(uploaded_file)
            combined_text = resume_text + " " + job_desc

            X = vectorizer.transform([combined_text])

            prediction = model.predict(X)
            category = label_encoder.inverse_transform(prediction)[0]

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X)
                match_percentage = round(np.max(probs) * 100, 2)
            else:
                match_percentage = 0

            if match_percentage >= 75:
                message = "Strong match"
            elif match_percentage >= 50:
                message = "Moderate match"
            else:
                message = "Low match"

            return render_template(
                "index.html",
                result=True,
                category=category,
                match_percentage=match_percentage,
                message=message,
                job_desc=job_desc  #  keeps textarea value
            )

    # GET request
    return render_template(
        "index.html",
        result=False,
        job_desc=""
    )


if __name__ == "__main__":
    app.run(debug=True)
