# Resume-analyzer
Resume Analyzer – A machine learning–based web application that analyzes resumes against job descriptions to predict the best-matched role and ATS match percentage.

## 🚀 Overview
This application simulates an Applicant Tracking System (ATS) used by recruiters to filter and rank resumes efficiently.

The system:
- Extracts resume content from uploaded PDF files
- Combines it with the job description
- Applies TF-IDF vectorization
- Uses a trained ML classification model
- Predicts the best-matched role
- Calculates match percentage using probability scores

---
## 🛠️ Technology Stack

- **Backend:** Python, Flask
- **Machine Learning:** Scikit-learn, TF-IDF, Pickle
- **PDF Processing:** pdfplumber
- **Frontend:** HTML, CSS (Dark Theme UI)
- **Deployment:** Render
- **Version Control:** Git & GitHub

---
## 📂 Project Structure

Resume-analyzer/
│
├── app.py
├── resume_model.pkl
├── requirements.txt
├── templates/
│ └── index.html
└── README.md

---

## ⚙️ Local Setup & Installation

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/rajnk654/Resume-analyzer.git
cd Resume-analyzer

2️⃣ Create Virtual Environment
python -m venv .myenv
Activate Environment:
Windows:
.myenv\Scripts\activate
Mac/Linux:
source .myenv/bin/activate

3️⃣ Install Dependencies
pip install -r requirements.txt

4️⃣ Run the Application
python app.py
