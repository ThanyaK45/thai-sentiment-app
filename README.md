# 🇹🇭 Thai E-Commerce Sentiment Analysis App

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](Put_Your_Streamlit_Share_Link_Here)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Library](https://img.shields.io/badge/Library-PyThaiNLP-green)
![Status](https://img.shields.io/badge/Status-Completed-success)

## 📄 Project Overview
This project is an **End-to-End Natural Language Processing (NLP) Web Application** designed to classify Thai customer reviews into **Positive** or **Negative** sentiments. 

The goal is to help businesses automate feedback monitoring by filtering negative reviews for immediate attention. The model handles the complexity of the Thai language (no spaces between words) and addresses data imbalance issues typical in e-commerce datasets.

**🔴 Try the Live Demo:** [Click here to open the App]([Put_Your_Streamlit_Share_Link_Here](https://thai-sentiment-app-fyo7kszwmjgczvbdukjtn5.streamlit.app/))

---

## ✨ Key Features
* **Thai Language Support:** Utilizes `PyThaiNLP` for accurate tokenization and stopword removal tailored for Thai text.
* **Imbalanced Data Handling:** Implements **Class Weight Balancing** in Logistic Regression to improve the detection of minority class (Negative reviews).
* **Real-time Prediction:** User-friendly interface built with **Streamlit** allows users to input text and get instant sentiment probability scores.
* **Explainable Outputs:** Displays confidence scores (Probability) to show how sure the model is about the prediction.

---

## 🛠️ Tech Stack & Tools
* **Language:** Python
* **Data Processing:** Pandas, NumPy
* **NLP:** PyThaiNLP (Tokenization, Stopwords)
* **Machine Learning:** Scikit-learn
    * *Vectorization:* TF-IDF (Term Frequency-Inverse Document Frequency)
    * *Model:* Logistic Regression (with `class_weight='balanced'`)
* **Deployment:** Streamlit Cloud

---

## 📊 Model Performance
Since e-commerce datasets are often skewed (mostly positive reviews), accuracy can be misleading. I focused on improving **Recall** for the negative class to ensure customer complaints are not missed.

* **Model:** Logistic Regression
* **Technique:** TF-IDF Vectorization + Class Weight Adjustment
* **Key Metric:** Successfully improved the **Recall** for Negative sentiment significantly compared to the baseline model, ensuring better detection of critical feedback.

---

## 🚀 How to Run Locally

If you want to run this application on your local machine, follow these steps:

**1. Clone the repository**
```bash
git clone [https://github.com/ThanyaK45/thai-sentiment-app.git](https://github.com/ThanyaK45/thai-sentiment-app.git)
cd thai-sentiment-app
