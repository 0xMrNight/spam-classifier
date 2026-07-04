# Intelligent Text Analysis for Spam Detection

[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange.svg)](https://scikit-learn.org/)
[![Kaggle Dataset](https://img.shields.io/badge/Dataset-Kaggle-blue?style=flat&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/llabhishekll/fraud-email-dataset/data)

A Machine Learning solution designed to detect and classify email and SMS messages into **Spam** or **Legitimate (Ham)**. 

## 🌟 Key Features

- **NLP Preprocessing Pipeline:** Automatic text cleaning, URL/Email/Date normalization, stopword filtering, and word lemmatization using `NLTK`.
- **Machine Learning Engine:** Powered by TF-IDF Vectorization and Multinomial Naive Bayes classification.
- **CLI Tool:** Simple terminal script (`run.py`) for fast prediction testing.
- **EDA & Training Notebook:** Comprehensive data analysis and multi-model evaluation in `SpamDetection.ipynb`.

## Usage

Download the [Fraud Email Dataset](https://www.kaggle.com/datasets/llabhishekll/fraud-email-dataset/data) from Kaggle.

Place the `fraud_email_.csv` file in the root folder of this project.

Test messages in interactive mode:
```bash
python run.py
```

## Model Training & Performance

The model was trained on the included dataset (`fraud_email_.csv`). During exploratory data analysis (`SpamDetection.ipynb`), multiple algorithms were evaluated:
- **Multinomial Naive Bayes (Chosen)**
- Gaussian Naive Bayes
- Bernoulli Naive Bayes
- Random Forest Classifier

**Text Preprocessing Steps:**
1. Text lowercasing & HTML tag stripping.
2. Normalization of links (`tokenurl`), dates (`tokendate`), and email addresses (`tokenemail`).
3. Currency symbol (`$`) and exclamation mark (`!`) highlighting.
4. Tokenization, removal of English stopwords & punctuation, and WordNet Lemmatization.
