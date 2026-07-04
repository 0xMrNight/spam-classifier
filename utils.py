import os
import pickle
import re
from string import punctuation as p
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Ensure required nltk resources are downloaded 
def nltk_resources():
    resources = ['stopwords', 'punkt', 'wordnet']
    for res in resources:
        nltk.download(res, quiet=True)

nltk_resources()

sw = set(stopwords.words('english'))
lm = WordNetLemmatizer()

def clean_text(text: str) -> str:
    """
    Preprocess raw text message for spam classification.
    """
    text = str(text).lower()
    
    text = re.sub(r'https?://\S+|www\.\S+', 'tokenurl', text)
    text = re.sub(r'\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}', 'tokendate', text)
    text = re.sub(r'[\w\.-]+@[\w\.-]+\.\w+', 'tokenemail', text)
    
    text = text.replace('$', ' tokensymbolcurrency ')
    text = text.replace('!', ' tokensymbolexclamation ')

    # remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)

    tokens = word_tokenize(text)
    filtered = []

    for token in tokens:
        if token not in sw and token not in p:
            filtered.append(lm.lemmatize(token))

    return ' '.join(filtered)

def load_model_bundle(bundle_path: str = 'bundle.pkl'):
    if not os.path.exists(bundle_path):
        raise FileNotFoundError(f"Model bundle file '{bundle_path}' not found. Please train the model or ensure bundle.pkl exists.")
    with open(bundle_path, 'rb') as f:
        vec, model = pickle.load(f)
    return vec, model

def predict_spam(text: str, bundle_path: str = 'bundle.pkl'):
    vec, model = load_model_bundle(bundle_path)
    cleaned = clean_text(text)
    vec_text = vec.transform([cleaned])

    probabilities = model.predict_proba(vec_text)[0]
    pred_class = model.predict(vec_text)[0]
    
    label = "Spam" if pred_class == 1 else "Ham"
    confidence = float(probabilities[1] if pred_class == 1 else probabilities[0])
    
    prob_dict = {
        "Ham": float(probabilities[0]),
        "Spam": float(probabilities[1])
    }

    return label, confidence, prob_dict
