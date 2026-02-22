from flask import Flask, request, render_template
import pickle
import re
import string

app = Flask(__name__)

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Clean function (same as notebook)
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    return text

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    news = request.form['news']

    if not news.strip():
        return render_template('index.html', prediction="Please enter text")

    cleaned = clean_text(news)
    vector = vectorizer.transform([cleaned])

    pred = model.predict(vector)[0]
    prob = model.predict_proba(vector)[0]

    confidence = round(max(prob) * 100, 2)

    if pred == 1:
        result = "Real News ✅"
    else:
        result = "Fake News ❌"

    return render_template('index.html', prediction=result, confidence=confidence)

if __name__ == "__main__":
    app.run(debug=True)
    
import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)