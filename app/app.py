from flask import Flask, request, render_template
import joblib
from src.preprocess import clean_text
from src.predict import load_artifacts, predict_message

app = Flask(__name__)

# Load model and vectorizer once at startup
model, vectorizer = load_artifacts()

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    message = ''
    if request.method == 'POST':
        message = request.form['message']
        prediction = predict_message(message, model, vectorizer)
    return render_template('index.html', message=message, prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)