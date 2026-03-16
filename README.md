# Spam Email Classifier

A simple email spam classifier project with preprocessing, feature extraction, and a Flask app.

## Project Structure

```
spam-email-classifier/
├── app/
│   ├── app.py
│   └── templates/
│       └── index.html
├── src/
│   ├── __init__.py
│   ├── preprocess.py
│   ├── features.py
│   └── ...
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup

1. Create a virtual environment:

```bash
python -m venv venv
```

2. Activate it:

- Windows: `venv\\Scripts\\activate`
- macOS/Linux: `source venv/bin/activate`

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the app:

```bash
python app/app.py
```
