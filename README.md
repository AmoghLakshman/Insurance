
# Insurance Claims Streamlit Dashboard

This package contains a Streamlit app (app.py) to explore insurance claims data, train classification models, and predict policy status.

Files included at repository root:
- app.py
- sample_insurance.csv
- README.md
- requirements.txt

## Deploy
1. Push these files to the root of a GitHub repository.
2. In Streamlit Cloud, create a new app and point it to `app.py`.
3. Streamlit Cloud will install packages from `requirements.txt` and run the app.

Notes:
- Use the Models tab to train models before using Upload & Predict.
- The app auto-drops ID-like columns for safety.
