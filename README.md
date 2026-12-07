Housing Price Prediction model

An end-to-end machine learning project that predicts residential property sale prices using the Ames Housing dataset.

## Project Overview

This project explores a complete machine learning workflow, including exploratory data analysis, preprocessing, model training, hyperparameter optimization, experiment tracking, and API deployment.

## Tech Stack

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Optuna
- MLflow
- FastAPI

## Project Structure

- `src/` — Data loading, preprocessing, training, evaluation, and API code
- `notebooks/` — Exploratory analysis and experimentation
- `models/` — Saved trained model artifacts

## Running Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the API from the project root:

```bash
uvicorn src.api:app --reload
```

Open the interactive API documentation at:

`http://127.0.0.1:8000/docs`

## API Endpoints

- `GET /` — API health check
- `POST /predict` — Predict a house sale price from property features

## Deployment

The API is deployed using Render.

## Future Improvements

- Automated API tests
- Docker containerization
- CI/CD with GitHub Actions
- Prediction monitoring and model versioning