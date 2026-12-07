import optuna
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split

from xgboost import XGBRegressor

from config import (
    RANDOM_STATE,
    TEST_SIZE,
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME,
    MODEL_DIR,
    BEST_MODEL_PATH
)

from data_load import load_data, split_data
from data_preprocessing import build_preprocessor
from evaluate import eval

from sklearn.pipeline import Pipeline
import joblib

def objective(trial, train_x, train_y, val_x, val_y):

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "gamma": trial.suggest_float("gamma", 1e-8, 1.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "tree_method": "hist",
        "random_state": 42,
        "n_jobs": -1,
        
    }

    model = Pipeline([
        ('preprocessor', build_preprocessor()),
        ('regressor', XGBRegressor(**params))
    ])

    with mlflow.start_run(nested=True):

        model.fit(train_x, train_y)

        metrics = eval(
            model,
            val_x,
            val_y
        )

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

    return metrics['rmse']

def tune_model(n_trials=15):

    X, y = load_data()

    train_x, val_x, train_y, val_y = split_data(X, y)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(run_name='optuna_xgboost_optimization'):

        study = optuna.create_study(
            direction="minimize"
        )

        study.optimize(
            lambda trial: objective(
                trial,
                train_x,
                train_y,
                val_x,
                val_y
            ),
            n_trials=n_trials
        )

        best_params = study.best_trial.params

        print("Best parameters: ")
        print(best_params)

        print("Best validations RMSE: ")
        print(study.best_value)

        best_model = Pipeline([
            ('preprocessor', build_preprocessor()),
            ('regressor', XGBRegressor(
                **best_params,
                tree_method='hist',
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ])

        best_model.fit(X, y)

        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        joblib.dump(best_model, BEST_MODEL_PATH)

        mlflow.log_params(best_params)
        mlflow.log_metric(
            "best_validation_rmse",
            study.best_value
        )

        mlflow.sklearn.log_model(
            best_model,
            name="best_model",
            serialization_format="cloudpickle"
        )

    return best_model, study

if __name__ == "__main__":
    tune_model(n_trials=15)