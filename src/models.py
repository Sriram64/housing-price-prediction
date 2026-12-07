from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBRegressor

from data_preprocessing import build_preprocessor
from config import RANDOM_STATE

def build_model(model_name, model_params=None):

    model_params = model_params or {}

    preprocessor = build_preprocessor()

    if model_name == 'linear_regressor':
        regressor = LinearRegression(**model_params)

    elif model_name == 'decision_tree':
        regressor = DecisionTreeRegressor(
            random_state=RANDOM_STATE,
            **model_params
        )

    elif model_name == 'random_forest':
        regressor = RandomForestRegressor(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            **model_params
        )

    elif model_name == 'xgboost':
        regressor = XGBRegressor(
            random_state=RANDOM_STATE,
            tree_method='hist',
            n_jobs=-1,
            **model_params
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', regressor)
    ])

    return pipeline

