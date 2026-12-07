from data_load import load_data, split_data
from models import build_model
from evaluate import eval

def train_and_evaluate_model(model_name, model_params=None):
    X, y = load_data()

    train_x, val_x, train_y, val_y = split_data(X, y)

    model = build_model(
        model_name,
        model_params
    )

    model.fit(train_x, train_y)

    metrics = eval(
        model,
        val_x,
        val_y
    )

    print(model_name, "\n")

    for metrics, scores in metrics.items():
        print(f"{metrics}: {scores}\n")

    return model, metrics

if __name__ == "__main__":

    models = [
        'linear_regressor',
        'decision_tree',
        'random_forest',
    ]

    for model in models:
        train_and_evaluate_model(model)