from train import train_and_evaluate_model
from tune import tune_model

def main():

    models = [
        'linear_regressor',
        'decision_tree',
        'random_forest',
        'xgboost'
    ]

    for model in models:
        train_and_evaluate_model(model)

    best_model, study = tune_model(n_trials=15)

    print("\nTraining Complete!")

if __name__ == "__main__":
    main()