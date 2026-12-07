import pandas as pd
from sklearn.model_selection import train_test_split

from config import TRAIN_PATH, TEST_PATH, TEST_SIZE, RANDOM_STATE, TARGET, ID

def load_data():
    train_data = pd.read_csv(TRAIN_PATH)

    X = train_data.drop(columns=[TARGET, ID])
    y = train_data[TARGET]

    return X, y

def split_data(X, y):
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    return X_train, X_val, y_train, y_val

def load_test_data():
    test_data = pd.read_csv(TEST_PATH)

    test_ids = test_data[ID]
    X_test = test_data.drop(columns=[ID])

    return test_ids, X_test


