
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer

from config import TEST_SIZE, RANDOM_STATE
from data_load import load_data

X, _ = load_data()

categorical_features = X.select_dtypes(include=['object', 'string']).columns
numerical_features = X.select_dtypes(include=['int64', 'float64']).columns

ordinal_features = [
    'ExterQual',
    'KitchenQual',
    'ExterCond',
    'BsmtCond',
    'HeatingQC',
    'BsmtQual',
    'GarageCond',
    'GarageQual',
    'FireplaceQu',
    'BsmtExposure',
    'BsmtFinType1',
    'BsmtFinType2',
    'GarageFinish',
    'Functional'
]

structural_ordinal_features = [
    'BsmtCond',
    'BsmtQual',
    'BsmtExposure',
    'BsmtFinType1',
    'BsmtFinType2',
    'GarageCond',
    'GarageQual',
    'GarageFinish',
    'FireplaceQu'
]

other_ordinal_features = [
    col for col in ordinal_features
    if col in categorical_features and
    col not in structural_ordinal_features
]

structural_nominal_features = [
    'Alley',
    'MasVnrType',
    'GarageType',
    'PoolQC',
    'Fence',
    'MiscFeature'
]

other_nominal_features = [
    col for col in categorical_features
    if col not in ordinal_features and
    col not in structural_nominal_features
]

ordinal_categories = {
    'ExterQual': ['Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'KitchenQual': ['Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'ExterCond': ['Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'BsmtQual': ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'BsmtCond': ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'HeatingQC': ['Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'GarageCond': ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'GarageQual': ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'FireplaceQu': ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'BsmtExposure': ['None', 'No', 'Mn', 'Av', 'Gd'],
    'BsmtFinType1': ['None', 'Unf', 'LwQ', 'Rec', 'BLQ', 'ALQ', 'GLQ'],
    'BsmtFinType2': ['None', 'Unf', 'LwQ', 'Rec', 'BLQ', 'ALQ', 'GLQ'],
    'GarageFinish': ['None', 'Unf', 'RFn', 'Fin'],
    'Functional': ['Sal', 'Sev', 'Maj2', 'Maj1', 'Mod', 'Min2', 'Min1', 'Typ']
}

structural_ordinal_categories = {
    feature: ordinal_categories[feature]
    for feature in structural_ordinal_features
}

other_ordinal_categories = {
    feature: ordinal_categories[feature]
    for feature in other_ordinal_features
}

def build_preprocessor():   

    numerical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median'))
    ])

    structural_ordinal_pipeline = Pipeline([
        ('imputer', SimpleImputer(
            strategy='constant',
            fill_value='None'
        )),
        ('encoder', OrdinalEncoder(
            categories=list(structural_ordinal_categories.values())
        ))
    ])

    other_ordinal_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OrdinalEncoder(
            categories=list(other_ordinal_categories.values())
        ))
    ])

    structural_nominal_pipeline = Pipeline([
        ('imputer', SimpleImputer(
            strategy='constant',
            fill_value='None'
        )),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    other_nominal_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_pipeline, numerical_features),

            ('ord_struct', structural_ordinal_pipeline, structural_ordinal_features),

            ('ord_other', other_ordinal_pipeline, other_ordinal_features),

            ('norm_struct', structural_nominal_pipeline, structural_nominal_features),

            ('norm_other', other_nominal_pipeline, other_nominal_features)

        ],
        remainder='drop'
        
    )

    return preprocessor