from enum import Enum
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd

from pandera.pandas import Check
from pandera.pandas import Column
from pandera.pandas import DataFrameSchema
from pandera.pandas import Parser
from sklearn.preprocessing import StandardScaler


# EDIT THIS
DATA_DIR: Path = Path(
    "/workspaces/ml_4_health_care_explainability_and_interpretability/data"
)
# EDIT THIS

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

HEART_DATA: Path = DATA_DIR / "heart.csv"
SPLITS_HEART_DATA: Path = DATA_DIR / "splits_heart.csv"


NUMERICAL_COLS = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
GAUSSIAN_COLS = ["Age", "RestingBP", "MaxHR"]
SKEWED_COLS = ["Cholesterol", "Oldpeak"]

CATEGORICAL_COLS = [
    "Sex",
    "ChestPainType",
    "FastingBS",
    "RestingECG",
    "ExerciseAngina",
    "ST_Slope",
]
BINARY_COLS = ["Sex", "ExerciseAngina"]  # drop_first
MULTI_CAT_COLS = ["ChestPainType", "RestingECG", "ST_Slope"]  # full one-hot
PASSTHROUGH_BINARY = ["FastingBS"]  # already 0/1
LABEL_COL = "HeartDisease"

IMPUTE_COLS = ["RestingBP", "Cholesterol"]


class Sex(StrEnum):
    MALE = "M"
    FEMALE = "F"


class ChestPainType(StrEnum):
    TYPICAL_ANGINA = "TA"
    ATYPICAL_ANGINA = "ATA"
    NON_ANGINAL_PAIN = "NAP"
    ASYMPTOMATIC = "ASY"


class FastingBS(int, Enum):
    NORMAL = 0
    HIGH = 1


class RestingECG(StrEnum):
    NORMAL = "Normal"
    ST = "ST"
    LVH = "LVH"


class ExerciseAngina(StrEnum):
    YES = "Y"
    NO = "N"


class STSlope(StrEnum):
    UP = "Up"
    FLAT = "Flat"
    DOWN = "Down"


class HeartDisease(int, Enum):
    NORMAL = 0
    DISEASE = 1


HEART_SCHEMA = DataFrameSchema(
    columns={
        "Age": Column(
            int,
            checks=Check.in_range(28, 77),
            nullable=False,
            required=True,
            description="age in years",
        ),
        "Sex": Column(
            str,
            checks=Check.isin([e.value for e in Sex]),
            nullable=False,
            required=True,
            description="(1 = male; 0 = female)",
        ),
        "ChestPainType": Column(
            str,
            checks=Check.isin([e.value for e in ChestPainType]),
            nullable=False,
            required=True,
            description="chest pain type",
        ),
        "RestingBP": Column(
            float,
            checks=Check.in_range(80.0, 200.0),
            nullable=True,
            required=True,
            coerce=True,
            parsers=Parser(lambda s: s.replace(0, np.nan)),
            description="resting blood pressure (in mm Hg on admission to the hospital)",
        ),
        "Cholesterol": Column(
            float,
            checks=Check.in_range(85.0, 603.0),
            nullable=True,
            required=True,
            coerce=True,
            parsers=Parser(lambda s: s.replace(0, np.nan)),
            description="serum cholestoral in mg/dl",
        ),
        "FastingBS": Column(
            int,
            checks=Check.isin([e.value for e in FastingBS]),
            nullable=False,
            required=True,
            description="(fasting blood sugar > 120 mg/dl) (1 = true; 0 = false)",
        ),
        "RestingECG": Column(
            str,
            checks=Check.isin([e.value for e in RestingECG]),
            nullable=False,
            required=True,
            description="resting electrocardiographic results",
        ),
        "MaxHR": Column(
            int,
            checks=Check.in_range(60, 202),
            nullable=False,
            required=True,
            description="maximum heart rate achieved",
        ),
        "ExerciseAngina": Column(
            str,
            checks=Check.isin([e.value for e in ExerciseAngina]),
            nullable=False,
            required=True,
            description="exercise induced angina (1 = yes; 0 = no)",
        ),
        "Oldpeak": Column(
            float,
            checks=Check.in_range(-2.6, 6.2),
            nullable=False,
            required=True,
            description="ST depression induced by exercise relative to rest",
        ),
        "ST_Slope": Column(
            str,
            checks=Check.isin([e.value for e in STSlope]),
            nullable=False,
            required=True,
            description="the slope of the peak exercise ST segment",
        ),
        "HeartDisease": Column(
            int,
            checks=Check.isin([e.value for e in HeartDisease]),
            nullable=False,
            required=True,
            description="output class [1: heart disease, 0: Normal]",
        ),
    },
    strict=True,
    coerce=False,
    unique_column_names=True,
)


class Split(StrEnum):
    TRAIN = "train"
    TEST = "test"


SPLITS_HEART_SCHEMA = DataFrameSchema(
    columns={
        "row_index": Column(
            int,
            checks=Check.greater_than_or_equal_to(0),
            nullable=False,
            required=True,
            unique=True,
            description="zero-based row index into heart.csv",
        ),
        "split": Column(
            str,
            checks=Check.isin([e.value for e in Split]),
            nullable=False,
            required=True,
            description="split assignment [train, test]",
        ),
    },
    strict=True,
    coerce=False,
    unique_column_names=True,
)


def load_raw_heart_dataset(path: Path = HEART_DATA) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Heart dataset not found at: {path}")
    df = pd.read_csv(path)
    return HEART_SCHEMA.validate(df, lazy=True)


def _signed_log1p(x: pd.Series) -> pd.Series:
    return np.sign(x) * np.log1p(np.abs(x))


def _split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a DataFrame into features and label."""
    x = df.drop(columns=[LABEL_COL])
    y = df[LABEL_COL]
    return x, y


def unscale_feature(
    feature_name: str,
    scaled_values: np.ndarray,
    artifacts: dict,
) -> np.ndarray:

    if feature_name not in NUMERICAL_COLS:
        return scaled_values

    scaler: StandardScaler = artifacts["scaler"]
    col_idx = NUMERICAL_COLS.index(feature_name)

    original = scaled_values * scaler.scale_[col_idx] + scaler.mean_[col_idx]

    if feature_name in SKEWED_COLS:
        original = np.sign(original) * (np.expm1(np.abs(original)))

    return original


def _preprocess(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, dict]:
    train = train_df.copy()
    test = test_df.copy()

    medians = {col: train[col].median() for col in IMPUTE_COLS}
    for col, median in medians.items():
        train[col] = train[col].fillna(median)
        test[col] = test[col].fillna(median)

    for col in SKEWED_COLS:
        train[col] = _signed_log1p(train[col])
        test[col] = _signed_log1p(test[col])

    scaler = StandardScaler()
    train[NUMERICAL_COLS] = scaler.fit_transform(train[NUMERICAL_COLS])
    test[NUMERICAL_COLS] = scaler.transform(test[NUMERICAL_COLS])

    train = pd.get_dummies(train, columns=BINARY_COLS, drop_first=True, dtype=int)
    test = pd.get_dummies(test, columns=BINARY_COLS, drop_first=True, dtype=int)
    train = pd.get_dummies(train, columns=MULTI_CAT_COLS, drop_first=False, dtype=int)
    test = pd.get_dummies(test, columns=MULTI_CAT_COLS, drop_first=False, dtype=int)
    test = test.reindex(columns=train.columns, fill_value=0)

    x_train, y_train = _split_xy(train)
    x_test, y_test = _split_xy(test)

    artifacts = {"scaler": scaler, "medians": medians}
    return x_train, y_train, x_test, y_test, artifacts


def load_heart_splits(
    heart_path: Path = HEART_DATA,
    splits_path: Path = SPLITS_HEART_DATA,
    preprocess: bool = True,
) -> tuple:
    df = load_raw_heart_dataset(heart_path)

    if not splits_path.is_file():
        raise FileNotFoundError(f"Splits file not found at: {splits_path}")
    splits = SPLITS_HEART_SCHEMA.validate(pd.read_csv(splits_path), lazy=True)

    if len(splits) != len(df):
        raise ValueError(
            f"Splits length ({len(splits)}) does not match heart dataset length ({len(df)})."
        )
    if not (
        splits["row_index"].sort_values().reset_index(drop=True)
        == pd.Series(range(len(df)))
    ).all():
        raise ValueError(
            "splits_heart.csv 'row_index' column must cover every row exactly once."
        )

    splits_sorted = splits.sort_values("row_index").reset_index(drop=True)
    train_mask = (splits_sorted["split"] == Split.TRAIN.value).to_numpy()
    test_mask = (splits_sorted["split"] == Split.TEST.value).to_numpy()

    train_df = df.loc[train_mask].reset_index(drop=True)
    test_df = df.loc[test_mask].reset_index(drop=True)

    if preprocess:
        return _preprocess(train_df, test_df)

    x_train, y_train = _split_xy(train_df)
    x_test, y_test = _split_xy(test_df)
    return x_train, y_train, x_test, y_test, {}
