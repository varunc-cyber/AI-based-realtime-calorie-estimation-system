import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# SETTINGS
# ============================================================

DATASET_PATH = "burnex_synthetic_calorie_dataset.csv"

MODEL_DIR = "models"

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "burnex_calorie_model.pkl"
)

TARGET = "target_calories"


# ============================================================
# START
# ============================================================

print("=" * 70)
print("BURN-EX - CALORIE MODEL TRAINING")
print("=" * 70)


# ============================================================
# CHECK DATASET
# ============================================================

if not os.path.exists(DATASET_PATH):

    print()
    print("ERROR: Dataset not found.")
    print()
    print("Expected file:")
    print(DATASET_PATH)
    print()
    print("Make sure the CSV is inside your Burn-Ex folder.")

    raise SystemExit(1)


# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_csv(
    DATASET_PATH
)

print()
print("Dataset loaded successfully.")



# ============================================================
# SHOW COLUMNS
# ============================================================

print()
print("Columns:")

for column in df.columns:

    print(
        " -",
        column
    )


# ============================================================
# CHECK TARGET
# ============================================================

if TARGET not in df.columns:

    print()
    print(
        "ERROR: target_calories column not found."
    )

    raise SystemExit(1)


# ============================================================
# CHECK MISSING VALUES
# ============================================================

print()
print("Checking missing values...")

missing = df.isnull().sum()

total_missing = int(
    missing.sum()
)

if total_missing > 0:

    print(
        "Missing values found:"
    )

    print(
        missing[
            missing > 0
        ]
    )

    print()
    print(
        "Removing rows containing missing values..."
    )

    df = df.dropna().reset_index(
        drop=True
    )

else:

    print(
        "No missing values found."
    )


# ============================================================
# INPUT FEATURES
# ============================================================

categorical_features = [

    "exercise",

    "intensity"

]


numeric_features = [

    "body_weight_kg",

    "duration_sec",

    "met_reference",

    "reps",

    "reps_per_min",

    "primary_angle_avg_deg",

    "primary_angle_min_deg",

    "primary_angle_max_deg",

    "primary_angle_rom_deg",

    "avg_angle_speed_deg_s",

    "peak_angle_speed_deg_s",

    "movement_intensity_deg_s"

]


# ============================================================
# CHECK REQUIRED FEATURES
# ============================================================

required_features = (
    categorical_features
    +
    numeric_features
)


missing_features = [

    column

    for column in required_features

    if column not in df.columns

]


if missing_features:

    print()
    print(
        "ERROR: These required columns are missing:"
    )

    for column in missing_features:

        print(
            " -",
            column
        )

    raise SystemExit(1)


# ============================================================
# X AND Y
# ============================================================

X = df[
    required_features
]

y = df[
    TARGET
]


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42

)


print()



# ============================================================
# PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(

    transformers=[

        (
            "categorical",

            OneHotEncoder(
                handle_unknown="ignore"
            ),

            categorical_features

        ),

        (
            "numeric",

            "passthrough",

            numeric_features

        )

    ]

)


# ============================================================
# RANDOM FOREST REGRESSOR
# ============================================================

regressor = RandomForestRegressor(

    n_estimators=300,

    max_depth=None,

    min_samples_leaf=2,

    random_state=42,

    n_jobs=-1

)


# ============================================================
# COMPLETE ML PIPELINE
# ============================================================

pipeline = Pipeline(

    steps=[

        (
            "preprocessor",

            preprocessor

        ),

        (
            "regressor",

            regressor

        )

    ]

)


# ============================================================
# TRAIN
# ============================================================

print()
print(
    "Training Random Forest..."
)

pipeline.fit(

    X_train,

    y_train

)

print(
    "Training completed."
)


# ============================================================
# PREDICTIONS
# ============================================================

predictions = pipeline.predict(

    X_test

)


# ============================================================
# EVALUATION
# ============================================================

mae = mean_absolute_error(

    y_test,

    predictions

)


rmse = mean_squared_error(

    y_test,

    predictions

) ** 0.5


r2 = r2_score(

    y_test,

    predictions

)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print()
print("=" * 70)
print("MODEL RESULTS")
print("=" * 70)

print(
    f"MAE  : {mae:.4f} kcal"
)

print(
    f"RMSE : {rmse:.4f} kcal"
)

print(
    f"R²   : {r2:.4f}"
)


print()
print(
    "NOTE:"
)


print(
    "MET-derived reference dataset."
)

# ============================================================
# CREATE MODELS DIRECTORY
# ============================================================

os.makedirs(

    MODEL_DIR,

    exist_ok=True

)


# ============================================================
# SAVE MODEL
# ============================================================

joblib.dump(

    pipeline,

    MODEL_PATH

)


print()
print(
    "Model saved successfully:"
)

print(
    MODEL_PATH
)


# ============================================================
# SAMPLE PREDICTIONS
# ============================================================

print()
print("=" * 70)
print("SAMPLE TEST PREDICTIONS")
print("=" * 70)


sample_count = min(

    10,

    len(X_test)

)


sample_X = X_test.iloc[

    :sample_count

]


sample_y = y_test.iloc[

    :sample_count

]


sample_predictions = pipeline.predict(

    sample_X

)


for actual, predicted in zip(

    sample_y,

    sample_predictions

):

    print(

        f"Actual: {actual:.3f} kcal"
        f" | "
        f"Predicted: {predicted:.3f} kcal"

    )


# ============================================================
# FINISHED
# ============================================================

print()
print("=" * 70)
print("CALORIE MODEL TRAINING FINISHED")
print("=" * 70)