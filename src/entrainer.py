
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Project paths
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "network_traffic.csv"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)


def main():
    # 1. Load dataset
    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["label"])
    y = (df["label"] == "Intrusion").astype(int)

    print("DATASET LOADED")
    print(f"Records: {len(df)}")
    print(f"Features: {X.shape[1]}")

    # 2. Identify numerical and categorical columns
    numerical_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", numerical_features),
            ("categorical", OneHotEncoder(handle_unknown="ignore"),
             categorical_features)
        ]
    )

    # 3. Build Random Forest pipeline
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            max_depth=15,
            min_samples_split=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])

    # 4. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # 5. Train model
    print("\nTRAINING RANDOM FOREST...")
    model.fit(X_train, y_train)

    # 6. Test evaluation
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba)
    }

    print("\nTEST RESULTS")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nCLASSIFICATION REPORT")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Normal", "Intrusion"]
    ))

    # 7. Five-fold stratified cross-validation
    print("\n5-FOLD CROSS-VALIDATION...")

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    cv_results = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    cv_metrics = {}

    print("\nCROSS-VALIDATION RESULTS")
    for name in scoring:
        values = cv_results[f"test_{name}"]
        cv_metrics[name] = {
            "mean": float(values.mean()),
            "std": float(values.std())
        }
        print(
            f"{name}: {values.mean():.4f} "
            f"+/- {values.std():.4f}"
        )

    # 8. Save trained model
    model_path = MODEL_DIR / "random_forest_model.joblib"
    joblib.dump(model, model_path)

    # 9. Save metrics
    results = {
        "test_metrics": {
            name: float(value)
            for name, value in metrics.items()
        },
        "cross_validation": cv_metrics,
        "dataset": {
            "records": int(len(df)),
            "features": int(X.shape[1]),
            "training_records": int(len(X_train)),
            "testing_records": int(len(X_test))
        }
    }

    with open(RESULT_DIR / "metrics.json", "w") as file:
        json.dump(results, file, indent=4)

    # 10. Save confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Normal", "Intrusion"]
    )

    display.plot(cmap="Blues")
    plt.title("Random Forest - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    print("\nPROJECT ARTIFACTS SAVED")
    print(f"Model: {model_path}")
    print(f"Metrics: {RESULT_DIR / 'metrics.json'}")
    print(f"Confusion matrix: {RESULT_DIR / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
