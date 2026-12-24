"""Training script for Monster Hunter Monster Size Tier (is_large) classifier."""

import os
import zipfile
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def load_monster_games(base_dir: str) -> pd.DataFrame:
    """Load monster_games.csv from training_data.zip or data/monster_games.csv."""
    zip_path = os.path.join(base_dir, "training_data.zip")
    csv_path = os.path.join(base_dir, "data", "monster_games.csv")
    if os.path.exists(zip_path):
        with zipfile.ZipFile(zip_path, "r") as zf:
            with zf.open("monster_games.csv") as f:
                return pd.read_csv(f)
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    raise FileNotFoundError("Could not find training_data.zip or data/monster_games.csv")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean missing values, normalize labels, and engineer structured features."""
    df = df.copy()
    df["type"] = df["type"].fillna("Unknown").astype(str).str.strip().replace({"Relicts": "Relict"})
    for col in ["elements", "ailments", "weakness"]:
        df[col] = (
            df[col]
            .fillna("None")
            .astype(str)
            .str.replace("; ", ";", regex=False)
            .str.strip()
        )
    df["info"] = df["info"].fillna("").astype(str).str.strip()
    df["has_sub_species"] = df["sub_species"].notna().astype(int)
    df["is_large"] = df["is_large"].astype(int)
    return df


def build_pipeline() -> Pipeline:
    """Build preprocessing + LogisticRegression classification pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("type_ohe", OneHotEncoder(handle_unknown="ignore"), ["type"]),
            ("elements_mh", CountVectorizer(token_pattern=r"[^;]+", lowercase=False), "elements"),
            ("ailments_mh", CountVectorizer(token_pattern=r"[^;]+", lowercase=False), "ailments"),
            ("weakness_mh", CountVectorizer(token_pattern=r"[^;]+", lowercase=False), "weakness"),
            ("sub_sp", "passthrough", ["has_sub_species"]),
            ("info_tfidf", TfidfVectorizer(max_features=500, stop_words="english"), "info"),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )


def save_plots(df: pd.DataFrame, y_test: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, out_dir: str) -> None:
    """Save class distribution and evaluation plots for the narrative report."""
    os.makedirs(out_dir, exist_ok=True)

    # 1. Class distribution plot
    counts = df["is_large"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    bars = ax.bar(["Small Monster (0)", "Large Monster (1)"], [counts[0], counts[1]], color=["#4C78A8", "#F58518"])
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 10, f"{int(b.get_height())}", ha="center", fontweight="bold")
    ax.set_title("Class Distribution in monster_games.csv (n=868)")
    ax.set_ylabel("Number of Records")
    ax.set_ylim(0, max(counts) * 1.15)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "class_distribution.png"), dpi=150)
    plt.close()

    # 2. Confusion Matrix & ROC Curve
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    axes[0].imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            axes[0].text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12, fontweight="bold")
    axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(["Small (0)", "Large (1)"])
    axes[0].set_yticks([0, 1]); axes[0].set_yticklabels(["Small (0)", "Large (1)"])
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Actual")
    axes[0].set_title("Confusion Matrix (Test Set)")

    axes[1].plot(fpr, tpr, color="#4C78A8", lw=2, label=f"ROC-AUC = {auc:.4f}")
    axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--")
    axes[1].set_xlabel("False Positive Rate"); axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("ROC Curve (Test Set)")
    axes[1].legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "evaluation_metrics.png"), dpi=150)
    plt.close()


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    df = clean_data(load_monster_games(base_dir))

    feature_cols = ["type", "elements", "ailments", "weakness", "has_sub_species", "info"]
    X = df[feature_cols]
    y = df["is_large"].values
    groups = df["monster_id"].values

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    print(f"Total rows: {len(df)} | Train: {len(X_train)} | Test: {len(X_test)} (group-split by monster_id)")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"F1 Score: {f1_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC:  {roc_auc_score(y_test, y_prob):.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=["Small (0)", "Large (1)"]))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    model_path = os.path.join(base_dir, "model.joblib")
    joblib.dump(pipeline, model_path)
    print(f"\nSaved trained model to: {model_path}")

    save_plots(df, y_test, y_pred, y_prob, os.path.join(base_dir, "plots"))
    print("Saved evaluation plots to plots/")


if __name__ == "__main__":
    main()
