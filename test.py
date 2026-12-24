"""Testing and prediction script for the trained Monster Size Tier (is_large) model."""

import argparse
import os
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from train import clean_data, load_monster_games


def evaluate_on_test_split(base_dir: str, model) -> None:
    """Reproduce the group-aware held-out test split and evaluate the saved model."""
    df = clean_data(load_monster_games(base_dir))
    feature_cols = ["type", "elements", "ailments", "weakness", "has_sub_species", "info"]
    X = df[feature_cols]
    y = df["is_large"].values
    groups = df["monster_id"].values

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    _, test_idx = next(splitter.split(X, y, groups=groups))

    X_test = X.iloc[test_idx]
    y_test = y[test_idx]

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("=== Held-Out Test Set Evaluation ===")
    print(f"Test samples: {len(X_test)} (unseen monsters)")
    print(f"Accuracy:     {accuracy_score(y_test, y_pred):.4f}")
    print(f"F1 Score:     {f1_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC:      {roc_auc_score(y_test, y_prob):.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=["Small (0)", "Large (1)"]))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


def predict_samples(model, samples: pd.DataFrame) -> None:
    """Run predictions on custom or sample monster records."""
    preds = model.predict(samples)
    probs = model.predict_proba(samples)[:, 1]
    print("\n=== Sample Predictions ===")
    for i, row in samples.reset_index(drop=True).iterrows():
        label = "Large Monster (1)" if preds[i] == 1 else "Small Monster (0)"
        print(f"[{i+1}] type={row['type']} | elements={row['elements']} -> {label} (P(Large)={probs[i]:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test and run predictions with model.joblib")
    parser.add_argument("--type", dest="m_type", default=None, help="Monster taxonomy type (e.g. 'Elder Dragon')")
    parser.add_argument("--elements", default="None", help="Semicolon-separated elements (e.g. 'Fire;Dragon')")
    parser.add_argument("--ailments", default="None", help="Semicolon-separated ailments")
    parser.add_argument("--weakness", default="None", help="Semicolon-separated weaknesses")
    parser.add_argument("--sub-species", action="store_true", help="Whether the monster is a sub-species")
    parser.add_argument("--info", default="", help="Hunter's Notes text description")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "model.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError("model.joblib not found. Run train.py first.")
    model = joblib.load(model_path)

    if args.m_type is not None:
        custom = pd.DataFrame([{
            "type": args.m_type,
            "elements": args.elements.replace("; ", ";"),
            "ailments": args.ailments.replace("; ", ";"),
            "weakness": args.weakness.replace("; ", ";"),
            "has_sub_species": int(args.sub_species),
            "info": args.info,
        }])
        predict_samples(model, custom)
    else:
        evaluate_on_test_split(base_dir, model)
        demo = pd.DataFrame([
            {
                "type": "Elder Dragon",
                "elements": "Fire",
                "ailments": "Fireblight;Blastblight",
                "weakness": "Dragon;Water",
                "has_sub_species": 0,
                "info": "An elder dragon cloaked in powder that causes massive explosions across the battlefield.",
            },
            {
                "type": "Herbivore",
                "elements": "None",
                "ailments": "None",
                "weakness": "Fire",
                "has_sub_species": 0,
                "info": "Docile pack animals that graze peacefully on grass and flee when large predators approach.",
            },
        ])
        predict_samples(model, demo)


if __name__ == "__main__":
    main()
