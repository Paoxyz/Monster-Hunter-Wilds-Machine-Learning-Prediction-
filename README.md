# Monster Hunter Size Tier Machine Learning Prediction

A supervised Machine Learning classification project (CSE133 Final Requirement) that predicts whether a creature in the **Monster Hunter** dataset is a **Large Monster (`is_large = 1`)** or a **Small Monster (`is_large = 0`)** based on its taxonomy, combat attributes, sub-species status, and Hunter's Notes text description.

## Group Members
- Garcia, Paolo S.
- Samson, Sheikh Al-Faez
- Gula, Neithan Deniel B.
- Casiraya, Ralph Kevin A.

## Dataset
Sourced from [`Neith-non/MH-dataset`](https://github.com/Neith-non/MH-dataset) and included in both `data/` and `training_data.zip`:
- `monster_games.csv` (`868 × 12`, used for modeling)
- `monsters.csv` (`337 × 10`)
- `quests.csv` (`936 × 12`)
- `endemic_life.csv` (`135 × 4`)

### Preprocessing & Leakage Prevention
- Missing values in `elements`, `ailments`, and `weakness` filled with `"None"`; missing `info` filled with `""`.
- Taxonomy label normalization (`"Relicts"` → `"Relict"`).
- Engineered `has_sub_species` binary feature from `sub_species`.
- Semicolon-separated multi-label fields (`elements`, `ailments`, `weakness`) multi-hot encoded via `CountVectorizer`.
- `GroupShuffleSplit` (80/20 split, `random_state=42`) grouped by `monster_id` (`696` train / `172` test) so no monster leaks across splits.

![Class Distribution](plots/class_distribution.png)

## Model Architecture
Bundled as a single `scikit-learn` `Pipeline` (`model.joblib`):
- `type`: `OneHotEncoder(handle_unknown="ignore")`
- `elements`, `ailments`, `weakness`: `CountVectorizer(token_pattern=r"[^;]+", lowercase=False)`
- `has_sub_species`: passthrough numeric feature
- `info`: `TfidfVectorizer(max_features=500, stop_words="english")`
- Classifier: `LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)`

## Evaluation Results (Held-Out Unseen Monsters, n = 172)

| Metric | Value |
| :--- | :--- |
| **Accuracy** | `0.8081` (`80.81%`) |
| **F1 Score (Large)** | `0.8596` |
| **ROC-AUC** | `0.8915` |
| **Confusion Matrix** | `[[38, 10], [23, 101]]` |

![Evaluation Metrics](plots/evaluation_metrics.png)

## Repository Structure
- `train.py` — Data cleaning, group-aware split, model training, evaluation plots, and `model.joblib` export
- `test.py` — Held-out test evaluation and custom CLI predictions
- `MH_ML_Analysis.ipynb` — Executed 9-part exploratory analysis, model comparison, feature importance, and error analysis notebook
- `model.joblib` — Saved trained `scikit-learn` pipeline
- `data/` & `training_data.zip` — Raw CSV dataset files
- `plots/` — Generated EDA and evaluation charts
- `Narrative_Report.docx` & `Narrative_Report.pdf` — Full project documentation

## Usage
```bash
# Train the model and regenerate plots & model.joblib
python train.py

# Evaluate on the held-out test set and run demo predictions
python test.py

# Predict a custom monster
python test.py --type "Elder Dragon" --elements "Fire" --info "A massive elder dragon..."
```
