# Toxic Comment Classification — Machine Learning Project

End-to-end supervised learning pipeline for detecting toxic online comments using ensemble methods.

**Course:** Introduction to Machine Learning  
**Problem type:** Binary classification (`toxic` vs. non-toxic)

## Group Members

| Name | Roll No |
|------|---------|
| Muhammad Wahab | L1S23BSCS0030 |
| WALEED KHALID | L1S23BSCS0034 |
| SYED ZAIN UL ABIDEEN GILLANI | L1S23BSCS0043 |

## Project Overview

This project builds a binary classifier to flag harmful user-generated text. The pipeline covers:

1. **EDA** — data structure, quality, imbalance, correlations  
2. **Preprocessing** — TF-IDF text features, leakage prevention, scaling, train/test split  
3. **Ensemble models** — Random Forest, XGBoost, LightGBM, Voting, Stacking  
4. **Evaluation** — Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrices  
5. **Report** — automated `report.txt` generation  

### Best Model Results (Test Set)

| Model | Accuracy | F1 | ROC-AUC | F1 (Toxic) |
|-------|----------|-----|---------|------------|
| **Random Forest** | **87.24%** | **87.12%** | **74.28%** | **31.84%** |
| Voting | 84.45% | 85.45% | 73.07% | 30.67% |
| LightGBM | 81.20% | 83.50% | 72.54% | 30.16% |
| XGBoost | 83.19% | 84.48% | 70.12% | 27.57% |
| Stacking | 74.93% | 79.41% | 71.50% | 28.31% |

## Repository Structure

```
ML_project/
├── ML_Project.ipynb                          # Main Colab notebook (source code)
├── report.txt                                # Final project report
├── Expected_Outcomes_and_Metrics_Explained.txt
├── VIVA_PREPARATION_GUIDE.txt
├── Project_requirements.txt                  # Extracted assignment brief
├── Project.docx                              # Original assignment document
└── README.md
```

> **Note:** `dataset.csv` is **not** included in this repo (388 MB, exceeds GitHub's 100 MB limit). See [Dataset](#dataset) below.

## Dataset

- **File:** `dataset.csv` (place locally before running)
- **Rows:** 223,549 comments  
- **Columns:** 11 (`comment_text`, `toxic`, related toxicity labels, metadata)  
- **Target:** `toxic` (0 = non-toxic, 1 = toxic)  
- **Class distribution:** 90.43% non-toxic / 9.57% toxic  

Obtain the dataset from your course materials or [Kaggle — Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data), then place `dataset.csv` in this folder (or upload in Colab when prompted).

## Requirements

- Python 3.8+
- [Google Colab](https://colab.research.google.com) (recommended) with **T4 GPU** for XGBoost/LightGBM

### Libraries

```
pandas numpy matplotlib seaborn scikit-learn
imbalanced-learn xgboost lightgbm openpyxl
```

Install in Colab (included in notebook):

```python
!pip install -q imbalanced-learn openpyxl xgboost lightgbm
```

## How to Run

1. Open `ML_Project.ipynb` in **Google Colab**  
   `File → Upload notebook` or push to GitHub and `File → Open notebook → GitHub`
2. **Runtime → Change runtime type → T4 GPU** (recommended)
3. Run all cells in order:
   - Config → Functions → **Upload dataset** (or load from Google Drive)
   - EDA → Preprocessing → Model Training → Evaluation → Report
4. Download generated `report.txt` at the end

### Configuration (optional)

In the Config cell:

```python
TARGET_COLUMN = "toxic"
RANDOM_STATE = 42
TEST_SIZE = 0.2
```

## Key Design Decisions

- **Single target (`toxic`)** — assignment requires one classification target  
- **Sibling labels dropped** — `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate` removed to prevent data leakage  
- **TF-IDF (500 features)** — converts comment text to numeric features  
- **Class imbalance** — handled via balanced class weights  
- **Hyperparameter tuning** — `RandomizedSearchCV` with 5-fold cross-validation  

## Documentation

| File | Description |
|------|-------------|
| `report.txt` | Full project report (Introduction → Future Improvements) |
| `Expected_Outcomes_and_Metrics_Explained.txt` | Definitions + project-specific metric explanations |
| `VIVA_PREPARATION_GUIDE.txt` | Detailed viva Q&A and checklist |

## License

Academic project — University of course submission.
