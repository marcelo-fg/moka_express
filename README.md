# Moka Express: Hybrid Book Recommender

A hybrid recommendation system that predicts the next 10 books a university library user is likely to borrow, combining collaborative filtering, semantic embeddings and a learning-to-rank stacker.

Built by team **Moka Express** for the Kaggle course competition *"The Lazy Librarian. Build an AI to Do Your Job!"* (Data Science and Machine Learning course). Evaluation metric: **MAP@10**.

## Overview

The dataset contains 87,047 borrowing events from 7,838 users across a catalog of 15,291 books (mostly French-language titles). The user-item matrix is 99.93% sparse, with a strong long tail and item cold start, so no single model captures all the useful signal.

The final system follows a **generate-then-rank** design:

1. **Candidate generation**: ALS (matrix factorization) and BM25 (item-based co-occurrence) each propose candidate books per user.
2. **Feature engineering**: model scores and ranks, semantic similarity between the user profile and the candidate (multilingual MiniLM embeddings), author and subject affinity ratios, and PCA-compressed content embeddings.
3. **Re-ranking**: a `HistGradientBoostingClassifier` learns when to trust each signal and outputs the final top 10.

A small Flask web app lets you look up a user ID and browse the recommended books.

## Results

Public leaderboard MAP@10 on Kaggle, compared with the course baseline (0.15283):

| Model | MAP@10 (Kaggle) | vs. baseline |
| :--- | ---: | ---: |
| Content-based (PM-MiniLM-L12) | 0.10861 | -28.9% |
| ALS (pure collaborative filtering) | 0.15203 | -0.5% |
| BM25 (item-based CF, grid search) | 0.16018 | +4.8% |
| Stacking: BM25 + ALS | 0.16199 | +6.0% |
| **Stacking: BM25 + ALS + PM-MiniLM** | **0.16673** | **+9.1%** |

![Model progression](docs/images/model_progression.png)

The main finding: the content model is weak on its own, but adding its semantic signal to the stacker gives the largest gain, mainly on rarely borrowed books and users with short histories.

The full write-up (exploratory analysis, model details, qualitative audit of successes and failures, use of generative AI, reproducibility notes) is in [docs/REPORT.md](docs/REPORT.md).

## Architecture

```mermaid
flowchart LR
    I[interactions.csv] --> ALS[ALS<br/>matrix factorization]
    I --> BM25[BM25<br/>item-item co-occurrence]
    M[items.csv<br/>titles, subjects, authors] --> EMB[MiniLM embeddings<br/>+ PCA]
    ALS --> C[Candidate pool<br/>per user]
    BM25 --> C
    C --> F[Feature engineering<br/>scores, ranks, similarity,<br/>author/subject ratios]
    EMB --> F
    F --> GB[HistGradientBoosting<br/>re-ranker]
    GB --> S[Top-10 per user<br/>submission CSV]
    S --> W[Flask demo app]
```

## Tech stack

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?logo=flask&logoColor=white)

- **Collaborative filtering**: `implicit` (ALS, `BM25Recommender`), `scipy.sparse`
- **Content signal**: `sentence-transformers` (`paraphrase-multilingual-MiniLM-L12-v2`), PCA from scikit-learn
- **Ranking**: scikit-learn `HistGradientBoostingClassifier`
- **Data**: pandas, NumPy
- **Demo**: Flask, Jinja templates, CSS

Everything runs offline on CPU once dependencies and the embedding model are installed.

## Getting started

### Prerequisites

- Python 3.8 or later
- Internet access for the first install only (packages and the MiniLM model download)

### Install

```bash
git clone https://github.com/marcelo-fg/moka_express.git
cd moka_express
pip install -r requirements.txt
```

### Run the demo app

Predictions from the best model are already included in `submissions/submission_stacking_ultimate.csv`.

Before starting the app, point `DATA_DIR` in `frontend/app.py` to the folder containing `items.csv` (the repository's `data/` folder), since it is currently set to a local path.

```bash
cd frontend
python app.py
# then open http://127.0.0.1:5000/ and try a user ID such as 12 or 42
```

### Reproduce the predictions

```bash
python model/final_model.py
```

This generates embeddings, trains the stacker and rewrites `submissions/submission_stacking_ultimate.csv`. Expect several minutes on a laptop CPU.

## Project structure

```
moka_express/
├── model/final_model.py      # End-to-end pipeline: embeddings, candidates, stacker, predictions
├── frontend/app.py           # Flask app serving recommendations
├── templates/, static/       # HTML pages and styling for the demo
├── data/                     # items.csv, interactions.csv
├── submissions/              # Final prediction file used by the app
├── experiments/
│   ├── other models/         # ALS, BM25, PM-MiniLM and stacking variants with their submissions
│   ├── scripts/              # EDA, BM25 baseline, experiment runner, visualizations
│   ├── notebooks/            # BM25 experimentation notebook
│   └── logs/                 # Experiment logs and analysis
├── docs/
│   ├── REPORT.md             # Full project report
│   ├── images/               # EDA and results figures
│   └── ...                   # Quick start guide, Kaggle results summary, improvement plan
└── requirements.txt
```

## Team and context

Course project for the Data Science and Machine Learning course (Kaggle class competition), team **Moka Express**:

- Noah Issah
- Marcelo Gonçalves ([@marcelo-fg](https://github.com/marcelo-fg))
- Luka Mihajlovic

Marcelo's contributions visible in the repository include the BM25 hyperparameter optimization framework (`experiments/scripts/`, `experiments/notebooks/bm25_experimentation.ipynb`), the data analysis scripts, the experiment logs, and the Kaggle results and improvement-plan documentation in `docs/`.
