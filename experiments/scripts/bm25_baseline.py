"""
BM25 Baseline Model - Reference Script
Score: 0.15989 sur Kaggle

Ce script contient le modèle de base optimisé qui a permis d'obtenir
le score de 0.15989. Utilisez le notebook bm25_experimentation.ipynb
pour vos expérimentations.

Ce fichier sert de référence et ne doit PAS être modifié.
"""

import pandas as pd
import numpy as np
import scipy.sparse as sparse
from implicit.nearest_neighbours import BM25Recommender
import os

# --- CONFIGURATION (OPTIMIZED) ---
# Le script est maintenant dans experiments/scripts/, donc ../../data/ pour accéder aux données
import pathlib
SCRIPT_DIR = pathlib.Path(__file__).parent
DATA_DIR = SCRIPT_DIR.parent.parent / 'data'
SUBMISSIONS_DIR = SCRIPT_DIR.parent.parent / 'submissions'

INTERACTIONS_FILE = DATA_DIR / 'interactions.csv'
ITEMS_FILE = DATA_DIR / 'items.csv'
SAMPLE_SUB_FILE = DATA_DIR / 'sample_submission.csv'
OUTPUT_FILE = SUBMISSIONS_DIR / 'submission_baseline_repro.csv'

def run_optimized_model():
    """
    Exécute le modèle BM25 baseline avec les hyperparamètres optimisés.
    
    Hyperparamètres:
        K = 1000   - Nombre de voisins
        K1 = 2.0   - Saturation BM25
        B = 0.2    - Normalisation de longueur
    
    Résultat attendu: MAP@10 = 0.15989
    """
    print(f"Loading data from {DATA_DIR}...")
    
    # 1. Load Data
    if not INTERACTIONS_FILE.exists():
        print(f"[ERROR] {INTERACTIONS_FILE} not found!")
        return

    interactions = pd.read_csv(str(INTERACTIONS_FILE))
    n_users = interactions['u'].max() + 1
    n_items = interactions['i'].max() + 1
    
    print(f"Users: {n_users}, Items: {n_items}")
    
    rows = interactions['u'].values
    cols = interactions['i'].values
    data = np.ones(len(interactions))
    train_csr = sparse.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))
    
    # 2. Configure Model (THE OPTIMIZED PARAMS)
    # Found via Grid Search to maximize MAP@10
    K_OPT = 1000       # More neighbors
    K1_OPT = 2.0       # Higher saturation
    B_OPT = 0.2        # Lower length penalization
    
    print(f"Training Optimized ItemKNN (K={K_OPT}, B={B_OPT}, K1={K1_OPT})...")
    model = BM25Recommender(K=K_OPT, K1=K1_OPT, B=B_OPT)
    model.fit(train_csr)
    
    # 3. Generate Predictions
    print("Generating predictions...")
    sample_sub = pd.read_csv(str(SAMPLE_SUB_FILE))
    target_users = sample_sub['user_id'].tolist()
    
    # CRITICAL: Repeats allowed
    ids, scores = model.recommend(
        target_users, 
        train_csr[target_users], 
        N=10, 
        filter_already_liked_items=False
    )
    
    # 4. Save Submission
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, u in enumerate(target_users):
        recs = ids[i].tolist()
        rec_str = " ".join([str(r) for r in recs])
        lines.append(f"{u},{rec_str}")
        
    with open(str(OUTPUT_FILE), 'w') as f:
        f.write("user_id,recommendation\n")
        f.write("\n".join(lines))
        
    print(f"[SUCCESS] Baseline submission saved to {OUTPUT_FILE}")
    print(f"[INFO] Expected Score: MAP@10 = 0.15989")

if __name__ == "__main__":
    run_optimized_model()
