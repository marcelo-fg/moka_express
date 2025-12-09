"""
MAP@10 Score Simulator - Local Validation System

Ce script permet de simuler le score MAP@10 localement sans avoir besoin
de soumettre à Kaggle. Utilise une validation croisée temporelle.
"""

import pandas as pd
import numpy as np
import scipy.sparse as sparse
from implicit.nearest_neighbours import BM25Recommender
from pathlib import Path
from datetime import datetime
import time

# Configuration
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / 'data'

print("="*70)
print("MAP@10 LOCAL SIMULATOR - Cross-Validation")
print("="*70)

# Charger les données
print("\n[INFO] Loading interactions...")
interactions = pd.read_csv(DATA_DIR / 'interactions.csv')
interactions['datetime'] = pd.to_datetime(interactions['t'], unit='s')
interactions = interactions.sort_values('datetime')

print(f"[INFO] Total interactions: {len(interactions):,}")
print(f"[INFO] Date range: {interactions['datetime'].min()} to {interactions['datetime'].max()}")

# Split temporel: 80% train, 20% validation
split_idx = int(len(interactions) * 0.8)
train_interactions = interactions.iloc[:split_idx]
val_interactions = interactions.iloc[split_idx:]

print(f"\n[INFO] Train set: {len(train_interactions):,} interactions")
print(f"[INFO] Validation set: {len(val_interactions):,} interactions")

# Préparer matrices
n_users = interactions['u'].max() + 1
n_items = interactions['i'].max() + 1

# Matrice d'entraînement
rows_train = train_interactions['u'].values
cols_train = train_interactions['i'].values
data_train = np.ones(len(train_interactions))
train_csr = sparse.csr_matrix((data_train, (rows_train, cols_train)), shape=(n_users, n_items))

# Ground truth pour validation
val_grouped = val_interactions.groupby('u')['i'].apply(list).to_dict()
val_users = list(val_grouped.keys())

print(f"\n[INFO] Validation users: {len(val_users)}")


def calculate_map_at_k(recommendations, ground_truth, k=10):
    """
    Calcule le Mean Average Precision @ K.
    
    Args:
        recommendations: dict {user_id: [list of recommended items]}
        ground_truth: dict {user_id: [list of actual items]}
        k: nombre de recommandations à considérer
    
    Returns:
        float: MAP@K score
    """
    aps = []
    
    for user_id in ground_truth:
        if user_id not in recommendations:
            continue
            
        recommended = recommendations[user_id][:k]
        actual = set(ground_truth[user_id])
        
        if len(actual) == 0:
            continue
        
        # Calculer AP pour cet utilisateur
        hits = 0
        sum_precisions = 0
        
        for i, item in enumerate(recommended, 1):
            if item in actual:
                hits += 1
                precision_at_i = hits / i
                sum_precisions += precision_at_i
        
        if hits > 0:
            ap = sum_precisions / min(len(actual), k)
        else:
            ap = 0
        
        aps.append(ap)
    
    return np.mean(aps) if aps else 0.0


def evaluate_config(K, K1, B, train_matrix, val_users, val_ground_truth):
    """
    Évalue une configuration et retourne le MAP@10.
    """
    # Entraîner modèle
    model = BM25Recommender(K=K, K1=K1, B=B)
    model.fit(train_matrix)
    
    # Générer recommandations pour les utilisateurs de validation
    ids, scores = model.recommend(
        val_users,
        train_matrix[val_users],
        N=10,
        filter_already_liked_items=False
    )
    
    # Convertir en dictionnaire
    recommendations = {}
    for i, user_id in enumerate(val_users):
        recommendations[user_id] = ids[i].tolist()
    
    # Calculer MAP@10
    map_score = calculate_map_at_k(recommendations, val_ground_truth, k=10)
    
    return map_score


# Tester les configurations
print("\n" + "="*70)
print("TESTING CONFIGURATIONS")
print("="*70)

configs = [
    {'name': 'Baseline', 'K': 1000, 'K1': 2.0, 'B': 0.2},
    {'name': 'Exp1_HigherK', 'K': 1500, 'K1': 2.0, 'B': 0.2},
    {'name': 'Exp2_MaxK', 'K': 2000, 'K1': 2.0, 'B': 0.2},
    {'name': 'Exp3_HigherB', 'K': 1000, 'K1': 2.0, 'B': 0.5},
    {'name': 'Exp4_LowerK1', 'K': 1000, 'K1': 1.5, 'B': 0.2},
    {'name': 'Exp5_Combined', 'K': 1500, 'K1': 2.0, 'B': 0.5},
    {'name': 'Exp6_Aggressive', 'K': 2000, 'K1': 2.0, 'B': 0.5},
    {'name': 'Exp7_Balanced', 'K': 1500, 'K1': 1.5, 'B': 0.5},
    # Nouvelles configs à tester
    {'name': 'Exp8_B025', 'K': 1000, 'K1': 2.0, 'B': 0.25},
    {'name': 'Exp9_B030', 'K': 1000, 'K1': 2.0, 'B': 0.3},
    {'name': 'Exp10_B035', 'K': 1000, 'K1': 2.0, 'B': 0.35},
    {'name': 'Exp11_K1_18', 'K': 1000, 'K1': 1.8, 'B': 0.2},
    {'name': 'Exp12_K1_25', 'K': 1000, 'K1': 2.5, 'B': 0.2},
]

results = []

for config in configs:
    print(f"\n[{config['name']}] K={config['K']}, K1={config['K1']}, B={config['B']}")
    
    start_time = time.time()
    map_score = evaluate_config(
        config['K'], config['K1'], config['B'],
        train_csr, val_users, val_grouped
    )
    elapsed = time.time() - start_time
    
    print(f"  Local MAP@10: {map_score:.5f} (computed in {elapsed:.2f}s)")
    
    results.append({
        'name': config['name'],
        'K': config['K'],
        'K1': config['K1'],
        'B': config['B'],
        'local_map10': map_score,
        'time': elapsed
    })


# Résumé
print("\n" + "="*70)
print("RESULTS SUMMARY")
print("="*70)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('local_map10', ascending=False)

print("\nRanked by Local MAP@10:")
print(results_df[['name', 'K', 'K1', 'B', 'local_map10']].to_string(index=False))

# Sauvegarder
output_file = PROJECT_ROOT / 'experiments' / 'logs' / f'local_validation_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
results_df.to_csv(output_file, index=False)
print(f"\n[SUCCESS] Results saved to: {output_file}")

# Top 3 recommendations
print("\n" + "="*70)
print("TOP 3 CONFIGURATIONS TO TEST ON KAGGLE")
print("="*70)

top3 = results_df.head(3)
for idx, row in top3.iterrows():
    print(f"\n{row['name']}")
    print(f"  K={row['K']}, K1={row['K1']}, B={row['B']}")
    print(f"  Estimated MAP@10: {row['local_map10']:.5f}")

print("\n[INFO] Note: Local scores may differ from Kaggle due to different test sets")
print("[INFO] Use this to compare relative performance between configs")
