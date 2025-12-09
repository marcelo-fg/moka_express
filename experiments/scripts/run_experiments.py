"""
Script d'Expérimentation Automatisé - BM25 Hyperparameter Tuning

Ce script teste automatiquement plusieurs configurations d'hyperparamètres
et génère des soumissions pour chacune.
"""

import pandas as pd
import numpy as np
import scipy.sparse as sparse
from implicit.nearest_neighbours import BM25Recommender
from pathlib import Path
import time
from datetime import datetime

# Configuration
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
SUBMISSIONS_DIR = PROJECT_ROOT / 'submissions'
LOGS_DIR = PROJECT_ROOT / 'experiments' / 'logs'

# Charger les données une seule fois
print("="*70)
print("BM25 AUTOMATED HYPERPARAMETER EXPERIMENTATION")
print("="*70)

print("\n[INFO] Loading data...")
interactions = pd.read_csv(DATA_DIR / 'interactions.csv')
sample_sub = pd.read_csv(DATA_DIR / 'sample_submission.csv')

n_users = interactions['u'].max() + 1
n_items = interactions['i'].max() + 1
target_users = sample_sub['user_id'].tolist()

print(f"[SUCCESS] Data loaded: {len(interactions):,} interactions")
print(f"          Users: {n_users:,}, Items: {n_items:,}")
print(f"          Prediction targets: {len(target_users)} users")

# Créer matrice sparse
print("\n[INFO] Building sparse matrix...")
rows = interactions['u'].values
cols = interactions['i'].values
data = np.ones(len(interactions))
train_csr = sparse.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))
print(f"[SUCCESS] Matrix created: {train_csr.shape}")

# Configurations à tester (basées sur l'analyse des données)
EXPERIMENTS = [
    {
        'name': 'Baseline',
        'params': {'K': 1000, 'K1': 2.0, 'B': 0.2},
        'expected_score': 0.15989,
        'hypothesis': 'Configuration de référence'
    },
    {
        'name': 'Exp1_HigherK',
        'params': {'K': 1500, 'K1': 2.0, 'B': 0.2},
        'expected_score': None,
        'hypothesis': 'Matrice sparse -> plus de voisins = meilleur recall'
    },
    {
        'name': 'Exp2_MaxK',
        'params': {'K': 2000, 'K1': 2.0, 'B': 0.2},
        'expected_score': None,
        'hypothesis': 'Explorer limite supérieure de K'
    },
    {
        'name': 'Exp3_HigherB',
        'params': {'K': 1000, 'K1': 2.0, 'B': 0.5},
        'expected_score': None,
        'hypothesis': 'Pénaliser items populaires pour plus de diversité'
    },
    {
        'name': 'Exp4_LowerK1',
        'params': {'K': 1000, 'K1': 1.5, 'B': 0.2},
        'expected_score': None,
        'hypothesis': 'Réduire influence des super-users'
    },
    {
        'name': 'Exp5_Combined',
        'params': {'K': 1500, 'K1': 2.0, 'B': 0.5},
        'expected_score': None,
        'hypothesis': 'Combinaison: plus de voisins + moins de biais popularité'
    },
    {
        'name': 'Exp6_Aggressive',
        'params': {'K': 2000, 'K1': 2.0, 'B': 0.5},
        'expected_score': None,
        'hypothesis': 'Configuration agressive: max coverage + diversité'
    },
    {
        'name': 'Exp7_Balanced',
        'params': {'K': 1500, 'K1': 1.5, 'B': 0.5},
        'expected_score': None,
        'hypothesis': 'Équilibre: coverage modéré, saturation réduite, diversité accrue'
    }
]

# Résultats
results = []

print("\n" + "="*70)
print("RUNNING EXPERIMENTS")
print("="*70)

for i, exp in enumerate(EXPERIMENTS, 1):
    print(f"\n[{i}/{len(EXPERIMENTS)}] {exp['name']}")
    print(f"Parameters: K={exp['params']['K']}, K1={exp['params']['K1']}, B={exp['params']['B']}")
    print(f"Hypothesis: {exp['hypothesis']}")
    
    # Entraîner le modèle
    start_time = time.time()
    model = BM25Recommender(
        K=exp['params']['K'],
        K1=exp['params']['K1'],
        B=exp['params']['B']
    )
    model.fit(train_csr)
    train_time = time.time() - start_time
    print(f"[INFO] Training time: {train_time:.2f}s")
    
    # Générer prédictions
    start_time = time.time()
    ids, scores = model.recommend(
        target_users,
        train_csr[target_users],
        N=10,
        filter_already_liked_items=False
    )
    pred_time = time.time() - start_time
    print(f"[INFO] Prediction time: {pred_time:.2f}s")
    
    # Créer fichier de soumission
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    submission_file = SUBMISSIONS_DIR / f"submission_{exp['name']}_{timestamp}.csv"
    
    lines = []
    for j, u in enumerate(target_users):
        recs = ids[j].tolist()
        rec_str = " ".join([str(r) for r in recs])
        lines.append(f"{u},{rec_str}")
    
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    with open(submission_file, 'w') as f:
        f.write("user_id,recommendation\n")
        f.write("\n".join(lines))
    
    print(f"[SUCCESS] Submission saved: {submission_file.name}")
    
    # Statistiques
    avg_score = np.mean([scores[j].mean() for j in range(len(scores))])
    unique_items = len(set([item for rec in ids for item in rec]))
    coverage = (unique_items / n_items) * 100
    
    print(f"[INFO] Avg confidence score: {avg_score:.4f}")
    print(f"[INFO] Catalog coverage: {coverage:.2f}% ({unique_items}/{n_items} items)")
    
    # Enregistrer résultats
    results.append({
        'name': exp['name'],
        'K': exp['params']['K'],
        'K1': exp['params']['K1'],
        'B': exp['params']['B'],
        'train_time': train_time,
        'pred_time': pred_time,
        'avg_score': avg_score,
        'coverage_pct': coverage,
        'unique_items': unique_items,
        'submission_file': submission_file.name,
        'hypothesis': exp['hypothesis'],
        'expected_baseline': exp.get('expected_score')
    })

# Résumé final
print("\n" + "="*70)
print("EXPERIMENTATION SUMMARY")
print("="*70)

results_df = pd.DataFrame(results)

print("\nResults Table:")
print(results_df[['name', 'K', 'K1', 'B', 'avg_score', 'coverage_pct']].to_string(index=False))

# Sauvegarder résumé
summary_file = LOGS_DIR / f'experiment_summary_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
LOGS_DIR.mkdir(parents=True, exist_ok=True)
results_df.to_csv(summary_file, index=False)
print(f"\n[SUCCESS] Summary saved to: {summary_file}")

# Recommandations
print("\n" + "="*70)
print("NEXT STEPS")
print("="*70)
print("\n1. Upload each submission file to Kaggle")
print("2. Note the MAP@10 score for each experiment")
print("3. Update experiments/logs/EXPERIMENTATIONS.md with results")
print("4. Identify best configuration")
print("\nSubmission files are in: submissions/")
print("\nTo test a specific configuration interactively:")
print("  jupyter notebook experiments/notebooks/bm25_experimentation.ipynb")
print()
