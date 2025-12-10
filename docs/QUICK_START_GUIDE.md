# Quick Start Guide - Top 3 Approaches

**Objectif:** Implémenter rapidement les 3 meilleures approches pour dépasser 0.15989

---

## Approche #1: ALS (Collaborative Filtering) - PRIORITÉ 1

### Installation
```bash
# Déjà installé normalement
pip install implicit
```

### Code Complet (als_recommender.py)

```python
"""
ALS Recommender - Alternative Collaborative Filtering
"""
import pandas as pd
import numpy as np
import scipy.sparse as sparse
from implicit.als import AlternatingLeastSquares
from pathlib import Path
import time

# Configuration
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
SUBMISSIONS_DIR = PROJECT_ROOT / 'submissions'

print("=" * 70)
print("ALS RECOMMENDER - COLLABORATIVE FILTERING")
print("=" * 70)

# Charger données
print("\n[INFO] Loading data...")
interactions = pd.read_csv(DATA_DIR / 'interactions.csv')
sample_sub = pd.read_csv(DATA_DIR / 'sample_submission.csv')

n_users = interactions['u'].max() + 1
n_items = interactions['i'].max() + 1
target_users = sample_sub['user_id'].tolist()

# Créer matrice sparse
rows = interactions['u'].values
cols = interactions['i'].values
data = np.ones(len(interactions))
user_item_matrix = sparse.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))

print(f"[SUCCESS] Matrix: {user_item_matrix.shape}")

# Entraîner ALS
print("\n[INFO] Training ALS model...")
start_time = time.time()

model = AlternatingLeastSquares(
    factors=128,              # Dimensions latentes
    regularization=0.01,      # L2 regularization
    iterations=15,            # Nombre d'itérations
    calculate_training_loss=True,
    random_state=42
)

model.fit(user_item_matrix)
train_time = time.time() - start_time
print(f"[SUCCESS] Training completed in {train_time:.2f}s")

# Générer recommandations
print("\n[INFO] Generating recommendations...")
start_time = time.time()

ids, scores = model.recommend(
    target_users,
    user_item_matrix[target_users],
    N=10,
    filter_already_liked_items=False
)

pred_time = time.time() - start_time
print(f"[SUCCESS] Predictions in {pred_time:.2f}s")

# Créer soumission
timestamp = time.strftime("%Y%m%d_%H%M%S")
submission_file = SUBMISSIONS_DIR / f"submission_ALS_{timestamp}.csv"

lines = []
for i, u in enumerate(target_users):
    recs = ids[i].tolist()
    rec_str = " ".join([str(r) for r in recs])
    lines.append(f"{u},{rec_str}")

SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
with open(submission_file, 'w') as f:
    f.write("user_id,recommendation\n")
    f.write("\n".join(lines))

print(f"\n[SUCCESS] Submission saved: {submission_file}")
print(f"[INFO] Ready to upload to Kaggle!")
print("=" * 70)
```

### Exécution
```bash
cd experiments/scripts
python als_recommender.py
```

### Variations à Tester
```python
# Tester différentes configurations
configs = [
    {'factors': 64, 'reg': 0.01, 'iter': 15},
    {'factors': 128, 'reg': 0.01, 'iter': 15},
    {'factors': 256, 'reg': 0.01, 'iter': 15},
    {'factors': 128, 'reg': 0.001, 'iter': 15},
    {'factors': 128, 'reg': 0.1, 'iter': 15},
]
```

---

## Approche #2: Hybrid BM25 + ALS - PRIORITÉ 2

### Code Complet (hybrid_recommender.py)

```python
"""
Hybrid Recommender - BM25 + ALS
Combine content-based (BM25) + collaborative (ALS)
"""
import pandas as pd
import numpy as np
import scipy.sparse as sparse
from implicit.nearest_neighbours import BM25Recommender
from implicit.als import AlternatingLeastSquares
from pathlib import Path
import time

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
SUBMISSIONS_DIR = PROJECT_ROOT / 'submissions'

print("=" * 70)
print("HYBRID RECOMMENDER - BM25 + ALS")
print("=" * 70)

# Charger données
interactions = pd.read_csv(DATA_DIR / 'interactions.csv')
sample_sub = pd.read_csv(DATA_DIR / 'sample_submission.csv')

n_users = interactions['u'].max() + 1
n_items = interactions['i'].max() + 1
target_users = sample_sub['user_id'].tolist()

# Matrice
rows = interactions['u'].values
cols = interactions['i'].values
data = np.ones(len(interactions))
user_item_matrix = sparse.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))

# MODÈLE 1: BM25 (optimal)
print("\n[INFO] Training BM25...")
bm25_model = BM25Recommender(K=1000, K1=2.0, B=0.2)
bm25_model.fit(user_item_matrix)

print("[INFO] Generating BM25 recommendations...")
bm25_ids, bm25_scores = bm25_model.recommend(
    target_users,
    user_item_matrix[target_users],
    N=20,  # Top 20 pour fusion
    filter_already_liked_items=False
)

# MODÈLE 2: ALS
print("\n[INFO] Training ALS...")
als_model = AlternatingLeastSquares(
    factors=128,
    regularization=0.01,
    iterations=15,
    random_state=42
)
als_model.fit(user_item_matrix)

print("[INFO] Generating ALS recommendations...")
als_ids, als_scores = als_model.recommend(
    target_users,
    user_item_matrix[target_users],
    N=20,
    filter_already_liked_items=False
)

# FUSION DES SCORES
print("\n[INFO] Fusing recommendations...")

def normalize_scores(scores):
    """Min-max normalization"""
    min_s = scores.min()
    max_s = scores.max()
    if max_s - min_s == 0:
        return scores
    return (scores - min_s) / (max_s - min_s)

ALPHA = 0.7  # Poids BM25 (0.7 = 70% BM25, 30% ALS)

hybrid_recommendations = []

for i, user in enumerate(target_users):
    # Créer dictionnaire item -> score pour chaque modèle
    bm25_dict = {item: score for item, score in zip(bm25_ids[i], bm25_scores[i])}
    als_dict = {item: score for item, score in zip(als_ids[i], als_scores[i])}
    
    # Normaliser
    if bm25_scores[i].max() > 0:
        bm25_norm = normalize_scores(bm25_scores[i])
        bm25_dict = {item: score for item, score in zip(bm25_ids[i], bm25_norm)}
    
    if als_scores[i].max() > 0:
        als_norm = normalize_scores(als_scores[i])
        als_dict = {item: score for item, score in zip(als_ids[i], als_norm)}
    
    # Tous les items candidats
    all_items = set(bm25_dict.keys()) | set(als_dict.keys())
    
    # Score hybride
    hybrid_scores = {}
    for item in all_items:
        score_bm25 = bm25_dict.get(item, 0)
        score_als = als_dict.get(item, 0)
        hybrid_scores[item] = ALPHA * score_bm25 + (1 - ALPHA) * score_als
    
    # Top 10
    top10 = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)[:10]
    hybrid_recommendations.append([item for item, score in top10])

# Créer soumission
timestamp = time.strftime("%Y%m%d_%H%M%S")
submission_file = SUBMISSIONS_DIR / f"submission_Hybrid_BM25_ALS_alpha{ALPHA}_{timestamp}.csv"

lines = []
for user, recs in zip(target_users, hybrid_recommendations):
    rec_str = " ".join([str(r) for r in recs])
    lines.append(f"{user},{rec_str}")

with open(submission_file, 'w') as f:
    f.write("user_id,recommendation\n")
    f.write("\n".join(lines))

print(f"\n[SUCCESS] Hybrid submission saved: {submission_file}")
print(f"[INFO] Alpha (BM25 weight): {ALPHA}")
print("=" * 70)
```

### Optimisation Alpha
```python
# Tester différents poids
alphas = [0.5, 0.6, 0.7, 0.8, 0.9]

for alpha in alphas:
    # Générer soumission avec ce poids
    # Soumettre à Kaggle
    # Noter le score
```

---

## Approche #3: Item Clustering par Subjects - PRIORITÉ 3

### Code Complet (item_clustering_recommender.py)

```python
"""
Item Clustering Recommender
Cluster items by subjects/genres, recommend popular items from same cluster
"""
import pandas as pd
import numpy as np
import scipy.sparse as sparse
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.cluster import KMeans
from collections import defaultdict, Counter
from pathlib import Path
import time

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
SUBMISSIONS_DIR = PROJECT_ROOT / 'submissions'

print("=" * 70)
print("ITEM CLUSTERING RECOMMENDER - Subject-Based")
print("=" * 70)

# Charger données
print("\n[INFO] Loading data...")
interactions = pd.read_csv(DATA_DIR / 'interactions.csv')
items = pd.read_csv(DATA_DIR / 'items.csv')
sample_sub = pd.read_csv(DATA_DIR / 'sample_submission.csv')

target_users = sample_sub['user_id'].tolist()

# Parser subjects (séparés par des ';')
print("\n[INFO] Parsing subjects...")
items['subjects_list'] = items['Subjects'].fillna('').apply(
    lambda x: [s.strip() for s in x.split(';') if s.strip()]
)

# Encoder sujets en features binaires
print("[INFO] Encoding subjects...")
mlb = MultiLabelBinarizer()
subject_features = mlb.fit_transform(items['subjects_list'])
print(f"[INFO] Subject features: {subject_features.shape}")
print(f"[INFO] Unique subjects: {len(mlb.classes_)}")

# Clustering des items
print("\n[INFO] Clustering items...")
N_CLUSTERS = 50  # Ajuster selon dataset

kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
item_clusters = kmeans.fit_predict(subject_features)

items['cluster'] = item_clusters
print(f"[SUCCESS] Items clustered into {N_CLUSTERS} groups")

# Analyser distribution
cluster_counts = Counter(item_clusters)
print(f"[INFO] Cluster sizes: min={min(cluster_counts.values())}, max={max(cluster_counts.values())}, avg={np.mean(list(cluster_counts.values())):.1f}")

# Pour chaque user, identifier items consommés et leurs clusters
print("\n[INFO] Building user cluster profiles...")
user_interactions = interactions.groupby('u')['i'].apply(list).to_dict()

user_cluster_profile = defaultdict(Counter)
for user, items_u in user_interactions.items():
    for item in items_u:
        if item < len(item_clusters):
            cluster = item_clusters[item]
            user_cluster_profile[user][cluster] += 1

# Popularité items par cluster
cluster_item_popularity = defaultdict(Counter)
for _, row in interactions.iterrows():
    item = row['i']
    if item < len(item_clusters):
        cluster = item_clusters[item]
        cluster_item_popularity[cluster][item] += 1

# Générer recommandations
print("\n[INFO] Generating cluster-based recommendations...")

recommendations = []

for user in target_users:
    if user not in user_cluster_profile:
        # User sans historique: recommander items globalement populaires
        all_popular = Counter(interactions['i'])
        recs = [item for item, count in all_popular.most_common(10)]
    else:
        # Identifier top clusters de l'utilisateur
        top_clusters = user_cluster_profile[user].most_common(3)  # Top 3 clusters
        
        # Items déjà consommés (à éviter doublon si souhaité)
        consumed_items = set(user_interactions.get(user, []))
        
        # Candidats depuis clusters préférés
        candidates = Counter()
        for cluster, weight in top_clusters:
            for item, pop in cluster_item_popularity[cluster].most_common(20):
                # Option: filter already consumed
                # if item in consumed_items:
                #     continue
                candidates[item] += pop * weight
        
        # Top 10
        recs = [item for item, score in candidates.most_common(10)]
        
        # Compléter si moins de 10
        if len(recs) < 10:
            all_popular = Counter(interactions['i'])
            for item, count in all_popular.most_common(50):
                if item not in recs:
                    recs.append(item)
                if len(recs) >= 10:
                    break
    
    recommendations.append(recs[:10])

# Créer soumission
timestamp = time.strftime("%Y%m%d_%H%M%S")
submission_file = SUBMISSIONS_DIR / f"submission_ItemClustering_k{N_CLUSTERS}_{timestamp}.csv"

lines = []
for user, recs in zip(target_users, recommendations):
    rec_str = " ".join([str(r) for r in recs])
    lines.append(f"{user},{rec_str}")

with open(submission_file, 'w') as f:
    f.write("user_id,recommendation\n")
    f.write("\n".join(lines))

print(f"\n[SUCCESS] Submission saved: {submission_file}")
print(f"[INFO] Number of clusters: {N_CLUSTERS}")
print("=" * 70)
```

### Variations
```python
# Tester différents nombres de clusters
n_clusters_list = [20, 50, 100, 200]

# Tester avec TF-IDF sur subjects au lieu de one-hot
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(max_features=500)
subject_text = items['Subjects'].fillna('')
subject_features_tfidf = vectorizer.fit_transform(subject_text)
```

---

## Validation Locale

Avant de soumettre à Kaggle, tester localement:

```python
"""
Local validation script
"""
import pandas as pd
import numpy as np
import scipy.sparse as sparse
from implicit.als import AlternatingLeastSquares

# Load data
interactions = pd.read_csv('data/interactions.csv')
interactions = interactions.sort_values('t')

# 80/20 split temporal
split_idx = int(len(interactions) * 0.8)
train = interactions.iloc[:split_idx]
test = interactions.iloc[split_idx:]

# Build matrices
n_users = interactions['u'].max() + 1
n_items = interactions['i'].max() + 1

rows = train['u'].values
cols = train['i'].values
data = np.ones(len(train))
train_matrix = sparse.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))

# Ground truth
test_grouped = test.groupby('u')['i'].apply(set).to_dict()
test_users = list(test_grouped.keys())

# Train model
model = AlternatingLeastSquares(factors=128, iterations=15)
model.fit(train_matrix)

# Recommend
ids, scores = model.recommend(test_users, train_matrix[test_users], N=10)

# Calculate MAP@10
def map_at_k(recommendations, ground_truth, k=10):
    aps = []
    for i, user in enumerate(test_users):
        recs = ids[i][:k]
        actual = ground_truth[user]
        
        hits = 0
        sum_precisions = 0
        for j, item in enumerate(recs, 1):
            if item in actual:
                hits += 1
                sum_precisions += hits / j
        
        ap = sum_precisions / min(len(actual), k) if hits > 0 else 0
        aps.append(ap)
    
    return np.mean(aps)

local_map10 = map_at_k(ids, test_grouped, k=10)
print(f"Local MAP@10: {local_map10:.5f}")
print(f"Expected Kaggle (x1.56): {local_map10 * 1.56:.5f}")
```

---

## Plan d'Exécution - Semaine 1

### Jour 1
- ✅ Implémenter `als_recommender.py`
- ✅ Validation locale
- ✅ Soumettre à Kaggle
- ✅ Si score > 0.16000 → Continuer

### Jour 2-3
- ✅ Implémenter `hybrid_recommender.py`
- ✅ Tester alphas: [0.5, 0.6, 0.7, 0.8, 0.9]
- ✅ Soumettre meilleur alpha
- ✅ Si score > 0.17000 → **SUCCESS Phase 1**

### Jour 4-5
- ✅ Implémenter `item_clustering_recommender.py`
- ✅ Tester k clusters: [20, 50, 100]
- ✅ Soumettre meilleur k

---

**Commencer par ALS dès maintenant !**
