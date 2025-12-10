# Plan d'Amélioration - Système de Recommandation BM25

**Date:** 2025-12-10  
**Score Actuel:** 0.15989 (BM25 Baseline - OPTIMAL pour BM25 pur)  
**Objectif:** Dépasser 0.16000+ avec nouvelles approches algorithmiques

---

## Executive Summary

Le modèle BM25 baseline (K=1000, K1=2.0, B=0.2) a atteint son plafond de performance à **0.15989**. Les expérimentations ont démontré qu'aucune modification des hyperparamètres ne permet d'améliorer ce score.

**Conclusion:** Un **pivot algorithmique** est nécessaire pour progresser.

---

## Données Disponibles

### Fichiers
- `interactions.csv` - Interactions utilisateur-item (u, i, t)
- `items.csv` - Métadonnées des items (probablement: titre, auteur, genre, etc.)
- `sample_submission.csv` - Format de soumission Kaggle

### Contraintes
- Métrique: MAP@10
- Validation: 80/20 split temporel (local) + Test set Kaggle (caché)
- Données implicites (pas de ratings explicites)

---

## 7 Approches d'Amélioration Recommandées

### Approche 1: Collaborative Filtering - ALS ⭐ PRIORITÉ ÉLEVÉE

**Description:**  
Matrix Factorization via Alternating Least Squares - très efficace pour données implicites.

**Implémentation:**
```python
from implicit.als import AlternatingLeastSquares

model = AlternatingLeastSquares(
    factors=128,           # Dimensions latentes
    regularization=0.01,   # Régularisation L2
    iterations=15,         # Nombre d'itérations
    calculate_training_loss=True
)
model.fit(user_item_matrix)
```

**Avantages:**
- Capture des patterns collaboratifs que BM25 rate
- Très performant sur données implicites
- Bibliothèque `implicit` optimisée (même que BM25)
- Pas besoin de métadonnées items

**Complexité:** FAIBLE  
**Temps de développement:** 1 journée  
**Score estimé:** 0.16000 - 0.17000

**Variations à tester:**
- factors: [64, 128, 256]
- regularization: [0.001, 0.01, 0.1]
- alpha (confidence): [1, 10, 40]

---

### Approche 2: Clustering Users par Patterns d'Interaction 🎯 VOS PISTES

**Description:**  
Grouper les utilisateurs par comportements similaires, puis recommander items populaires dans leur cluster.

**Méthodologie:**
1. **Feature Engineering** pour chaque utilisateur:
   - Nombre total d'interactions
   - Diversité des items (nombre d'items uniques)
   - Patterns temporels (heures, jours de la semaine)
   - Fréquence d'interaction
   
2. **Clustering:**
   ```python
   from sklearn.cluster import KMeans, DBSCAN
   from sklearn.preprocessing import StandardScaler
   
   # Créer features utilisateurs
   user_features = create_user_features(interactions)
   
   # Normaliser
   scaler = StandardScaler()
   user_features_scaled = scaler.fit_transform(user_features)
   
   # Clustering
   kmeans = KMeans(n_clusters=10, random_state=42)
   user_clusters = kmeans.fit_predict(user_features_scaled)
   ```

3. **Recommandation:**
   - Pour chaque utilisateur, identifier son cluster
   - Recommander items populaires dans ce cluster
   - Pondérer par popularité globale pour éviter biais

**Avantages:**
- Interprétable
- Capture segmentation naturelle des utilisateurs
- Peut combiner avec BM25

**Complexité:** MOYENNE  
**Temps de développement:** 2-3 jours  
**Score estimé:** 0.16000 - 0.16500

**Clusters suggérés:**
- Heavy users vs Casual users
- Genre-specific clusters (si métadonnées disponibles)
- Temporal patterns (lecteurs réguliers vs sporadiques)

---

### Approche 3: Clustering Items par Métadonnées 🎯 VOS PISTES

**Description:**  
Grouper les items par similarité de métadonnées (genre, auteur, thèmes), puis recommander items du même cluster.

**Prérequis:** Métadonnées items disponibles dans `items.csv`

**Méthodologie:**

**Option A: Métadonnées Structurées (genre, auteur)**
```python
from sklearn.preprocessing import MultiLabelBinarizer

# Encoder genres/authors
mlb_genre = MultiLabelBinarizer()
genre_features = mlb_genre.fit_transform(items['genres'])

# Clustering
from sklearn.cluster import AgglomerativeClustering
item_clusters = AgglomerativeClustering(n_clusters=50).fit_predict(genre_features)
```

**Option B: Text Embeddings (titre, description)**
```python
from sentence_transformers import SentenceTransformer

# Générer embeddings des titres
model = SentenceTransformer('all-MiniLM-L6-v2')
title_embeddings = model.encode(items['title'].tolist())

# Clustering
from sklearn.cluster import KMeans
item_clusters = KMeans(n_clusters=100).fit_predict(title_embeddings)
```

**Recommandation:**
- User a interagi avec items du cluster X
- Recommander autres items populaires du cluster X

**Avantages:**
- Diversité contrôlée
- Découverte d'items similaires
- Évite cold start items

**Complexité:** MOYENNE  
**Temps de développement:** 2-3 jours  
**Score estimé:** 0.16200 - 0.16800

---

### Approche 4: Embeddings Sémantiques via API Externe 🌐 API

**Description:**  
Utiliser des APIs de embeddings pour capturer similarité sémantique entre items.

**APIs Recommandées:**

**Option 1: OpenAI Embeddings API** (Payant - $$$)
```python
import openai

openai.api_key = "YOUR_API_KEY"

def get_embeddings(texts):
    response = openai.Embedding.create(
        model="text-embedding-3-small",  # 1536 dimensions
        input=texts
    )
    return [item['embedding'] for item in response['data']]

# Générer embeddings pour items
item_embeddings = get_embeddings(items['title'] + " " + items['description'])
```

**Coût:** ~$0.02 / 1000 items
**Qualité:** Excellente

**Option 2: Cohere Embeddings API** (Gratuit tier disponible)
```python
import cohere

co = cohere.Client('YOUR_API_KEY')

response = co.embed(
    texts=items['title'].tolist(),
    model='embed-english-v3.0'
)
item_embeddings = response.embeddings
```

**Coût:** 1000 requêtes/mois gratuites
**Qualité:** Très bonne

**Option 3: Hugging Face Inference API** (Gratuit)
```python
import requests

API_URL = "https://api-inference.huggingface.co/pipeline/feature-extraction/sentence-transformers/all-MiniLM-L6-v2"
headers = {"Authorization": f"Bearer {API_TOKEN}"}

def get_embeddings(texts):
    response = requests.post(API_URL, headers=headers, json={"inputs": texts})
    return response.json()
```

**Coût:** Gratuit
**Qualité:** Bonne

**Recommandation:**
- Calculer similarité cosine entre items
- Recommander items similaires aux items déjà consommés
- Hybride: 70% BM25 + 30% Embeddings

**Avantages:**
- Capture sémantique (synonymes, paraphrases)
- Qualité state-of-the-art
- Pas besoin de training

**Inconvénients:**
- Coût API (si payant)
- Latence
- Nécessite connexion internet

**Complexité:** MOYENNE  
**Temps de développement:** 2-3 jours  
**Score estimé:** 0.16500 - 0.17500

---

### Approche 5: Modèle Hybride BM25 + Collaborative Filtering ⭐ TRÈS RECOMMANDÉ

**Description:**  
Combiner les forces de BM25 (content-based) et CF (collaborative patterns).

**Implémentation:**
```python
# 1. Scores BM25 (déjà optimal)
bm25_model = BM25Recommender(K=1000, K1=2.0, B=0.2)
bm25_ids, bm25_scores = bm25_model.recommend(users, ...)

# 2. Scores ALS
als_model = AlternatingLeastSquares(factors=128)
als_ids, als_scores = als_model.recommend(users, ...)

# 3. Fusion des scores
def hybrid_recommend(user, bm25_recs, als_recs, alpha=0.7):
    """
    alpha: poids de BM25
    1-alpha: poids de ALS
    """
    # Normaliser scores
    bm25_norm = normalize_scores(bm25_recs)
    als_norm = normalize_scores(als_recs)
    
    # Combiner
    all_items = set(bm25_recs.keys()) | set(als_recs.keys())
    hybrid_scores = {}
    
    for item in all_items:
        score_bm25 = bm25_norm.get(item, 0)
        score_als = als_norm.get(item, 0)
        hybrid_scores[item] = alpha * score_bm25 + (1-alpha) * score_als
    
    # Top 10
    return sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)[:10]
```

**Optimisation:**
- Grid search sur alpha: [0.5, 0.6, 0.7, 0.8, 0.9]
- Tester différentes méthodes de fusion: weighted sum, rank fusion

**Avantages:**
- Combine lexical + collaborative
- Meilleur des deux mondes
- Robustesse accrue

**Complexité:** MOYENNE  
**Temps de développement:** 2-3 jours  
**Score estimé:** 0.17000 - 0.18000 ⭐

---

### Approche 6: User-User Collaborative Filtering (KNN)

**Description:**  
Recommander items aimés par utilisateurs similaires.

**Implémentation:**
```python
from sklearn.neighbors import NearestNeighbors

# Matrice user-item (sparse)
user_item_matrix = create_sparse_matrix(interactions)

# Calculer similarité utilisateurs (cosine)
model_knn = NearestNeighbors(
    n_neighbors=20,
    metric='cosine',
    algorithm='brute'
)
model_knn.fit(user_item_matrix)

# Pour un utilisateur, trouver voisins
distances, indices = model_knn.kneighbors(
    user_item_matrix[user_id], 
    n_neighbors=20
)

# Recommander items des voisins
similar_users_items = user_item_matrix[indices].sum(axis=0)
```

**Avantages:**
- Simple et interprétable
- Capture bien les patterns collaboratifs
- Pas besoin de métadonnées

**Complexité:** FAIBLE  
**Temps de développement:** 1-2 jours  
**Score estimé:** 0.16000 - 0.16800

---

### Approche 7: Ensemble Learning 🏆 ULTIMATE

**Description:**  
Combiner plusieurs modèles pour maximiser la performance.

**Modèles à combiner:**
1. BM25 (0.15989)
2. ALS
3. User-User CF
4. Item Embeddings

**Méthodes d'Ensemble:**

**A. Rank Fusion (Borda Count)**
```python
def rank_fusion(recommendations_list):
    """
    Combine rankings from multiple models
    """
    item_scores = defaultdict(float)
    
    for recs in recommendations_list:
        for rank, item in enumerate(recs):
            # Score = position inverse
            item_scores[item] += (10 - rank)
    
    return sorted(item_scores.items(), key=lambda x: x[1], reverse=True)[:10]
```

**B. Weighted Blending**
```python
def weighted_blend(scores_dict, weights):
    """
    weights = {'bm25': 0.4, 'als': 0.3, 'knn': 0.2, 'embeddings': 0.1}
    """
    final_scores = defaultdict(float)
    
    for model, weight in weights.items():
        for item, score in scores_dict[model].items():
            final_scores[item] += weight * score
    
    return sorted(final_scores.items(), key=lambda x: x[1], reverse=True)[:10]
```

**Optimisation:**
- Cross-validation pour trouver poids optimaux
- Grid search sur combinaisons

**Avantages:**
- Performance maximale
- Robustesse (diversité des approches)
- Capture plusieurs signaux

**Complexité:** ÉLEVÉE  
**Temps de développement:** 5-7 jours  
**Score estimé:** 0.18000 - 0.20000+ 🏆

---

## Plan d'Action Recommandé

### Phase 1: Quick Wins (Semaine 1)

**Jour 1-2: ALS Baseline**
- Implémenter ALS de base
- Comparer vs BM25 (0.15989)
- **GO/NO-GO:** Si > 0.16000 → Phase 2, sinon → pivot

**Jour 3-4: User-User CF**
- Implémenter KNN collaborative
- Validation locale
- Comparer vs ALS

**Jour 5-7: Hybride BM25 + Meilleur CF**
- Combiner BM25 avec meilleur modèle de Phase 1
- Optimiser pondération
- **Soumission Kaggle**

**Objectif Phase 1:** Atteindre 0.17000+

### Phase 2: Optimisation (Semaine 2)

**Jour 8-10: Clustering**
- User clustering
- Item clustering
- Tester séparément et en hybride

**Jour 11-12: Embeddings**
- Tester API externe (Hugging Face gratuit d'abord)
- Similarité sémantique
- Hybride BM25 + Embeddings

**Jour 13-14: Fine-tuning**
- Optimiser hyperparamètres des meilleurs modèles
- Grid search approfondis

**Objectif Phase 2:** Atteindre 0.18000+

### Phase 3: Ensemble (Semaine 3)

**Jour 15-18: Ensemble Learning**
- Combiner top 3-4 modèles
- Optimiser poids
- Cross-validation intensive

**Jour 19-20: Validation & Soumission**
- Vérifications finales
- Soumissions Kaggle multiples

**Objectif Phase 3:** Maximiser score final (0.19000+?)

---

## Ressources Techniques

### Bibliothèques Python
```bash
# Déjà installé
implicit==0.7.2

# À installer
pip install scikit-learn
pip install sentence-transformers  # Pour embeddings locaux
pip install cohere  # API embeddings (optionnel)
pip install openai  # API embeddings (optionnel)
```

### APIs Externes (Embeddings)

| API | Coût | Qualité | Limite Gratuite |
|-----|------|---------|-----------------|
| Hugging Face | Gratuit | Bonne | Illimité (rate-limited) |
| Cohere | Freemium | Très bonne | 1000 req/mois |
| OpenAI | Payant | Excellente | $5 crédit initial |

**Recommandation:** Commencer avec Hugging Face (gratuit)

---

## Évaluation des Approches

| Approche | Complexité | Temps | Score Estimé | Priorité |
|----------|-----------|-------|--------------|----------|
| **ALS** | 🟢 Faible | 1j | 0.16-0.17 | ⭐⭐⭐ |
| **Hybrid BM25+ALS** | 🟡 Moyenne | 3j | 0.17-0.18 | ⭐⭐⭐⭐ |
| **User Clustering** | 🟡 Moyenne | 2-3j | 0.16-0.165 | ⭐⭐ |
| **Item Clustering** | 🟡 Moyenne | 2-3j | 0.162-0.168 | ⭐⭐⭐ |
| **Embeddings API** | 🟡 Moyenne | 2-3j | 0.165-0.175 | ⭐⭐⭐ |
| **User-User CF** | 🟢 Faible | 1-2j | 0.16-0.168 | ⭐⭐ |
| **Ensemble** | 🔴 Élevée | 5-7j | 0.18-0.20+ | ⭐⭐⭐⭐⭐ |

---

## Recommandation Finale

### Stratégie Optimale (3 semaines)

**Semaine 1: Foundation**
1. ALS baseline
2. Hybrid BM25 + ALS
3. **→ Viser 0.17000+**

**Semaine 2: Enrichment**
4. Item clustering (metadata)
5. Embeddings (API gratuite)
6. **→ Viser 0.18000+**

**Semaine 3: Excellence**
7. Ensemble top modèles
8. Fine-tuning intensif
9. **→ Viser 0.19000+ 🏆**

---

## Prochaines Étapes Immédiates

1. ✅ Valider métadonnées disponibles dans `items.csv`
2. ✅ Implémenter ALS baseline (priorité #1)
3. ✅ Validation locale avant soumission Kaggle
4. ✅ Documenter résultats dans `EXPERIMENTATIONS.md`

---

**Créé:** 2025-12-10  
**Statut:** Plan approuvé - En attente de démarrage implémentation
