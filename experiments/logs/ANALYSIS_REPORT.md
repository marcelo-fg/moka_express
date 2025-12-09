# 📊 Rapport d'Analyse Approfondie - Moka Express

**Date:** 2025-12-09  
**Dataset:** Interactions User-Item  
**Modèle Actuel:** BM25 (K=1000, K1=2.0, B=0.2, Score=0.15989)

---

## 🔍 Résumé Exécutif

### Statistiques Clés
- **87,047 interactions** sur **1.78 ans** (651 jours)
- **7,838 utilisateurs** × **15,109 items actifs**
- **Densité : 0.073%** (matrice très sparse - normal pour recommandation)
- **11.11 interactions/user** en moyenne (médiane: 6)
- **5.76 interactions/item** en moyenne (médiane: 4)

### 🎯 Insights Majeurs

#### ✅ Points Positifs
1. **Distribution équitable des items** (Gini=0.38)
   - Pas de domination excessive par quelques items
   - Top 20 items = seulement 4.2% des interactions
   
2. **Tous les utilisateurs sont actifs**
   - 100% de taux d'activité (min 3 interactions/user)
   - Bonne couverture du catalogue (98.8% des items ont des interactions)

3. **Pas de biais popularité extrême**
   - 80% des interactions nécessitent 59% du catalogue
   - Relativement bien distribué

#### ⚠️ Défis Identifiés

1. **COLD START IMPORTANT (47.7% des users ≤5 interactions)**
   - Presque la moitié des utilisateurs ont très peu d'historique
   - Le modèle aura du mal à personnaliser pour eux
   - **Solution:** Fallback sur popularité contextuelle

2. **Matrice très sparse (0.073%)**
   - Justifie K=1000 (besoin de beaucoup de voisins)
   - Limite intrinsèque du collaborative filtering pur
   - **Solution:** Tester K plus élevé ou approche hybride

3. **69% des items ont ≤5 interactions**
   - Beaucoup de "long tail" items
   - Difficile de les recommander avec précision
   - **Solution:** Content-based pour compléter

4. **Inégalité moyenne chez les users (Gini=0.53)**
   - Certains très actifs (max 385), majorité peu active
   - K1=2.0 approprié (ne pas trop saturer les actifs)

---

## 📅 Patterns Temporels

### Heures de Pointe
- **16h-18h** = 34% des interactions
- **12h-13h** = 22% des interactions
- **Creux nocturne** comme attendu

### Implications
- Potentiel pour recommandations time-aware
- Pourrait améliorer au-delà du BM25 basique

---

## 🎯 Recommandations d'Optimisation

### Séquence d'Expérimentations Prioritaires

#### 1️⃣ BASELINE (Actuelle)
```python
K=1000, K1=2.0, B=0.2
Score: 0.15989
```
**Rationnel:** Point de référence établi

---

#### 2️⃣ Augmenter K
```python
K=1500, K1=2.0, B=0.2
```
**Hypothèse:** Matrice sparse → plus de voisins = meilleur recall  
**Impact attendu:** +0.005 à +0.015 sur MAP@10  
**Priorité:** 🔥🔥🔥 HAUTE

---

#### 3️⃣ Réduire Biais Popularité
```python
K=1000, K1=2.0, B=0.5
```
**Hypothèse:** Pénaliser items populaires pour plus de diversité  
**Impact attendu:** +0.003 à +0.010 sur MAP@10  
**Priorité:** 🔥🔥 MOYENNE

---

#### 4️⃣ Combinaison Optimale
```python
K=1500, K1=2.0, B=0.5
```
**Hypothèse:** Synergie entre plus de voisins + moins de biais  
**Impact attendu:** +0.010 à +0.020 sur MAP@10  
**Priorité:** 🔥🔥🔥 HAUTE

---

#### 5️⃣ Ajuster Saturation
```python
K=1500, K1=1.5, B=0.5
```
**Hypothèse:** Moins de poids aux super-users (K1 plus bas)  
**Impact attendu:** Incertain (-0.005 à +0.010)  
**Priorité:** 🔥 BASSE (à tester après)

---

## 💡 Approches Avancées (Post-BM25)

### Option A: Hybride BM25 + Content-Based
- **Utiliser `items.csv`** pour features (titre, auteur, catégorie)
- **Recommander** via BM25 pour users with historique
- **Fallback** sur similarité contenu pour cold start

### Option B: Factorisation Matricielle (ALS/SVD)
- Peut capturer patterns latents
- Meilleur pour sparse data
- Trade-off: moins interprétable

### Option C: Ensemble
- Moyenne de plusieurs BM25 avec params différents
- Peut réduire variance, améliorer robustesse

### Option D: Post-Processing
- Re-ranking par diversité (MMR)
- Boost temporel (items récents)
- Déduplication intelligente

---

## 📊 Métriques à Suivre

Au-delà de MAP@10, tracker aussi:
- **Coverage@10:** % du catalogue recommandé
- **Diversity@10:** Variété moyenne des recs
- **Popularity Bias:** Moyenne de popularité des items recommandés
- **Cold Start Performance:** MAP@10 pour users avec ≤5 interactions

---

## ⏭️ Prochaines Étapes Immédiates

1. ✅ **Lancer Exp#1:** K=1500, K1=2.0, B=0.2 (via notebook)
2. ✅ **Documenter:** Noter le score dans EXPERIMENTATIONS.md
3. ✅ **Comparer:** ∆ vs baseline
4. ✅ **Itérer:** Selon résultats, tester Exp#3 ou #4
5. ✅ **Analyser items.csv:** Préparer content-based si needed

---

## 🎓 Leçons Apprises

- **Distribution équitable** = B=0.2 approprié (pas besoin forte pénalisation)
- **Sparse matrix** = K élevé nécessaire
- **Cold start majeur** = Approche hybride recommandée à terme
- **Users variables** = K1=2.0 bien calibré

---

**Généré par:** `experiments/scripts/quick_analysis.py`  
**Auteur:** Analyse automatique Moka Express
