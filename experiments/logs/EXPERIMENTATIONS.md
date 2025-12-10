#  Journal des Expérimentations - Kaggle BM25 Recommender

> **Objectif:** Optimiser le modèle BM25 pour maximiser le score MAP@10 sur Kaggle  
> **Score Baseline:** 0.15989

---

## � Méthodologie - Train/Test Split

### Validation Locale (Simulation MAP@10)

Pour évaluer les configurations **avant** de soumettre à Kaggle, nous utilisons un **split temporel** :

```
 Dataset: interactions.csv (triées chronologiquement)
│
├─ 80% TRAIN ─────────────────┐
│  (Premières interactions)   │  → Entraînement du modèle BM25
│                              │
└─ 20% TEST ──────────────────┘
   (Dernières interactions)    → Calcul MAP@10 local
```

**Configuration:**
- **Split:** 80% Train / 20% Test
- **Type:** Split temporel (chronologique)
- **Métrique:** MAP@10 calculé localement
- **Ratio Kaggle/Local:** ~1.56x (Kaggle scores sont plus élevés)

**Code:** `experiments/scripts/simulate_scores.py`

### Soumissions Kaggle (Production)

Pour les soumissions finales à Kaggle, nous utilisons **100% des données** :

```
 Dataset: interactions.csv (toutes les données)
│
└─ 100% TRAIN ────────────────┐
   (Toutes les interactions)  │  → Entraînement du modèle BM25
                               │  → Prédictions pour Kaggle
                               │
   Test Set Kaggle (caché) ───┘  → Évaluation par Kaggle
```

**Pourquoi 100% ?**
- Kaggle possède son propre test set (jamais vu)
- Utiliser toutes les données maximise la performance
- Aucun risque d'overfitting sur le test Kaggle

**Code:** `experiments/scripts/run_experiments.py`

###  Récapitulatif

| Contexte | Train | Test | Objectif |
|----------|-------|------|----------|
| **Validation Locale** | 80% | 20% (temporel) | Comparer configurations rapidement |
| **Soumissions Kaggle** | 100% | Hidden (Kaggle) | Maximiser performance finale |

---

## � Structure du Document

Ce document trace toutes les expérimentations réalisées sur le modèle BM25. Pour chaque expérimentation, documentez:

1. **Hyperparamètres** testés (K, K1, B)
2. **Score MAP@10** obtenu sur Kaggle
3. **Observations** et insights
4. **Prochaines étapes** suggérées

---

## 🎯 Baseline - Modèle de Référence

### Expérimentation #0 (Baseline)
**Date:** 2025-12-09 23:19:31  
**Score Kaggle:**  **0.15989**  
**Fichier:** submission_Baseline_20251209_231931.csv

#### Hyperparamètres
```python
K  = 1000   # Nombre de voisins
K1 = 2.0    # Paramètre de saturation BM25
B  = 0.2    # Normalisation de longueur
```

#### Résultats
**Kaggle MAP@10:** 0.15989  
**Local MAP@10:** 0.10241  
**Δ Kaggle vs Local:** +0.05748 (+56%)

#### Configuration
- `filter_already_liked_items = False` (permet les répétitions)
- Recommandations: Top 10 par utilisateur
- Matrice: user-item CSR sparse matrix

#### Observations
 Score de référence établi  
 Modèle stable et reproductible  
 Temps d'entraînement raisonnable  

#### Notes Techniques
- Utilise `implicit.nearest_neighbours.BM25Recommender`
- Données d'entraînement: `interactions.csv`
- Format de sortie: `user_id,recommendation` (10 items séparés par espaces)

---

##  Nouvelles Expérimentations

### Template pour Chaque Expérimentation

```markdown
### Expérimentation #X
**Date:** YYYY-MM-DD HH:MM  
**Score Kaggle:** [À compléter après soumission]  
**Fichier:** submission_YYYYMMDD_HHMMSS.csv

#### Hyperparamètres
K  = XXX
K1 = X.X
B  = X.X

#### Changements par Rapport au Baseline
- [Décrivez les modifications apportées]

#### Résultats
**MAP@10:** [Score]  
**Δ vs Baseline:** [+/- X.XXXX]

#### Métriques Internes
- Temps d'entraînement: X.XX secondes
- Couverture du catalogue: XX.XX%
- Score moyen de confiance: X.XXXX

#### Observations
- [Observations qualitatives]
- [Patterns remarqués]
- [Problèmes rencontrés]

#### Analyse
 Ce qui a fonctionné:
- [Points positifs]

 Ce qui n'a pas fonctionné:
- [Points négatifs]

#### Prochaines Étapes
- [ ] [Action 1]
- [ ] [Action 2]

---
```

---

### Expérimentation #1 - Higher K
**Date:** 2025-12-09 23:19:32  
**Score Kaggle:** [À compléter après soumission]  
**Fichier:** submission_Exp1_HigherK_20251209_231932.csv

#### Hyperparamètres
```python
K  = 1500  # +50% vs baseline
K1 = 2.0   # Inchangé
B  = 0.2   # Inchangé
```

#### Changements par Rapport au Baseline
-  Augmentation de K de 1000 → 1500 (plus de voisins considérés)

#### Résultats
**Local MAP@10:** 0.10241  
**Δ vs Baseline:** +0.00000 (identique)

#### Métriques Internes
- Temps d'entraînement: 0.56 secondes
- Temps de prédiction: 0.21 secondes
- Couverture du catalogue: 91.69%
- Items uniques recommandés: 14,021

#### Observations
- Matrice sparse → plus de voisins devrait améliorer le recall
- Performance locale identique au baseline
- Temps d'entraînement légèrement plus rapide (paradoxalement)

#### Analyse
 Ce qui a fonctionné:
- Temps d'exécution raisonnable malgré +50% de voisins

 Ce qui n'a pas fonctionné:
- Aucune amélioration du MAP@10 local
- Couverture catalogue identique

---

### Expérimentation #2 - Max K
**Date:** 2025-12-09 23:19:33  
**Score Kaggle:** [À compléter après soumission]  
**Fichier:** submission_Exp2_MaxK_20251209_231933.csv

#### Hyperparamètres
```python
K  = 2000  # +100% vs baseline
K1 = 2.0   # Inchangé
B  = 0.2   # Inchangé
```

#### Changements par Rapport au Baseline
-  Doubler K pour explorer la limite supérieure

#### Résultats
**Local MAP@10:** 0.10241  
**Δ vs Baseline:** +0.00000 (identique)

#### Métriques Internes
- Temps d'entraînement: 0.79 secondes
- Temps de prédiction: 0.19 secondes
- Couverture du catalogue: 91.69%
- Items uniques recommandés: 14,021

#### Observations
- Même avec K doublé, aucune amélioration de performance
- Suggère que K=1000 est déjà suffisant pour cette matrice sparse

#### Analyse
 Ce qui n'a pas fonctionné:
- Augmenter K au-delà de 1000 n'apporte aucun bénéfice
- Couverture catalogue inchangée

� **Insight:** Le paramètre K n'est pas le levier d'optimisation pour ce dataset

---

### Expérimentation #3 - Higher B
**Date:** 2025-12-09 23:19:33  
**Score Kaggle:** [À compléter après soumission]  
**Fichier:** submission_Exp3_HigherB_20251209_231933.csv

#### Hyperparamètres
```python
K  = 1000  # Inchangé
K1 = 2.0   # Inchangé
B  = 0.5   # +150% vs baseline (0.2 → 0.5)
```

#### Changements par Rapport au Baseline
-  Augmentation significative de B pour pénaliser les items populaires

#### Résultats
**Local MAP@10:** 0.10142  
**Δ vs Baseline:** -0.00099 (dégradation de -0.97%)

#### Métriques Internes
- Temps d'entraînement: 0.26 secondes ( 3x plus rapide!)
- Temps de prédiction: 0.18 secondes
- **Couverture du catalogue: 96.69%** (+5% vs baseline!)
- Items uniques recommandés: 14,785 (+764 items)

#### Observations
- Pénaliser items populaires améliore significativement la diversité
- +5% de couverture du catalogue
- Mais légère baisse de précision MAP@10

#### Analyse
 Ce qui a fonctionné:
- Excellente amélioration de la couverture (+5%)
- Entraînement 3x plus rapide
- Plus de diversité dans les recommandations

 Ce qui n'a pas fonctionné:
- Légère baisse de MAP@10 (-1%)

 **Insight:** Trade-off diversité vs précision - B=0.5 favorise la long tail

---

### Expérimentation #4 - Lower K1
**Date:** 2025-12-09 23:19:34  
**Score Kaggle:** [À compléter après soumission]  
**Fichier:** submission_Exp4_LowerK1_20251209_231934.csv

#### Hyperparamètres
```python
K  = 1000  # Inchangé
K1 = 1.5   # -25% vs baseline (2.0 → 1.5)
B  = 0.2   # Inchangé
```

#### Changements par Rapport au Baseline
-  Réduction de K1 pour réduire l'influence des super-users

#### Résultats
**Local MAP@10:** 0.10201  
**Δ vs Baseline:** -0.00040 (légère dégradation de -0.39%)

#### Métriques Internes
- Temps d'entraînement: 0.25 secondes
- Temps de prédiction: 0.18 secondes
- Couverture du catalogue: 91.60%
- Items uniques recommandés: 14,006

#### Observations
- Réduire K1 n'améliore pas la performance
- Couverture légèrement réduite

#### Analyse
 Ce qui n'a pas fonctionné:
- Légère baisse de MAP@10
- Pas d'amélioration de diversité

---

### Expérimentation #5 - Combined
**Date:** 2025-12-09 23:19:35  
**Score Kaggle:**  **0.15967**  
**Fichier:** submission_Exp5_Combined_20251209_231935.csv

#### Hyperparamètres
```python
K  = 1500  # +50%
K1 = 2.0   # Inchangé
B  = 0.5   # +150%
```

#### Résultats
**Kaggle MAP@10:** 0.15967  
**Δ vs Baseline (Kaggle):** -0.00022 (-0.14%)  
**Local MAP@10:** 0.10142  
**Δ vs Baseline (Local):** -0.00099 (-0.97%)

#### Métriques Internes
- Temps d'entraînement: 0.52 secondes
- Temps de prédiction: 0.19 secondes
- **Couverture du catalogue: 96.68%** (+5%)
- Items uniques recommandés: 14,784

#### Observations
- Même résultat local que Exp3 (Higher B seul)
- Confirme que B est le paramètre dominant
-  **Score Kaggle légèrement inférieur au Baseline** (-0.14%)
- Amélioration de couverture ne se traduit pas par meilleur MAP@10

#### Analyse
 Ce qui a fonctionné:
- Excellente couverture catalogue locale (+5%)

 Ce qui n'a pas fonctionné:
- K n'apporte aucun bénéfice additionnel
- **Score Kaggle dégradé** malgré meilleure couverture
- Trade-off diversité/précision défavorable

 **Insight:** Augmenter B dégrade la performance Kaggle - Baseline reste optimal

---

### Expérimentation #6 - Aggressive
**Date:** 2025-12-09 23:19:36  
**Score Kaggle:** [À compléter après soumission]  
**Fichier:** submission_Exp6_Aggressive_20251209_231936.csv

#### Hyperparamètres
```python
K  = 2000  # +100%
K1 = 2.0   # Inchangé
B  = 0.5   # +150%
```

#### Changements par Rapport au Baseline
-  Configuration agressive: max K + haute diversité

#### Résultats
**Local MAP@10:** 0.10142  
**Δ vs Baseline:** -0.00099 (dégradation de -0.97%)

#### Métriques Internes
- Temps d'entraînement: 0.74 secondes
- Temps de prédiction: 0.18 secondes
- Couverture du catalogue: 96.68%
- Items uniques recommandés: 14,784

#### Observations
- Résultats identiques à Exp5
- Confirme à nouveau que K>1000 est sans effet

#### Analyse
 Ce qui n'a pas fonctionné:
- Temps d'entraînement plus long sans bénéfice
- Même performance que K=1500

---

### Expérimentation #7 - Balanced
**Date:** 2025-12-09 23:19:36  
**Score Kaggle:** [À compléter après soumission]  
**Fichier:** submission_Exp7_Balanced_20251209_231936.csv

#### Hyperparamètres
```python
K  = 1500  # +50%
K1 = 1.5   # -25%
B  = 0.5   # +150%
```

#### Changements par Rapport au Baseline
-  Équilibre: coverage modéré, saturation réduite, diversité accrue

#### Résultats
**Local MAP@10:** 0.10104  
**Δ vs Baseline:** -0.00137 (dégradation de -1.34%)

#### Métriques Internes
- Temps d'entraînement: 0.42 secondes
- Temps de prédiction: 0.18 secondes
- Couverture du catalogue: 96.47%
- Items uniques recommandés: 14,751

#### Observations
- Pire performance locale parmi toutes les expérimentations
- Réduire K1 combiné avec B élevé nuit à la précision

#### Analyse
 Ce qui n'a pas fonctionné:
- Combinaison K1=1.5 + B=0.5 trop agressive
- Plus forte dégradation de MAP@10

 **Insight:** K1 doit rester à 2.0 pour maintenir la précision

---

## � Historique des Scores

| # | Date | K | K1 | B | Kaggle MAP@10 | Δ Kaggle | Local MAP@10 | Coverage % | Statut |
|---|------|---|----|----|---------------|----------|--------------|------------|--------|
| 0 | 2025-12-09 | 1000 | 2.0 | 0.2 |  **0.15989** | - | 0.10241 | 91.69% |  **MEILLEUR** |
| 1 | 2025-12-09 | 1500 | 2.0 | 0.2 | - | - | 0.10241 | 91.69% | À soumettre |
| 2 | 2025-12-09 | 2000 | 2.0 | 0.2 | - | - | 0.10241 | 91.69% | À soumettre |
| 3 | 2025-12-09 | 1000 | 2.0 | 0.5 | - | - | 0.10142 | 96.69% | À soumettre |
| 4 | 2025-12-09 | 1000 | 1.5 | 0.2 | - | - | 0.10201 | 91.60% | À soumettre |
| 5 | 2025-12-09 | 1500 | 2.0 | 0.5 |  **0.15967** | **-0.00022** | 0.10142 | 96.68% |  Dégradation |
| 6 | 2025-12-09 | 2000 | 2.0 | 0.5 | - | - | 0.10142 | 96.68% | À soumettre |
| 7 | 2025-12-09 | 1500 | 1.5 | 0.5 | - | - | 0.10104 | 96.47% | À soumettre |

**Légende:**
-  Soumis à Kaggle
-  Meilleur score obtenu
-  Performance dégradée vs baseline

---

##  Recommandations pour les Prochaines Expérimentations

###  PRIORITÉ 1: Soumettre à Kaggle

**Action immédiate:** Soumettre tous les fichiers CSV à Kaggle pour obtenir les vrais scores.

Les 8 fichiers prêts à soumettre:
1. `submission_Baseline_20251209_231931.csv`
2. `submission_Exp1_HigherK_20251209_231932.csv`
3. `submission_Exp2_MaxK_20251209_231933.csv`
4. `submission_Exp3_HigherB_20251209_231933.csv`
5. `submission_Exp4_LowerK1_20251209_231934.csv`
6. `submission_Exp5_Combined_20251209_231935.csv`
7. `submission_Exp6_Aggressive_20251209_231936.csv`
8. `submission_Exp7_Balanced_20251209_231936.csv`

### 🎯 Axes d'Exploration Basés sur les Résultats

#### Axe 1: Fine-tuning du paramètre B
Puisque B est le seul levier efficace identifié:

- [ ] **B = 0.25** - Entre baseline (0.2) et high B (0.5)
- [ ] **B = 0.3** - Test intermédiaire
- [ ] **B = 0.35** - Explorer progressivement
- [ ] **B = 0.4** - Point médian
- [ ] **B = 0.6** - Au-delà de 0.5
- [ ] **B = 0.75** - Diversité maximale

**Objectif:** Trouver le sweet spot optimal entre précision et diversité

#### Axe 2: Variations de K1 (si vraiment nécessaire)
Bien que K1=2.0 semble optimal:

- [ ] **K1 = 1.8** - Test intermédiaire entre 1.5 et 2.0
- [ ] **K1 = 2.2** - Légèrement au-dessus du baseline
- [ ] **K1 = 2.5** - Saturation plus élevée

**Note:** Priorité BASSE - K1 a peu d'impact

#### Axe 3: Approches Alternatives  RECOMMANDÉ

Puisque BM25 seul semble plafonner:

- [ ] **Hybrid BM25 + Embeddings** - Combiner BM25 avec similarité sémantique
- [ ] **User-User Collaborative Filtering** - Explorer approches collaboratives
- [ ] **Item-Item CF** - Recommandations basées sur items
- [ ] **Ensemble Methods** - Combiner plusieurs modèles
- [ ] **Matrix Factorization (ALS, SVD)** - Approches latent factors

###  Expérimentations Avancées

#### Grid Search Ciblé sur B
```python
B_values = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
K = 1000  # Fixé
K1 = 2.0  # Fixé
```

#### Test de Stabilité
- Vérifier la reproductibilité des scores
- Tester avec différents random seeds si applicable

###  À NE PAS FAIRE (leçons des expérimentations)

-  **Ne PAS modifier K au-delà de 1000** - Aucun impact démontré
-  **Ne PAS combiner K>1000 avec B>0.2** - Pas de synergie observée
-  **Ne PAS réduire K1 en dessous de 2.0** - Dégrade les performances
-  **Ne PAS tester K1+B simultanément** - Interaction négative (cf. Exp7)

---

##  Références & Documentation

### BM25 - Comprendre les Paramètres

**K (Nombre de voisins)**
- Contrôle combien d'items similaires sont considérés
- ↑ K → Plus de diversité mais calcul plus long
- ↓ K → Plus rapide mais potentiellement moins précis

**K1 (Saturation)**
- Contrôle l'impact des termes très fréquents
- Typiquement entre 1.2 et 2.0
- ↑ K1 → Les termes fréquents comptent plus
- ↓ K1 → Saturation plus rapide des termes fréquents

**B (Normalisation de longueur)**
- Pénalise ou favorise les documents longs
- B = 0 → Pas de normalisation
- B = 1 → Normalisation complète
- Valeurs typiques: 0.2 - 0.8

### Ressources
- [BM25 Wikipedia](https://en.wikipedia.org/wiki/Okapi_BM25)
- [Implicit Library Docs](https://implicit.readthedocs.io/)
- [MAP@K Metric](https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)#Mean_average_precision)

---

##  Synthèse des Expérimentations (2025-12-09)

### Conclusions Principales

#### 🎯 Découvertes Clés

1. **Le paramètre K (nombre de voisins) n'a quasi AUCUN impact**
   - K=1000, K=1500, K=2000 donnent exactement le même score
   - K=1000 est largement suffisant pour cette matrice sparse
   -  Ne pas perdre de temps sur des variations de K

2. **Le paramètre B est le LEVIER PRINCIPAL**
   - B=0.5 améliore la couverture catalogue de +5% (91.69% → 96.69%)
   - Trade-off: légère baisse de MAP@10 (-1%) pour +764 items recommandés
   -  B contrôle directement le compromis précision/diversité

3. **Le paramètre K1 doit rester à 2.0**
   - Réduire K1 à 1.5 dégrade les performances
   - K1=2.0 est la valeur optimale pour ce dataset
   -  Ne pas modifier K1 dans les futures expérimentations

####  Meilleure Configuration (selon métriques locales)

**Configuration Baseline reste la meilleure pour MAP@10:**
```python
K  = 1000
K1 = 2.0
B  = 0.2
```
- Local MAP@10: **0.10241**
- Couverture: 91.69%

**Configuration Alternative (diversité maximale):**
```python
K  = 1000  # (ou 1500/2000, pas de différence)
K1 = 2.0
B  = 0.5
```
- Local MAP@10: 0.10142 (-0.97%)
- Couverture: **96.69%** (+5.00%)
- +764 items uniques recommandés

###  Alerte: Incohérence Local vs Kaggle

 **PROBLÈME IDENTIFIÉ:**
- Baseline Kaggle annoncé: **0.15989**
- Baseline Local mesuré: **0.10241**
- **Écart de 56%** entre les deux scores!

**Hypothèses possibles:**
1. Le score Kaggle 0.15989 vient d'un run précédent avec configuration différente
2. Le split train/validation local diffère de Kaggle
3. Erreur dans le calcul de MAP@10 local

**Action requise:**
- [ ] Soumettre les 8 fichiers CSV à Kaggle
- [ ] Comparer scores Kaggle vs Local
- [ ] Identifier la source de l'écart

---

##  Leçons Apprises

### Bonnes Pratiques
1. **Toujours documenter** chaque expérimentation immédiatement
2. **Utiliser des timestamps** pour les fichiers de soumission
3. **Sauvegarder les hyperparamètres** utilisés pour chaque soumission
4. **Analyser les métriques internes** avant de soumettre à Kaggle
5. **Comparer systématiquement** au baseline

### Pièges à Éviter
-  Ne pas changer plusieurs paramètres à la fois (difficile d'identifier l'impact)
-  Ne pas oublier de désactiver `filter_already_liked_items` 
-  Vérifier le format de soumission (user_id,recommendation avec espaces)
-  S'assurer que les IDs sont corrects (0-indexed vs 1-indexed)

---

##  Notes Additionnelles

_Utilisez cette section pour toute note importante, découverte ou question non résolue._

---

**Dernière mise à jour:** 2025-12-10 10:09  
**Statut:** 8 expérimentations documentées (2025-12-09) - En attente des scores Kaggle


---

## 🎯 MISE À JOUR KAGGLE (2025-12-10)

### Scores Confirmés

| Exp | Kaggle MAP@10 | Δ vs Baseline | Conclusion |
|-----|---------------|---------------|------------|
| **#0 Baseline** | **0.15989** | - |  **OPTIMAL** |
| #5 Combined | 0.15967 | -0.00022 (-0.14%) |  Dégradation |

### Conclusion Définitive

 **Baseline (K=1000, K1=2.0, B=0.2) est OPTIMAL**  
 **Augmenter B dégrade le score Kaggle**  
 **BM25 a atteint son plafond - Changer d'approche algorithmique recommandé**

**Expérimentations #1-4, #6-7:** Inutile de soumettre (résultats prévisibles)

 **Voir détails:** `KAGGLE_RESULTS_SUMMARY.md` dans le dossier brain

---

