# 🧪 Journal des Expérimentations - Kaggle BM25 Recommender

> **Objectif:** Optimiser le modèle BM25 pour maximiser le score MAP@10 sur Kaggle  
> **Score Baseline:** 0.15989

---

## 📊 Structure du Document

Ce document trace toutes les expérimentations réalisées sur le modèle BM25. Pour chaque expérimentation, documentez:

1. **Hyperparamètres** testés (K, K1, B)
2. **Score MAP@10** obtenu sur Kaggle
3. **Observations** et insights
4. **Prochaines étapes** suggérées

---

## 🎯 Baseline - Modèle de Référence

### Expérimentation #0 (Baseline)
**Date:** Avant le 2025-12-09  
**Score Kaggle:** 0.15989

#### Hyperparamètres
```python
K  = 1000   # Nombre de voisins
K1 = 2.0    # Paramètre de saturation BM25
B  = 0.2    # Normalisation de longueur
```

#### Configuration
- `filter_already_liked_items = False` (permet les répétitions)
- Recommandations: Top 10 par utilisateur
- Matrice: user-item CSR sparse matrix

#### Observations
✅ Score de référence établi  
✅ Modèle stable et reproductible  
✅ Temps d'entraînement raisonnable  

#### Notes Techniques
- Utilise `implicit.nearest_neighbours.BM25Recommender`
- Données d'entraînement: `interactions.csv`
- Format de sortie: `user_id,recommendation` (10 items séparés par espaces)

---

## 🔬 Nouvelles Expérimentations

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
✅ Ce qui a fonctionné:
- [Points positifs]

❌ Ce qui n'a pas fonctionné:
- [Points négatifs]

#### Prochaines Étapes
- [ ] [Action 1]
- [ ] [Action 2]

---
```

---

## 📈 Historique des Scores

| # | Date | K | K1 | B | MAP@10 | Δ | Notes |
|---|------|---|----|----|--------|---|-------|
| 0 | Baseline | 1000 | 2.0 | 0.2 | 0.15989 | - | Score de référence |
| | | | | | | | |

---

## 💡 Idées d'Expérimentations

### Variations des Hyperparamètres

#### K (Nombre de voisins)
- [ ] **K = 500** - Moins de voisins, plus rapide
- [ ] **K = 1500** - Plus de voisins, potentiellement plus précis
- [ ] **K = 2000** - Maximum de voisins

#### K1 (Saturation BM25)
- [ ] **K1 = 1.0** - Saturation faible
- [ ] **K1 = 1.5** - Saturation moyenne-faible
- [ ] **K1 = 2.5** - Saturation élevée
- [ ] **K1 = 3.0** - Saturation très élevée

#### B (Normalisation de longueur)
- [ ] **B = 0.0** - Pas de normalisation
- [ ] **B = 0.5** - Normalisation moyenne
- [ ] **B = 0.75** - Normalisation forte
- [ ] **B = 1.0** - Normalisation maximale

### Combinaisons Prometteuses
- [ ] K=1500, K1=1.5, B=0.2 (Explorer K plus élevé avec K1 plus doux)
- [ ] K=1000, K1=2.0, B=0.0 (Baseline sans normalisation de longueur)
- [ ] K=2000, K1=2.5, B=0.3 (Aggressive: tout augmenté)

### Approches Alternatives
- [ ] **Grid Search Systématique** - Tester toutes les combinaisons
- [ ] **Analyse de sensibilité** - Varier un seul paramètre à la fois
- [ ] **Optimisation Bayésienne** - Recherche intelligente d'hyperparamètres
- [ ] **Ensemble de modèles** - Combiner plusieurs configurations

---

## 📚 Références & Documentation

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

## 🎓 Leçons Apprises

### Bonnes Pratiques
1. **Toujours documenter** chaque expérimentation immédiatement
2. **Utiliser des timestamps** pour les fichiers de soumission
3. **Sauvegarder les hyperparamètres** utilisés pour chaque soumission
4. **Analyser les métriques internes** avant de soumettre à Kaggle
5. **Comparer systématiquement** au baseline

### Pièges à Éviter
- ⚠️ Ne pas changer plusieurs paramètres à la fois (difficile d'identifier l'impact)
- ⚠️ Ne pas oublier de désactiver `filter_already_liked_items` 
- ⚠️ Vérifier le format de soumission (user_id,recommendation avec espaces)
- ⚠️ S'assurer que les IDs sont corrects (0-indexed vs 1-indexed)

---

## 📝 Notes Additionnelles

_Utilisez cette section pour toute note importante, découverte ou question non résolue._

---

**Dernière mise à jour:** 2025-12-09
