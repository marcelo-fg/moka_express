# Moka Express - BM25 Recommender System 🚀

[![Kaggle Score](https://img.shields.io/badge/Kaggle%20Score-0.15989-blue)](https://www.kaggle.com)
[![Python](https://img.shields.io/badge/Python-3.8+-green)](https://www.python.org)

Système de recommandation BM25 pour la compétition Kaggle avec architecture modulaire pour l'expérimentation et le déploiement.

## 📁 Structure du Projet

```
Moka_Express/
├── frontend/                    # 🎨 Application Frontend
│   ├── app.py                  # Application Flask/FastAPI
│   ├── static/                 # Fichiers statiques (CSS, JS)
│   └── templates/              # Templates HTML
│
├── model/                      # 🧠 Modèle de Production
│   ├── __init__.py
│   └── bm25_model.py          # Module BM25 optimisé
│
├── experiments/                # 🔬 Expérimentations & Recherche
│   ├── notebooks/             # Notebooks Jupyter
│   │   └── bm25_experimentation.ipynb
│   ├── scripts/               # Scripts d'expérimentation
│   │   └── bm25_baseline.py  # Script baseline (0.15989)
│   └── logs/                  # Documentation & Logs
│       ├── EXPERIMENTATIONS.md
│       └── README_EXPERIMENTATION.md
│
├── submissions/               # 📤 Soumissions Kaggle
│   └── submission_*.csv       # Fichiers CSV générés
│
├── data/                      # 📊 Données
│   ├── interactions.csv       # Interactions user-item
│   ├── items.csv             # Métadonnées des items
│   └── sample_submission.csv # Format de soumission
│
└── README.md                  # 📖 Ce fichier

```

## 🚀 Démarrage Rapide

### 1. Installation

```bash
# Cloner le repository
git clone <your-repo-url>
cd Moka_Express

# Installer les dépendances
pip install pandas numpy scipy implicit matplotlib seaborn jupyter flask
```

### 2. Placer les Données

Placez vos fichiers de données dans le dossier `data/`:
- `interactions.csv` - Interactions utilisateur-item
- `items.csv` - Métadonnées des items
- `sample_submission.csv` - Format de soumission Kaggle

### 3. Lancer une Expérimentation

```bash
# Ouvrir le notebook d'expérimentation
jupyter notebook experiments/notebooks/bm25_experimentation.ipynb
```

### 4. Utiliser le Modèle en Production

```python
from model import create_default_model

# Créer et charger le modèle
model = create_default_model()

# Générer des recommandations
user_ids = [0, 1, 2]
item_ids, scores = model.recommend(user_ids, N=10)
```

### 5. Lancer le Frontend

```bash
cd frontend
python app.py
```

## 🎯 Workflow de Travail

### Pour les Expérimentations

1. **Ouvrir le notebook** : `experiments/notebooks/bm25_experimentation.ipynb`
2. **Modifier les hyperparamètres** dans la section "🔬 ZONE D'EXPÉRIMENTATION"
3. **Exécuter les cellules** pour entraîner et évaluer
4. **Soumettre à Kaggle** : Le fichier CSV est généré dans `submissions/`
5. **Documenter les résultats** dans `experiments/logs/EXPERIMENTATIONS.md`

### Pour le Développement Frontend

1. **Importer le modèle** : `from model import BM25RecommenderModel`
2. **Charger et entraîner** : Le modèle se charge automatiquement depuis `data/`
3. **Générer des recommandations** avec la méthode `recommend()`
4. **Intégrer dans l'API** Flask/FastAPI

## 📊 Score Baseline

**Score Actuel** : 0.15989 (MAP@10)

**Hyperparamètres Optimisés** :
- `K = 1000` - Nombre de voisins
- `K1 = 2.0` - Saturation BM25
- `B = 0.2` - Normalisation de longueur

## 🔬 Expérimentations

Consultez `experiments/logs/EXPERIMENTATIONS.md` pour :
- Historique complet des expérimentations
- Résultats et métriques
- Idées de nouvelles expérimentations
- Leçons apprises

Guide complet : `experiments/logs/README_EXPERIMENTATION.md`

## 📦 Dépendances

```
pandas>=1.3.0
numpy>=1.20.0
scipy>=1.7.0
implicit>=0.5.0
matplotlib>=3.4.0
seaborn>=0.11.0
jupyter>=1.0.0
flask>=2.0.0  # ou fastapi
```

## 🤝 Contribution

### Structure des Commits

- `feat:` Nouvelle fonctionnalité
- `exp:` Nouvelle expérimentation
- `fix:` Correction de bug
- `docs:` Documentation
- `refactor:` Refactoring

### Branches

- `main` - Production
- `experiments/*` - Expérimentations
- `feature/*` - Nouvelles fonctionnalités

## 📈 Objectifs

| Objectif | Score MAP@10 | Statut |
|----------|--------------|--------|
| Baseline | 0.15989 | ✅ Atteint |
| Bronze | 0.16500 | 🎯 En cours |
| Argent | 0.17000 | 🥈 Objectif |
| Or | 0.18000+ | 🥇 Challenge |

## 📝 Notes Importantes

### Fichiers à Ne Pas Modifier

- `experiments/scripts/bm25_baseline.py` - Script de référence
- `data/*` - Données brutes originales

### Fichiers Générés Automatiquement

- `submissions/submission_*.csv` - Soumissions Kaggle (horodatées)
- `experiments/logs/experimentations_log.txt` - Log automatique

### .gitignore Recommandé

```gitignore
# Données
data/*.csv

# Soumissions
submissions/*.csv

# Notebooks
experiments/notebooks/.ipynb_checkpoints/

# Python
__pycache__/
*.pyc
*.pyo

# OS
.DS_Store
```

## 🆘 Support

- **Documentation** : `experiments/logs/README_EXPERIMENTATION.md`
- **Expérimentations** : `experiments/logs/EXPERIMENTATIONS.md`
- **Code du modèle** : `model/bm25_model.py`

## 📄 License

[Votre License]

---

**Dernière mise à jour** : 2025-12-09  
**Meilleur score** : 0.15989 (MAP@10)
