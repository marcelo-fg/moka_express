"""
Analyse Rapide des Données - Version Simplifiée
Sans dépendances externes (matplotlib, seaborn)
"""

import csv
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

# Configuration
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / 'data'

print("="*70)
print(" ANALYSE APPROFONDIE DES DONNÉES - MOKA EXPRESS")
print("="*70)

# ==================== CHARGEMENT ====================
print("\n Chargement des données...")

interactions = []
with open(DATA_DIR / 'interactions.csv', 'r') as f:
 reader = csv.DictReader(f)
 for row in reader:
 interactions.append({
 'u': int(row['u']),
 'i': int(row['i']),
 't': float(row['t'])
 })

print(f" {len(interactions):,} interactions chargées")

# ==================== STATISTIQUES GLOBALES ====================
print("\n" + "="*70)
print(" STATISTIQUES GLOBALES")
print("="*70)

users = [x['u'] for x in interactions]
items = [x['i'] for x in interactions]
timestamps = [x['t'] for x in interactions]

n_users_max = max(users) + 1
n_items_max = max(items) + 1
unique_users = len(set(users))
unique_items = len(set(items))
n_interactions = len(interactions)

print(f"\n UTILISATEURS:")
print(f" Range d'IDs: 0 → {n_users_max-1:,}")
print(f" Utilisateurs actifs: {unique_users:,}")
print(f" Taux d'activité: {(unique_users/n_users_max*100):.2f}%")

print(f"\n ITEMS:")
print(f" Range d'IDs: 0 → {n_items_max-1:,}")
print(f" Items avec interactions: {unique_items:,}")
print(f" Taux de couverture: {(unique_items/n_items_max*100):.2f}%")

print(f"\n INTERACTIONS:")
print(f" Nombre total: {n_interactions:,}")
print(f" Densité de matrice: {(n_interactions/(n_users_max*n_items_max)*100):.6f}%")
print(f" Interactions/user: {n_interactions/unique_users:.2f}")
print(f" Interactions/item: {n_interactions/unique_items:.2f}")

# ==================== ANALYSE TEMPORELLE ====================
print("\n" + "="*70)
print(" ANALYSE TEMPORELLE")
print("="*70)

dates = [datetime.fromtimestamp(t) for t in timestamps]
min_date = min(dates)
max_date = max(dates)
duration_days = (max_date - min_date).days

print(f"\n Période:")
print(f" Début: {min_date.strftime('%Y-%m-%d %H:%M:%S')}")
print(f" Fin: {max_date.strftime('%Y-%m-%d %H:%M:%S')}")
print(f" Durée: {duration_days} jours ({duration_days/365.25:.2f} ans)")

# Distribution par heure
hours = [d.hour for d in dates]
hour_counts = Counter(hours)
print(f"\n⏰ Distribution horaire (top 5):")
for hour, count in sorted(hour_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
 print(f" {hour:02d}h: {count:,} interactions ({count/n_interactions*100:.2f}%)")

# ==================== DISTRIBUTION DES INTERACTIONS ====================
print("\n" + "="*70)
print(" DISTRIBUTION DES INTERACTIONS")
print("="*70)

# Compter interactions par user
user_counts = Counter(users)
user_interaction_counts = list(user_counts.values())
user_interaction_counts.sort()

print(f"\n PAR UTILISATEUR:")
print(f" Moyenne: {sum(user_interaction_counts)/len(user_interaction_counts):.2f}")
print(f" Médiane: {user_interaction_counts[len(user_interaction_counts)//2]:.0f}")
print(f" Min: {min(user_interaction_counts)}")
print(f" Max: {max(user_interaction_counts)}")

# Percentiles
def percentile(data, p):
 index = int(len(data) * p)
 return data[min(index, len(data)-1)]

print(f"\n Percentiles:")
for p in [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]:
 val = percentile(user_interaction_counts, p)
 print(f" {p*100:5.1f}%: {val:6.0f} interactions")

# Compter interactions par item
item_counts = Counter(items)
item_interaction_counts = list(item_counts.values())
item_interaction_counts.sort()

print(f"\n PAR ITEM:")
print(f" Moyenne: {sum(item_interaction_counts)/len(item_interaction_counts):.2f}")
print(f" Médiane: {item_interaction_counts[len(item_interaction_counts)//2]:.0f}")
print(f" Min: {min(item_interaction_counts)}")
print(f" Max: {max(item_interaction_counts)}")

print(f"\n Percentiles:")
for p in [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]:
 val = percentile(item_interaction_counts, p)
 print(f" {p*100:5.1f}%: {val:6.0f} interactions")

# ==================== ANALYSE DE POPULARITÉ ====================
print("\n" + "="*70)
print(" ANALYSE DE POPULARITÉ")
print("="*70)

top_items = item_counts.most_common(20)
print(f"\n Top 20 items les plus populaires:")
for idx, (item_id, count) in enumerate(top_items, 1):
 pct = (count / n_interactions) * 100
 bar = "█" * int(pct * 2)
 print(f" #{idx:2d}. Item {item_id:6d}: {count:6,} ({pct:5.2f}%) {bar}")

# Concentration
print(f"\n Concentration (Principe de Pareto):")
sorted_item_counts = sorted(item_counts.values(), reverse=True)
cumsum = 0
for threshold in [20, 50, 80]:
 target = n_interactions * threshold / 100
 for i, count in enumerate(sorted_item_counts):
 cumsum += count
 if cumsum >= target:
 n_items_needed = i + 1
 pct_items = n_items_needed / unique_items * 100
 print(f" {threshold:2d}% des interactions → {n_items_needed:,} items ({pct_items:.1f}% du catalogue)")
 cumsum = 0 # Reset for next threshold
 break

# Top 20 représente combien ?
top20_sum = sum(count for _, count in top_items)
top20_pct = (top20_sum / n_interactions) * 100
print(f"\n Les 20 items les plus populaires = {top20_pct:.1f}% de TOUTES les interactions")

# ==================== COLD START ====================
print("\n" + "="*70)
print("️ ANALYSE COLD START")
print("="*70)

single_int_users = sum(1 for c in user_counts.values() if c == 1)
single_int_items = sum(1 for c in item_counts.values() if c == 1)

print(f"\n Utilisateurs:")
print(f" 1 seule interaction: {single_int_users:,} ({single_int_users/unique_users*100:.1f}%)")

low_counts = [2, 5, 10]
for threshold in low_counts:
 count = sum(1 for c in user_counts.values() if c <= threshold)
 print(f" ≤{threshold:2d} interactions: {count:,} ({count/unique_users*100:.1f}%)")

print(f"\n Items:")
print(f" 1 seule interaction: {single_int_items:,} ({single_int_items/unique_items*100:.1f}%)")

for threshold in low_counts:
 count = sum(1 for c in item_counts.values() if c <= threshold)
 print(f" ≤{threshold:2d} interactions: {count:,} ({count/unique_items*100:.1f}%)")

# ==================== COEFFICIENT DE GINI ====================
print("\n" + "="*70)
print(" INÉGALITÉ DE DISTRIBUTION (Coefficient de Gini)")
print("="*70)

def gini_coefficient(data):
 sorted_data = sorted(data)
 n = len(sorted_data)
 cumsum = sum(sorted_data)
 index_sum = sum((i+1) * val for i, val in enumerate(sorted_data))
 return (2 * index_sum) / (n * cumsum) - (n + 1) / n

gini_items = gini_coefficient(list(item_counts.values()))
gini_users = gini_coefficient(list(user_counts.values()))

print(f"\n Coefficient de Gini (0=égalité parfaite, 1=inégalité maximale):")
print(f" Items: {gini_items:.4f}", end="")
if gini_items > 0.7:
 print(" ️ FORTE inégalité")
elif gini_items > 0.5:
 print(" Inégalité moyenne")
else:
 print(" Distribution équitable")

print(f" Users: {gini_users:.4f}", end="")
if gini_users > 0.7:
 print(" ️ FORTE inégalité")
elif gini_users > 0.5:
 print(" Inégalité moyenne")
else:
 print(" Distribution équitable")

# ==================== RECOMMANDATIONS ====================
print("\n" + "="*70)
print(" RECOMMANDATIONS POUR L'OPTIMISATION DU MODÈLE BM25")
print("="*70)

recommendations = []

# 1. Analyse de popularité
if gini_items > 0.7:
 recommendations.append((" CRITIQUE", "Forte inégalité dans la popularité des items détectée"))
 recommendations.append((" →", f"Augmenter B de 0.2 à 0.5 ou 0.75 pour pénaliser les items populaires"))
 recommendations.append((" →", "Considérer un ré-ranking par diversité"))

if top20_pct > 30:
 recommendations.append(("️ ATTENTION", f"Les 20 items les plus populaires = {top20_pct:.1f}% des interactions"))
 recommendations.append((" →", "Le modèle risque de sur-recommander ces items"))

# 2. Sparsité
sparsity = n_interactions / (n_users_max * n_items_max)
if sparsity < 0.0001:
 recommendations.append((" CRITIQUE", f"Matrice TRÈS sparse ({sparsity*100:.6f}%)"))
 recommendations.append((" →", "K=1000 est approprié (besoin de beaucoup de voisins)"))
 recommendations.append((" →", "Tester K=1500 ou K=2000 pour améliorer le recall"))
 recommendations.append((" →", "Envisager une approche hybride (BM25 + Content-based)"))

# 3. Cold start
cold_start_users_pct = sum(1 for c in user_counts.values() if c <= 5) / unique_users * 100
if cold_start_users_pct > 30:
 recommendations.append(("️ ATTENTION", f"{cold_start_users_pct:.1f}% des users ont ≤5 interactions"))
 recommendations.append((" →", "Prévoir un fallback sur la popularité globale"))
 recommendations.append((" →", "Ces utilisateurs auront des recommandations de faible qualité"))

# 4. Variance
mean_user = sum(user_interaction_counts) / len(user_interaction_counts)
variance_user = sum((x - mean_user)**2 for x in user_interaction_counts) / len(user_interaction_counts)
std_user = variance_user ** 0.5
cv_user = std_user / mean_user # Coefficient de variation

if cv_user > 2:
 recommendations.append((" INFO", "Forte variance dans l'activité des utilisateurs"))
 recommendations.append((" →", "K1=2.0 est approprié (ne pas trop saturer)"))
 recommendations.append((" →", "Les utilisateurs très actifs apportent de l'information"))

# 5. Médiane vs Moyenne
median_user = user_interaction_counts[len(user_interaction_counts)//2]
if median_user < mean_user / 2:
 recommendations.append(("️ ATTENTION", "Distribution très asymétrique (médiane << moyenne)"))
 recommendations.append((" →", "Peu d'utilisateurs très actifs, beaucoup d'utilisateurs peu actifs"))

print()
for category, message in recommendations:
 print(f"\n{category}")
 print(f"{message}")

# ==================== RÉSUMÉ POUR EXPÉRIMENTATION ====================
print("\n" + "="*70)
print(" SUGGESTI ONS D'EXPÉRIMENTATIONS PRIORITAIRES")
print("="*70)

print(f"\n Séquence recommandée:")
print(f"\n1️⃣ BASELINE (actuelle)")
print(f" K=1000, K1=2.0, B=0.2")
print(f" Score: 0.15989")

print(f"\n2️⃣ AUGMENTER K (plus de contexte)")
print(f" K=1500, K1=2.0, B=0.2")
print(f" Hypothèse: Matrice sparse → besoin de plus de voisins")

print(f"\n3️⃣ PÉNALISER LA POPULARITÉ")
print(f" K=1000, K1=2.0, B=0.5")
print(f" Hypothèse: Forte inégalité → réduire biais de popularité")

print(f"\n4️⃣ COMBINAISON")
print(f" K=1500, K1=2.0, B=0.5")
print(f" Hypothèse: Meilleur équilibre coverage/precision")

print(f"\n5️⃣ AJUSTER LA SATURATION")
print(f" K=1500, K1=1.5, B=0.5")
print(f" Hypothèse: Moins de poids aux users très actifs")

print("\n" + "="*70)
print(" ANALYSE TERMINÉE")
print("="*70)
print(f"\n Consultez experiments/logs/EXPERIMENTATIONS.md pour documenter vos tests")
print(f" Lancez le notebook experiments/notebooks/bm25_experimentation.ipynb pour expérimenter")
print()
