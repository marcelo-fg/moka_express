"""
Analyse Approfondie des Données - BM25 Recommender
Génère un rapport complet sur les données et le modèle actuel
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
import scipy.sparse as sparse
from collections import Counter

# Configuration
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
EXPERIMENTS_DIR = PROJECT_ROOT / 'experiments'

# Charger les données
print(" Chargement des données...")
interactions = pd.read_csv(DATA_DIR / 'interactions.csv')
items = pd.read_csv(DATA_DIR / 'items.csv')

print(f" {len(interactions):,} interactions chargées")
print(f" {len(items):,} items chargés")

# Configuration des graphiques
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# ==================== ANALYSE GLOBALE ====================
print("\n" + "="*60)
print(" ANALYSE GLOBALE DES DONNÉES")
print("="*60)

n_users = interactions['u'].max() + 1
n_items = interactions['i'].max() + 1
n_interactions = len(interactions)
unique_users = interactions['u'].nunique()
unique_items = interactions['i'].nunique()

print(f"\n Utilisateurs:")
print(f" Total IDs possibles: {n_users:,}")
print(f" Utilisateurs actifs: {unique_users:,}")
print(f" Taux d'activité: {(unique_users/n_users*100):.2f}%")

print(f"\n Items:")
print(f" Total IDs possibles: {n_items:,}")
print(f" Items avec interactions: {unique_items:,}")
print(f" Taux de couverture: {(unique_items/n_items*100):.2f}%")

print(f"\n Interactions:")
print(f" Nombre total: {n_interactions:,}")
print(f" Densité matrice: {(n_interactions/(n_users*n_items)*100):.6f}%")
print(f" Interactions/user: {n_interactions/unique_users:.2f}")
print(f" Interactions/item: {n_interactions/unique_items:.2f}")

# ==================== ANALYSE TEMPORELLE ====================
print("\n" + "="*60)
print(" ANALYSE TEMPORELLE")
print("="*60)

interactions['datetime'] = pd.to_datetime(interactions['t'], unit='s')
interactions['date'] = interactions['datetime'].dt.date
interactions['hour'] = interactions['datetime'].dt.hour
interactions['day_of_week'] = interactions['datetime'].dt.dayofweek

print(f"\n Période couverte:")
print(f" Début: {interactions['datetime'].min()}")
print(f" Fin: {interactions['datetime'].max()}")
print(f" Durée: {(interactions['datetime'].max() - interactions['datetime'].min()).days} jours")

# ==================== DISTRIBUTION DES INTERACTIONS ====================
print("\n" + "="*60)
print(" DISTRIBUTION DES INTERACTIONS")
print("="*60)

user_interactions = interactions.groupby('u').size()
item_interactions = interactions.groupby('i').size()

print(f"\n Par utilisateur:")
print(f" Moyenne: {user_interactions.mean():.2f}")
print(f" Médiane: {user_interactions.median():.2f}")
print(f" Min: {user_interactions.min()}")
print(f" Max: {user_interactions.max()}")
print(f" Écart-type: {user_interactions.std():.2f}")

print(f"\n Quantiles:")
for q in [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]:
 print(f" {q*100:5.0f}%: {user_interactions.quantile(q):.0f} interactions")

print(f"\n Par item:")
print(f" Moyenne: {item_interactions.mean():.2f}")
print(f" Médiane: {item_interactions.median():.2f}")
print(f" Min: {item_interactions.min()}")
print(f" Max: {item_interactions.max()}")
print(f" Écart-type: {item_interactions.std():.2f}")

print(f"\n Quantiles:")
for q in [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]:
 print(f" {q*100:5.0f}%: {item_interactions.quantile(q):.0f} interactions")

# ==================== ANALYSE DE POPULARITÉ ====================
print("\n" + "="*60)
print(" ANALYSE DE POPULARITÉ")
print("="*60)

top_items = item_interactions.nlargest(20)
print(f"\n Top 20 items les plus populaires:")
for idx, (item_id, count) in enumerate(top_items.items(), 1):
 pct = (count / n_interactions) * 100
 print(f" #{idx:2d}. Item {item_id:5d}: {count:6,} interactions ({pct:5.2f}%)")

# Analyse concentration
print(f"\n Concentration des interactions:")
sorted_items = item_interactions.sort_values(ascending=False)
cumsum = sorted_items.cumsum()
for pct in [20, 50, 80]:
 n_items_for_pct = (cumsum <= n_interactions * pct / 100).sum()
 print(f" {pct}% des interactions → {n_items_for_pct} items ({n_items_for_pct/unique_items*100:.1f}% du catalogue)")

# ==================== COLD START ====================
print("\n" + "="*60)
print("️ ANALYSE COLD START")
print("="*60)

single_interaction_users = (user_interactions == 1).sum()
single_interaction_items = (item_interactions == 1).sum()

print(f"\n Utilisateurs avec 1 seule interaction: {single_interaction_users:,} ({single_interaction_users/unique_users*100:.1f}%)")
print(f" Items avec 1 seule interaction: {single_interaction_items:,} ({single_interaction_items/unique_items*100:.1f}%)")

low_interaction_users = (user_interactions <= 5).sum()
low_interaction_items = (item_interactions <= 5).sum()

print(f"\n Utilisateurs avec ≤5 interactions: {low_interaction_users:,} ({low_interaction_users/unique_users*100:.1f}%)")
print(f" Items avec ≤5 interactions: {low_interaction_items:,} ({low_interaction_items/unique_items*100:.1f}%)")

# ==================== ANALYSE DE DIVERSITÉ ====================
print("\n" + "="*60)
print(" ANALYSE DE DIVERSITÉ")
print("="*60)

# Gini coefficient pour mesurer l'inégalité
def gini_coefficient(x):
 sorted_x = np.sort(x)
 n = len(x)
 cumsum = np.cumsum(sorted_x)
 return (2 * np.sum((np.arange(1, n+1)) * sorted_x)) / (n * cumsum[-1]) - (n + 1) / n

gini_items = gini_coefficient(item_interactions.values)
gini_users = gini_coefficient(user_interactions.values)

print(f"\n Coefficient de Gini (0=égalité, 1=inégalité):")
print(f" Items: {gini_items:.4f}")
print(f" Users: {gini_users:.4f}")

if gini_items > 0.7:
 print(f" ️ Forte inégalité dans la popularité des items")
elif gini_items > 0.5:
 print(f" Inégalité moyenne dans la popularité des items")
else:
 print(f" Distribution relativement équitable")

# ==================== VISUALISATIONS ====================
print("\n" + "="*60)
print(" GÉNÉRATION DES VISUALISATIONS")
print("="*60)

fig = plt.figure(figsize=(20, 12))

# 1. Distribution log-log des interactions par user
ax1 = plt.subplot(3, 3, 1)
counts, bins, _ = ax1.hist(user_interactions, bins=100, edgecolor='black', alpha=0.7)
ax1.set_xlabel('Nombre d\'interactions')
ax1.set_ylabel('Nombre d\'utilisateurs')
ax1.set_title('Distribution - Interactions par Utilisateur')
ax1.set_yscale('log')
ax1.axvline(user_interactions.median(), color='red', linestyle='--', label=f'Médiane: {user_interactions.median():.0f}')
ax1.legend()

# 2. Distribution log-log des interactions par item
ax2 = plt.subplot(3, 3, 2)
ax2.hist(item_interactions, bins=100, edgecolor='black', alpha=0.7, color='orange')
ax2.set_xlabel('Nombre d\'interactions')
ax2.set_ylabel('Nombre d\'items')
ax2.set_title('Distribution - Interactions par Item')
ax2.set_yscale('log')
ax2.axvline(item_interactions.median(), color='red', linestyle='--', label=f'Médiane: {item_interactions.median():.0f}')
ax2.legend()

# 3. Courbe de Lorenz (concentration)
ax3 = plt.subplot(3, 3, 3)
sorted_items = item_interactions.sort_values(ascending=False).values
cumsum = np.cumsum(sorted_items)
cumsum_pct = cumsum / cumsum[-1] * 100
x_pct = np.arange(1, len(cumsum)+1) / len(cumsum) * 100
ax3.plot(x_pct, cumsum_pct, linewidth=2)
ax3.plot([0, 100], [0, 100], 'k--', alpha=0.5, label='Égalité parfaite')
ax3.set_xlabel('% des items (triés par popularité)')
ax3.set_ylabel('% cumulé des interactions')
ax3.set_title('Courbe de Lorenz - Concentration')
ax3.grid(True, alpha=0.3)
ax3.legend()

# 4. Évolution temporelle (interactions par jour)
ax4 = plt.subplot(3, 3, 4)
daily_interactions = interactions.groupby('date').size()
ax4.plot(daily_interactions.index, daily_interactions.values, linewidth=1)
ax4.set_xlabel('Date')
ax4.set_ylabel('Nombre d\'interactions')
ax4.set_title('Évolution Temporelle des Interactions')
ax4.tick_params(axis='x', rotation=45)

# 5. Interactions par heure de la journée
ax5 = plt.subplot(3, 3, 5)
hourly = interactions.groupby('hour').size()
ax5.bar(hourly.index, hourly.values, color='skyblue', edgecolor='black')
ax5.set_xlabel('Heure de la journée')
ax5.set_ylabel('Nombre d\'interactions')
ax5.set_title('Distribution Horaire')
ax5.set_xticks(range(0, 24, 2))

# 6. Interactions par jour de la semaine
ax6 = plt.subplot(3, 3, 6)
daily = interactions.groupby('day_of_week').size()
days = ['Lun', 'Mar', 'Mer', 'Jeu', 'Ven', 'Sam', 'Dim']
ax6.bar(range(7), daily.values, color='lightgreen', edgecolor='black')
ax6.set_xlabel('Jour de la semaine')
ax6.set_ylabel('Nombre d\'interactions')
ax6.set_title('Distribution par Jour de la Semaine')
ax6.set_xticks(range(7))
ax6.set_xticklabels(days)

# 7. Top 20 items - Barplot
ax7 = plt.subplot(3, 3, 7)
top_20 = item_interactions.nlargest(20)
ax7.barh(range(20), top_20.values, color='coral', edgecolor='black')
ax7.set_xlabel('Nombre d\'interactions')
ax7.set_ylabel('Rang')
ax7.set_title('Top 20 Items les Plus Populaires')
ax7.invert_yaxis()

# 8. Boxplot comparatif
ax8 = plt.subplot(3, 3, 8)
data_to_plot = [user_interactions.values, item_interactions.values]
ax8.boxplot(data_to_plot, labels=['Users', 'Items'], showfliers=False)
ax8.set_ylabel('Nombre d\'interactions')
ax8.set_title('Comparaison Users vs Items')
ax8.set_yscale('log')

# 9. Matrice de corrélation temporelle
ax9 = plt.subplot(3, 3, 9)
pivot = interactions.pivot_table(
 values='i', 
 index='hour', 
 columns='day_of_week', 
 aggfunc='count', 
 fill_value=0
)
sns.heatmap(pivot, cmap='YlOrRd', annot=False, fmt='d', cbar_kws={'label': 'Interactions'}, ax=ax9)
ax9.set_xlabel('Jour de la semaine')
ax9.set_ylabel('Heure')
ax9.set_title('Heatmap Temporelle')
ax9.set_xticklabels(days)

plt.tight_layout()

# Sauvegarder
output_file = EXPERIMENTS_DIR / 'logs' / f'data_analysis_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
output_file.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f" Graphiques sauvegardés: {output_file}")

# ==================== RECOMMANDATIONS ====================
print("\n" + "="*60)
print(" RECOMMANDATIONS POUR L'OPTIMISATION")
print("="*60)

recommendations = []

# Analyse 1: Popularité
if gini_items > 0.7:
 recommendations.append(" FORT BIAIS DE POPULARITÉ détecté")
 recommendations.append(" → Essayer B=0.5 ou B=0.75 pour pénaliser les items populaires")
 recommendations.append(" → Considérer un post-processing de diversification")

# Analyse 2: Sparsité
if (n_interactions / (n_users * n_items)) < 0.001:
 recommendations.append(" MATRICE TRÈS SPARSE détectée")
 recommendations.append(" → K=1000 est approprié (besoin de beaucoup de voisins)")
 recommendations.append(" → Considérer des approches hybrides (content-based)")

# Analyse 3: Cold start
cold_start_ratio = (user_interactions <= 5).sum() / unique_users
if cold_start_ratio > 0.3:
 recommendations.append(f"️ {cold_start_ratio*100:.1f}% d'utilisateurs ont ≤5 interactions")
 recommendations.append(" → Le modèle aura du mal avec ces utilisateurs")
 recommendations.append(" → Considérer un fallback sur la popularité pour cold start")

# Analyse 4: Distribution
if user_interactions.std() / user_interactions.mean() > 2:
 recommendations.append("️ FORTE VARIANCE dans l'activité des utilisateurs")
 recommendations.append(" → K1=2.0 est approprié (ne pas trop saturer)")

# Analyse 5: Concentration
top20_pct = (sorted_items[:20].sum() / n_interactions) * 100
if top20_pct > 30:
 recommendations.append(f"️ Les 20 items les plus populaires = {top20_pct:.1f}% des interactions")
 recommendations.append(" → Augmenter B pour réduire ce biais")

print()
for rec in recommendations:
 print(rec)

print("\n" + "="*60)
print(" ANALYSE TERMINÉE")
print("="*60)

plt.show()
