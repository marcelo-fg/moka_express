
"""
Script de génération automatique de tous les visuels pour le README
Équipe Moka Express - Système de Recommandation de Livres
"""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
from pathlib import Path

# Configuration
try:
    plt.style.use('seaborn-v0_8-darkgrid')  # Style moderne
except OSError:
    plt.style.use('ggplot') # Fallback if style not found

OUTPUT_DIR = Path('docs/images')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("🎨 Génération des visuels pour le README Moka Express\n")
print("="*60)

# ============================================================================
# VISUEL 1 : PROGRESSION DES MODÈLES (PRIORITÉ MAX)
# ============================================================================
print("\n📊 [1/4] Génération du graphique de progression des modèles...")

try:
    # Données des scores Kaggle (depuis ton README)
    models = [
        'Baseline',
        'Content-Based\n(PM-MiniLM)',
        'ALS\n(CF pur)',
        'BM25\n(CF item-based)',
        'Stacking\n(BM25+ALS)',
        'Ultimate\n(Full Stack)'
    ]
    scores = [0.15283, 0.10861, 0.15203, 0.16018, 0.16199, 0.16673]
    colors = ['#95a5a6', '#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
    
    # Créer le graphique
    fig, ax = plt.subplots(figsize=(14, 7))
    bars = ax.bar(models, scores, color=colors, edgecolor='black', linewidth=2, alpha=0.85)
    
    # Ligne de baseline
    ax.axhline(y=0.15283, color='red', linestyle='--', linewidth=2.5, 
               label='Baseline Référence (0.15283)', alpha=0.7)
    
    # Annotations détaillées sur chaque barre
    for i, (bar, score) in enumerate(zip(bars, scores)):
        height = bar.get_height()
        diff_percent = ((score - 0.15283) / 0.15283) * 100
        
        # Texte au-dessus de la barre
        if i == 0:
            label = f'{score:.5f}'
        else:
            color_text = 'green' if diff_percent > 0 else 'red'
            label = f'{score:.5f}\n({diff_percent:+.1f}%)'
        
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.004,
                label, ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Mise en forme
    ax.set_ylabel('MAP@10 Score', fontsize=15, fontweight='bold')
    ax.set_xlabel('Modèles de Recommandation', fontsize=15, fontweight='bold')
    ax.set_title('Progression des Performances - Système Moka Express\n+9.1% d\'amélioration vs baseline', 
                 fontsize=17, fontweight='bold', pad=20)
    ax.set_ylim(0.08, 0.18)
    ax.legend(fontsize=13, loc='upper left')
    ax.grid(axis='y', alpha=0.4, linestyle='--', linewidth=1.5)
    
    # Ajouter une zone de surlignage pour le meilleur modèle
    ax.add_patch(plt.Rectangle((5-0.4, 0.08), 0.8, 0.1, 
                               fill=True, alpha=0.1, color='gold', zorder=0))
    
    plt.tight_layout()
    output_path = OUTPUT_DIR / 'model_progression.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"   ✅ Sauvegardé : {output_path}")
    
except Exception as e:
    print(f"   ❌ Erreur : {e}")


# ============================================================================
# VISUEL 2 : DISTRIBUTION LONG TAIL (Utilisateurs & Items)
# ============================================================================
print("\n📈 [2/4] Génération des distributions Long Tail...")

try:
    # Charger les données (Path robust for execution from root)
    if os.path.exists('data/interactions.csv'):
        interactions = pd.read_csv('data/interactions.csv')
    else:
        # Fallback if run from experiments/scripts/
        interactions = pd.read_csv('../../data/interactions.csv')
    
    # Calculer les distributions
    user_counts = interactions['u'].value_counts().sort_values(ascending=False)
    item_counts = interactions['i'].value_counts().sort_values(ascending=False)
    
    # Créer la figure avec 2 sous-graphiques côte à côte
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # ---- Graphique 1 : Distribution Utilisateurs ----
    n1, bins1, patches1 = ax1.hist(user_counts.values, bins=60, color='#3498db', 
                                    edgecolor='black', alpha=0.75, linewidth=1.2)
    
    # Statistiques
    median_users = user_counts.median()
    mean_users = user_counts.mean()
    pct_10_or_less = (user_counts <= 10).sum() / len(user_counts) * 100
    
    ax1.axvline(median_users, color='red', linestyle='--', linewidth=2.5, 
                label=f'Médiane: {median_users:.0f}')
    ax1.axvline(mean_users, color='orange', linestyle='--', linewidth=2.5, 
                label=f'Moyenne: {mean_users:.1f}')
    
    ax1.set_xlabel('Nombre d\'interactions par utilisateur', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Nombre d\'utilisateurs', fontsize=13, fontweight='bold')
    ax1.set_title(f'Distribution Long Tail - Utilisateurs\n{pct_10_or_less:.1f}% ont ≤10 interactions', 
                  fontsize=14, fontweight='bold', pad=15)
    ax1.legend(fontsize=12, loc='upper right')
    ax1.grid(alpha=0.3, linestyle='--')
    ax1.set_xlim(0, user_counts.quantile(0.95))  # Zoom sur 95% des données
    
    # ---- Graphique 2 : Distribution Items ----
    n2, bins2, patches2 = ax2.hist(item_counts.values, bins=60, color='#e74c3c', 
                                    edgecolor='black', alpha=0.75, linewidth=1.2)
    
    # Statistiques
    median_items = item_counts.median()
    mean_items = item_counts.mean()
    pct_5_or_less = (item_counts <= 5).sum() / len(item_counts) * 100
    
    ax2.axvline(median_items, color='red', linestyle='--', linewidth=2.5, 
                label=f'Médiane: {median_items:.0f}')
    ax2.axvline(mean_items, color='orange', linestyle='--', linewidth=2.5, 
                label=f'Moyenne: {mean_items:.1f}')
    
    ax2.set_xlabel('Nombre d\'interactions par livre', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Nombre de livres', fontsize=13, fontweight='bold')
    ax2.set_title(f'Distribution Long Tail - Livres\n{pct_5_or_less:.1f}% ont ≤5 interactions', 
                  fontsize=14, fontweight='bold', pad=15)
    ax2.legend(fontsize=12, loc='upper right')
    ax2.grid(alpha=0.3, linestyle='--')
    ax2.set_xlim(0, item_counts.quantile(0.95))  # Zoom sur 95% des données
    
    plt.tight_layout()
    output_path = OUTPUT_DIR / 'long_tail_distribution.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"   ✅ Sauvegardé : {output_path}")
    print(f"      📊 Stats utilisateurs - Médiane: {median_users:.0f}, Moyenne: {mean_users:.1f}")
    print(f"      📊 Stats livres - Médiane: {median_items:.0f}, Moyenne: {mean_items:.1f}")
    
except Exception as e:
    print(f"   ❌ Erreur : {e}")


# ============================================================================
# VISUEL 3 : MATRICE DE SPARSITÉ
# ============================================================================
print("\n🔲 [3/4] Génération de la visualisation de sparsité...")

try:
    from scipy.sparse import csr_matrix
    
    # Note: interactions already loaded if step 2 succeeded, but safe reload/check
    # ... assuming interactions DF is available from step 2
    
    # Prendre un échantillon représentatif (pas trop gros pour la visualisation)
    np.random.seed(42)  # Pour reproductibilité
    sample_size = 800
    
    sample_users = np.random.choice(interactions['u'].unique(), 
                                   min(sample_size, len(interactions['u'].unique())), 
                                   replace=False)
    sample_items = np.random.choice(interactions['i'].unique(), 
                                   min(sample_size, len(interactions['i'].unique())), 
                                   replace=False)
    
    # Filtrer les interactions pour l'échantillon
    sample_data = interactions[
        (interactions['u'].isin(sample_users)) & 
        (interactions['i'].isin(sample_items))
    ]
    
    # Créer les mappings
    user_map = {u: i for i, u in enumerate(sample_users)}
    item_map = {it: i for i, it in enumerate(sample_items)}
    
    # Construire la matrice sparse
    rows = sample_data['u'].map(user_map)
    cols = sample_data['i'].map(item_map)
    data = np.ones(len(sample_data))
    
    matrix = csr_matrix((data, (rows, cols)), shape=(len(sample_users), len(sample_items)))
    
    # Visualiser
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.spy(matrix, markersize=0.8, color='red', alpha=0.6)
    
    ax.set_xlabel('Items (échantillon de 800 livres)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Utilisateurs (échantillon de 800 utilisateurs)', fontsize=13, fontweight='bold')
    ax.set_title('Visualisation de la Sparsité Extrême de la Matrice\nChaque point rouge = 1 interaction observée', 
                 fontsize=15, fontweight='bold', pad=20)
    
    # Calcul des statistiques
    total_cells = len(sample_users) * len(sample_items)
    filled_cells = matrix.nnz
    sparsity = (1 - filled_cells / total_cells) * 100
    density = 100 - sparsity
    
    # Texte informatif dans un encadré
    info_text = f'Densité: {density:.3f}% | Sparsité: {sparsity:.2f}%\n'
    info_text += f'Cellules remplies: {filled_cells:,} / {total_cells:,}'
    
    ax.text(0.5, 1.06, info_text,
            transform=ax.transAxes, ha='center', fontsize=12, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.8', facecolor='wheat', edgecolor='black', linewidth=2))
    
    plt.tight_layout()
    output_path = OUTPUT_DIR / 'sparsity_matrix.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"   ✅ Sauvegardé : {output_path}")
    print(f"      📊 Sparsité sur l'échantillon: {sparsity:.2f}%")
    
except ImportError:
    print("   ❌ Erreur : scipy non installé (pip install scipy)")
except Exception as e:
    print(f"   ❌ Erreur : {e}")


# ============================================================================
# VISUEL 4 : STATISTIQUES GLOBALES (Infographie)
# ============================================================================
print("\n📋 [4/4] Génération de l'infographie statistiques clés...")

try:
    if os.path.exists('data/items.csv'):
        items = pd.read_csv('data/items.csv')
    else:
        items = pd.read_csv('../../data/items.csv')

    # Calculer toutes les statistiques
    n_interactions = len(interactions)
    n_users = interactions['u'].nunique()
    n_items = interactions['i'].nunique()
    n_items_catalog = len(items)
    
    avg_inter_user = interactions.groupby('u').size().mean()
    avg_inter_item = interactions.groupby('i').size().mean()
    
    sparsity_global = (1 - n_interactions / (n_users * n_items_catalog)) * 100
    
    # Créer l'infographie
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('off')
    
    # Titre principal
    fig.text(0.5, 0.92, 'Moka Express - Statistiques du Dataset', 
             ha='center', fontsize=22, fontweight='bold')
    
    # Boxes avec statistiques
    stats_data = [
        {'title': 'Interactions', 'value': f'{n_interactions:,}', 'color': '#3498db'},
        {'title': 'Utilisateurs', 'value': f'{n_users:,}', 'color': '#2ecc71'},
        {'title': 'Livres (Catalogue)', 'value': f'{n_items_catalog:,}', 'color': '#e74c3c'},
        {'title': 'Sparsité', 'value': f'{sparsity_global:.2f}%', 'color': '#f39c12'},
        {'title': 'Interactions/User', 'value': f'{avg_inter_user:.1f}', 'color': '#9b59b6'},
        {'title': 'Interactions/Livre', 'value': f'{avg_inter_item:.1f}', 'color': '#1abc9c'},
    ]
    
    # Positionner les boxes en grille 2x3
    positions = [
        (0.15, 0.55), (0.5, 0.55), (0.85, 0.55),
        (0.15, 0.25), (0.5, 0.25), (0.85, 0.25)
    ]
    
    for stat, (x, y) in zip(stats_data, positions):
        # Rectangle coloré
        rect = plt.Rectangle((x-0.12, y-0.08), 0.24, 0.16, 
                            facecolor=stat['color'], alpha=0.2, 
                            edgecolor=stat['color'], linewidth=3,
                            transform=fig.transFigure)
        fig.patches.append(rect)
        
        # Texte
        fig.text(x, y+0.04, stat['value'], ha='center', va='center',
                fontsize=24, fontweight='bold', color=stat['color'])
        fig.text(x, y-0.02, stat['title'], ha='center', va='center',
                fontsize=12, style='italic')
    
    # Note de bas de page
    fig.text(0.5, 0.08, 'Score Final Kaggle: MAP@10 = 0.16673 (+9.1% vs baseline)', 
             ha='center', fontsize=14, style='italic',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.3))
    
    output_path = OUTPUT_DIR / 'dataset_stats.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"   ✅ Sauvegardé : {output_path}")
    
except Exception as e:
    print(f"   ❌ Erreur : {e}")


# ============================================================================
# RÉSUMÉ FINAL
# ============================================================================
print("\n" + "="*60)
print("✨ GÉNÉRATION TERMINÉE !\n")
print("📁 Tous les visuels sont disponibles dans : docs/images/")
