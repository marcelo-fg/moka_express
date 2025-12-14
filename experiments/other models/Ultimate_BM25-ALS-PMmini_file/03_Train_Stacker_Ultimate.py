
import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit
import os
import tqdm
import datetime

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '../../../01_Kaggle-data-original')
CANDIDATES_FILE = os.path.join(BASE_DIR, 'candidates_ultimate.csv')
INTERACTIONS_FILE = os.path.join(DATA_DIR, 'interactions.csv')
EXPERIMENTS_FILE = os.path.join(DATA_DIR, 'experiments.md')

def load_data():
    print(f"Loading Candidates from {CANDIDATES_FILE}...")
    df = pd.read_csv(CANDIDATES_FILE)
    
    # --- Feature Engineering: Ratios ---
    print("Computing Interaction Ratios...")
    interactions = pd.read_csv(INTERACTIONS_FILE)
    
    # Count history length per user (TRAIN set only to avoid leakage)
    # We need to replicate the split logic to get train set size
    interactions['t'] = pd.to_numeric(interactions['t'])
    interactions = interactions.sort_values(['u', 't'])
    interactions["pct_rank"] = interactions.groupby("u")["t"].rank(pct=True, method='dense')
    train_interactions = interactions[interactions["pct_rank"] < 0.8]
    
    user_lens = train_interactions.groupby('u').size().to_frame('user_len')
    
    # Merge
    df = df.merge(user_lens, on='u', how='left')
    df['user_len'] = df['user_len'].fillna(1.0) # Avoid div/0
    
    # Create Ratios
    df['author_ratio'] = df['author_count'] / df['user_len']
    df['subject_ratio'] = df['subject_overlap'] / df['user_len'] # Approx intensity
    
    print(f"Loaded {len(df)} rows with new Ratio features.")
    return df

def load_ground_truth():
    print("Loading Interactions for Ground Truth...")
    interactions = pd.read_csv(INTERACTIONS_FILE)
    interactions['t'] = pd.to_numeric(interactions['t'])
    interactions = interactions.sort_values(['u', 't'])
    interactions["pct_rank"] = interactions.groupby("u")["t"].rank(pct=True, method='dense')
    
    test_df = interactions[interactions["pct_rank"] >= 0.8].copy()
    ground_truth = test_df.groupby('u')['i'].apply(set).to_dict()
    return ground_truth

def train_sklearn(df):
    """Trains Sklearn Classifier as Ranker."""
    
    # Feature Selection: Advanced + Ratios + Top 4 Embeddings
    base_cols = [
        'als_score', 'bm25_score', 'als_rank', 'bm25_rank', 
        'pm_sim', 
        'author_count', 'subject_overlap',
        'author_ratio', 'subject_ratio'
    ]
    emb_cols = [f'emb_{i}' for i in range(4)]
    
    keep_cols = base_cols + emb_cols
    
    # Check if cols exist
    feature_cols = [c for c in keep_cols if c in df.columns]
    
    target_col = 'label'
    group_col = 'u'
    
    print(f"Training on {len(feature_cols)} features: {feature_cols}")
    
    # Split
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, val_idx = next(gss.split(df, groups=df[group_col]))
    
    train_df = df.iloc[train_idx]
    val_df = df.iloc[val_idx]
    
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    
    # Model - Deeper trees for more features
    print("Training HistGradientBoostingClassifier...")
    model = HistGradientBoostingClassifier(
        learning_rate=0.05, 
        max_iter=1000, 
        max_depth=8,  # Increased depth
        random_state=42, 
        class_weight='balanced',
        early_stopping=True, 
        validation_fraction=0.1, 
        n_iter_no_change=20
    )
    model.fit(X_train, y_train)
    
    return model, val_df, feature_cols

def evaluate_map10(model, val_df, feature_cols, ground_truth):
    print("Evaluating MAP@10...")
    
    probs = model.predict_proba(val_df[feature_cols])[:, 1]
    val_df['pred_score'] = probs
    val_df = val_df.sort_values(['u', 'pred_score'], ascending=[True, False])
    
    map_sum_rerank = 0
    map_sum_global = 0
    count = 0
    
    for user_id, group in val_df.groupby('u', sort=False):
        top_10 = group.head(10)
        
        # Re-Ranking
        relevant_in_candidates = group[group['label'] == 1]
        num_relevant_rerank = len(relevant_in_candidates)
        
        # Global
        true_items_set = ground_truth.get(user_id, set())
        num_relevant_global = len(true_items_set)
        
        if num_relevant_global == 0:
            continue
            
        score = 0.0
        num_hits = 0
        
        labels = top_10['label'].values
        for i, lab in enumerate(labels):
            if lab == 1:
                num_hits += 1
                score += num_hits / (i + 1.0)
                
        # Denominators
        denom_rerank = min(num_relevant_rerank, 10)
        if denom_rerank > 0:
            map_sum_rerank += score / denom_rerank
            
        denom_global = min(num_relevant_global, 10)
        if denom_global > 0:
            map_sum_global += score / denom_global
            
        count += 1
        
    map_rerank = map_sum_rerank / count if count else 0.0
    map_global = map_sum_global / count if count else 0.0
    
    return map_rerank, map_global

def main():
    try:
        candidates_df = load_data()
        ground_truth = load_ground_truth()
        
        model, val_df, feature_cols = train_sklearn(candidates_df)
        
        map_rerank, map_global = evaluate_map10(model, val_df, feature_cols, ground_truth)
        
        print(f">> MAP@10 Global: {map_global:.5f}")
        print(f">> MAP@10 Re-rank: {map_rerank:.5f}")
        
        # Log
        note = f"Features: {len(feature_cols)} (Combined A1+A4+B1)"
        params = "Stacking Ultimate"
        log_entry = f"| {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} | 📘 Hybrid (Stacking Ultimate) | candidates + Embs + Features | {params} | 80/20 User-Time | 🟢 {map_global:.5f} | {note} |\n"
        
        with open(EXPERIMENTS_FILE, 'a') as f:
            f.write(log_entry)
            
        print("Logged to experiments.md")
    
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
