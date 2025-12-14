
import pandas as pd
import numpy as np
import os
import datetime
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '../../../01_Kaggle-data-original')
CANDIDATES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'candidates.csv')
INTERACTIONS_FILE = os.path.join(DATA_DIR, 'interactions.csv')
EXPERIMENTS_FILE = os.path.join(DATA_DIR, 'experiments.md')

def load_data():
    print(f"Loading Candidates from {CANDIDATES_FILE}...")
    if not os.path.exists(CANDIDATES_FILE):
        raise FileNotFoundError("Run Generate_Candidates_Code.py first.")
    
    df = pd.read_csv(CANDIDATES_FILE)
    print(f"Loaded {len(df)} rows.")
    return df

def load_ground_truth():
    """Loads interactions and returns dictionary of true items for test, users."""
    print("Loading Interactions for Ground Truth...")
    if not os.path.exists(INTERACTIONS_FILE):
        raise FileNotFoundError(f"Missing {INTERACTIONS_FILE}")
    
    interactions = pd.read_csv(INTERACTIONS_FILE)
    interactions['t'] = pd.to_numeric(interactions['t'])
    interactions = interactions.sort_values(['u', 't'])
    interactions["pct_rank"] = interactions.groupby("u")["t"].rank(pct=True, method='dense')
    
    # We only care about the TEST set (last 20%)
    test_df = interactions[interactions["pct_rank"] >= 0.8].copy()
    
    # Build Dict: user -> set(items)
    print("Building Ground Truth Dictionary...")
    ground_truth = test_df.groupby('u')['i'].apply(set).to_dict()
    return ground_truth

def train_sklearn(df):
    """Trains Sklearn Classifier as Ranker."""
    
    feature_cols = ['als_score', 'bm25_score', 'als_rank', 'bm25_rank']
    target_col = 'label'
    group_col = 'u'
    
    # Split Users into Train/Val
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, val_idx = next(gss.split(df, groups=df[group_col]))
    
    train_df = df.iloc[train_idx]
    val_df = df.iloc[val_idx]
    
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    
    X_val = val_df[feature_cols]
    y_val = val_df[target_col]
    
    print(f"Train Rows: {len(X_train)} (Users: {train_df[group_col].nunique()})")
    print(f"Val Rows: {len(X_val)} (Users: {val_df[group_col].nunique()})")
    
    # Model
    print("Training HistGradientBoostingClassifier...")
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=1000,
        max_depth=6,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
        class_weight='balanced'
    )
    
    model.fit(X_train, y_train)
    
    return model, val_df, feature_cols

def evaluate_map10(model, val_df, feature_cols, ground_truth):
    print("Evaluating MAP@10...")
    
    # Predict Probability
    probs = model.predict_proba(val_df[feature_cols])[:, 1]
    val_df['pred_score'] = probs
    
    # Sort for iteration
    val_df = val_df.sort_values(['u', 'pred_score'], ascending=[True, False])
    
    map_sum_rerank = 0
    map_sum_global = 0
    count = 0
    
    start_time = datetime.datetime.now()
    
    for user_id, group in val_df.groupby('u', sort=False):
        top_10 = group.head(10)
        
        # 1. Re-ranking MAP (Based on Candidates Label)
        relevant_in_candidates = group[group['label'] == 1]
        num_relevant_rerank = len(relevant_in_candidates)
        
        # 2. Global MAP (Based on Full Ground Truth)
        true_items_set = ground_truth.get(user_id, set())
        num_relevant_global = len(true_items_set)
        
        if num_relevant_global == 0:
            continue
            
        score = 0.0
        num_hits = 0
        
        # Check hits against Global Truth (label=1 guarantees it is in truth, but let's be safe)
        # Actually, candidates 'label' is 1 iff it is in truth.
        # So we can use the label column for hit checking, OR check against set.
        # Using label is faster.
        
        labels = top_10['label'].values
        item_ids = top_10['i'].values
        
        for i, lab in enumerate(labels):
            # Check correctness (label is 1 means it's in ground truth)
            if lab == 1:
                num_hits += 1
                score += num_hits / (i + 1.0)
                
        # Re-rank MAP Denominator: min(10, num_relevant_IN_CANDIDATES)
        # If num_relevant_rerank is 0, score is 0.
        denom_rerank = min(num_relevant_rerank, 10)
        if denom_rerank > 0:
            map_sum_rerank += score / denom_rerank
            
        # Global MAP Denominator: min(10, num_relevant_GLOBAL)
        denom_global = min(num_relevant_global, 10)
        if denom_global > 0:
            map_sum_global += score / denom_global
            
        count += 1
        
    print(f"Eval took {(datetime.datetime.now() - start_time).total_seconds():.2f}s")
    
    map_rerank = map_sum_rerank / count if count else 0.0
    map_global = map_sum_global / count if count else 0.0
    
    return map_rerank, map_global

def main():
    try:
        candidates_df = load_data()
        ground_truth = load_ground_truth()
        
        model, val_df, feature_cols = train_sklearn(candidates_df)
        
        map_rerank, map_global = evaluate_map10(model, val_df, feature_cols, ground_truth)
        
        print(f">> MAP@10 Re-ranking: {map_rerank:.5f}")
        print(f">> MAP@10 Global (Est): {map_global:.5f}")
        
        # Log
        params = "Sklearn HistGradientBoosting (Stacking)"
        data_source = "candidates.csv (BM25+ALS)"
        # Score = Global MAP
        # Notes = Re-rank MAP
        note = f"Re-rank MAP: {map_rerank:.5f}"
        
        log_entry = f"| {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} | 📘 Hybrid (Sklearn HGB) | {data_source} | {params} | 80/20 User-Time | 🟢 {map_global:.5f} | {note} |\n"
        
        with open(EXPERIMENTS_FILE, 'a') as f:
            f.write(log_entry)
            f.flush()
            os.fsync(f.fileno())
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
