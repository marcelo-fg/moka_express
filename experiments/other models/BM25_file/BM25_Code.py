
import pandas as pd
import numpy as np
import scipy.sparse as sparse
from implicit.nearest_neighbours import BM25Recommender
import os
import datetime
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Note: ../../ because we are in Python Models
DATA_DIR = os.path.join(BASE_DIR, '../../01_Kaggle-data-original')
INTERACTIONS_FILE = os.path.join(DATA_DIR, 'interactions.csv')
ITEMS_FILE = os.path.join(DATA_DIR, 'items.csv')
EXPERIMENTS_FILE = os.path.join(DATA_DIR, 'experiments.md')

def load_data():
    """Loads interactions and items data."""
    print(f"Loading data from {DATA_DIR}...")
    if not os.path.exists(INTERACTIONS_FILE) or not os.path.exists(ITEMS_FILE):
        raise FileNotFoundError(f"Critical data files missing in {DATA_DIR}")

    interactions = pd.read_csv(INTERACTIONS_FILE)
    items = pd.read_csv(ITEMS_FILE)
    
    n_users = interactions['u'].max() + 1
    n_items = items['i'].max() + 1
    
    print(f"Users: {n_users}, Items: {n_items}")
    return interactions, n_users, n_items

def create_sparse_matrix(interactions, n_users, n_items):
    """Creates a CSR matrix from interactions dataframe."""
    rows = interactions['u'].values
    cols = interactions['i'].values
    data = np.ones(len(interactions))
    return sparse.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))

def calculate_map_at_10(model, train_user_items, test_user_items, k=10):
    """Calculates MAP@10 for the model."""
    test_users = np.unique(test_user_items.tocoo().row)
    print(f"Evaluating on {len(test_users)} users...")
    
    test_user_items_lil = test_user_items.tolil()
    count = 0
    sum_ap = 0
    
    batch_size = 2000
    for start in range(0, len(test_users), batch_size):
        end = min(start + batch_size, len(test_users))
        batch_users = test_users[start:end]
        
        ids, scores = model.recommend(batch_users, train_user_items[batch_users], N=k, filter_already_liked_items=False)
        
        for idx, user_id in enumerate(batch_users):
            predicted_items = ids[idx]
            actual_items = set(test_user_items_lil.rows[user_id])
            
            if not actual_items:
                continue
                
            score = 0.0
            num_hits = 0
            
            for i, p in enumerate(predicted_items):
                if p in actual_items:
                    num_hits += 1
                    score += num_hits / (i + 1.0)
            
            ap = score / min(len(actual_items), k)
            sum_ap += ap
            count += 1
            
    return sum_ap / count if count > 0 else 0.0

def run_evaluation_mode(interactions, n_users, n_items):
    """Runs 80/20 split evaluation."""
    print("--- EVALUATION MODE (Best BM25 Parameters) ---")
    
    # Sort and Split
    print("Sorting interactions by User and Time...")
    interactions['t'] = pd.to_numeric(interactions['t'])
    interactions = interactions.sort_values(['u', 't'])
    
    print("Calculating User-Specific Time-Based Split (80/20)...")
    interactions["pct_rank"] = interactions.groupby("u")["t"].rank(pct=True, method='dense')
    
    train_df = interactions[interactions["pct_rank"] < 0.8].copy()
    test_df = interactions[interactions["pct_rank"] >= 0.8].copy()
    
    print(f"Train Size: {len(train_df)}, Test Size: {len(test_df)}")
    
    # Matrices
    train_csr = create_sparse_matrix(train_df, n_users, n_items)
    test_csr = create_sparse_matrix(test_df, n_users, n_items)
    
    # BEST REFINED PARAMS
    K = 500
    K1 = 2.5
    B = 0.1
    
    print(f"Training BM25 Recommender (K={K}, K1={K1}, B={B})...")
    model = BM25Recommender(K=K, K1=K1, B=B)
    model.fit(train_csr, show_progress=True)
    
    print("Calculating MAP@10...")
    map10 = calculate_map_at_10(model, train_csr, test_csr)
    print(f"Result MAP@10: {map10:.5f}")
    
    # Log to experiments.md
    data_source = f"{os.path.basename(INTERACTIONS_FILE)} + {os.path.basename(ITEMS_FILE)}"
    params = f"K={K}, K1={K1}, B={B}"
    log_entry = f"| {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} | 📘 BM25 (Refined) | {data_source} | {params} | 80/20 User-Time | 🟢 {map10:.5f} | Best Parameters (Grid Search) |\n"
    
    # Ensure file is written
    with open(EXPERIMENTS_FILE, 'a') as f:
        f.write(log_entry)
        f.flush()
        os.fsync(f.fileno())
        
    print(f"Logged to {os.path.abspath(EXPERIMENTS_FILE)}")
    
    # Verify write
    with open(EXPERIMENTS_FILE, 'r') as f:
        last_line = f.readlines()[-1]
    print(f"Verification - Last Log Entry: {last_line.strip()}")

if __name__ == "__main__":
    try:
        interactions, n_users, n_items = load_data()
        run_evaluation_mode(interactions, n_users, n_items)
    except Exception as e:
        print(f"Error: {e}")
