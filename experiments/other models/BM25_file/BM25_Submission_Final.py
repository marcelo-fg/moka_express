
import pandas as pd
import numpy as np
import scipy.sparse as sparse
from implicit.nearest_neighbours import BM25Recommender
import os
import tqdm

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '../../01_Kaggle-data-original')
INTERACTIONS_FILE = os.path.join(DATA_DIR, 'interactions.csv')
ITEMS_FILE = os.path.join(DATA_DIR, 'items.csv')
SAMPLE_SUB_FILE = os.path.join(DATA_DIR, 'sample_submission.csv')
SUBMISSION_DIR = os.path.join(BASE_DIR, '../../04_Submission-CSV')

os.makedirs(SUBMISSION_DIR, exist_ok=True)

def load_data():
    print(f"Loading data from {DATA_DIR}...")
    interactions = pd.read_csv(INTERACTIONS_FILE)
    items = pd.read_csv(ITEMS_FILE)
    n_users = interactions['u'].max() + 1
    n_items = items['i'].max() + 1
    return interactions, n_users, n_items

def create_sparse_matrix(interactions, n_users, n_items):
    rows = interactions['u'].values
    cols = interactions['i'].values
    data = np.ones(len(interactions))
    return sparse.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))

def main():
    print("--- FINAL SUBMISSION: BM25 (Best) ---")
    interactions, n_users, n_items = load_data()
    train_csr = create_sparse_matrix(interactions, n_users, n_items)
    
    # Best Params
    K = 500
    K1 = 2.5
    B = 0.1
    
    print(f"Training BM25 (K={K}, K1={K1}, B={B})...")
    model = BM25Recommender(K=K, K1=K1, B=B)
    model.fit(train_csr, show_progress=True)
    
    # Determine Target Users
    if os.path.exists(SAMPLE_SUB_FILE):
        print(f"Loading target users from {SAMPLE_SUB_FILE}...")
        sample_sub = pd.read_csv(SAMPLE_SUB_FILE)
        target_users = sample_sub['user_id'].unique()
    else:
        print("Warning: Sample submission not found. Predicting for ALL known users.")
        target_users = sorted(interactions['u'].unique())
        
    print(f"Generating predictions for {len(target_users)} users...")
    
    # Batch predict
    batch_size = 1000
    preds_map = {}
    
    for start in tqdm.tqdm(range(0, len(target_users), batch_size)):
        end = min(start + batch_size, len(target_users))
        batch_u = target_users[start:end]
        
        ids, scores = model.recommend(batch_u, train_csr[batch_u], N=10, filter_already_liked_items=False)
        
        for idx, u_id in enumerate(batch_u):
            preds_map[u_id] = ids[idx]
            
    # Write
    output_path = os.path.join(SUBMISSION_DIR, 'submission_bm25_best.csv')
    print(f"Writing to {output_path}...")
    
    with open(output_path, 'w') as f:
        f.write("user_id,recommendation\n")
        for u in target_users:
            if u in preds_map:
                rec_str = " ".join([str(x) for x in preds_map[u]])
                f.write(f"{u},{rec_str}\n")
            else:
                f.write(f"{u},\n")
                
    print("✅ Done.")

if __name__ == "__main__":
    main()
