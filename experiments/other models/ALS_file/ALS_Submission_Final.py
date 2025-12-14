
import pandas as pd
import numpy as np
import scipy.sparse as sparse
from implicit.als import AlternatingLeastSquares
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
    print("--- FINAL SUBMISSION: ALS (Best) ---")
    interactions, n_users, n_items = load_data()
    train_csr = create_sparse_matrix(interactions, n_users, n_items)
    
    # Best Params
    FACTORS = 500
    REGULARIZATION = 0.001
    ITERATIONS = 20
    ALPHA = 80
    
    print(f"Training ALS (F={FACTORS}, A={ALPHA}, R={REGULARIZATION}, I={ITERATIONS})...")
    
    train_csr_conf = train_csr * ALPHA
    model = AlternatingLeastSquares(factors=FACTORS, regularization=REGULARIZATION, iterations=ITERATIONS, random_state=42)
    model.fit(train_csr_conf, show_progress=True)
    
    # Determine Target Users
    if os.path.exists(SAMPLE_SUB_FILE):
        print(f"Loading target users from {SAMPLE_SUB_FILE}...")
        sample_sub = pd.read_csv(SAMPLE_SUB_FILE)
        # Assuming sample sub has user_id
        # Check column name. Usually 'user_id' or 'id'.
        # PM_Submission used 'user_id'.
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
        
        # Note: implicit requires user_items matrix for 'recalculate_user' or just for filtering
        # Since we want to include repeats (filter_already_liked_items=False), the user_items passed doesn't strictly matter for prediction unless calculating user factors on fly.
        # But for ALS 'recommend', it uses precomputed factors.
        # The `user_items` arg is used to filter liked items if flag is True.
        # We pass it anyway to be safe.
        
        ids, scores = model.recommend(batch_u, train_csr[batch_u], N=10, filter_already_liked_items=False)
        
        for idx, u_id in enumerate(batch_u):
            preds_map[u_id] = ids[idx]
            
    # Write
    output_path = os.path.join(SUBMISSION_DIR, 'submission_als_best.csv')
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
