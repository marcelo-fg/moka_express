
import pandas as pd
import numpy as np
import scipy.sparse as sparse
from implicit.als import AlternatingLeastSquares
from implicit.nearest_neighbours import BM25Recommender
import os
import tqdm

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '../../../01_Kaggle-data-original')
INTERACTIONS_FILE = os.path.join(DATA_DIR, 'interactions.csv')
ITEMS_FILE = os.path.join(DATA_DIR, 'items.csv')
CANDIDATES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'candidates.csv')

def load_and_split():
    print("Loading Data...")
    interactions = pd.read_csv(INTERACTIONS_FILE)
    items = pd.read_csv(ITEMS_FILE)
    n_users = interactions['u'].max() + 1
    n_items = items['i'].max() + 1
    
    # Sort and Split
    print("Splitting Data (80/20 Time)...")
    interactions['t'] = pd.to_numeric(interactions['t'])
    interactions = interactions.sort_values(['u', 't'])
    interactions["pct_rank"] = interactions.groupby("u")["t"].rank(pct=True, method='dense')
    
    train_df = interactions[interactions["pct_rank"] < 0.8].copy()
    test_df = interactions[interactions["pct_rank"] >= 0.8].copy()
    
    print(f"Train Size: {len(train_df)}, Test Size: {len(test_df)}")
    return train_df, test_df, n_users, n_items

def create_sparse_matrix(interactions, n_users, n_items):
    rows = interactions['u'].values
    cols = interactions['i'].values
    data = np.ones(len(interactions))
    return sparse.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))

def get_candidates(model_als, model_bm25, train_user_items, test_users, n=50):
    print(f"Generating Candidates for {len(test_users)} users...")
    
    candidates_list = []
    
    # Process in batches
    batch_size = 1000
    
    for start in tqdm.tqdm(range(0, len(test_users), batch_size)):
        end = min(start + batch_size, len(test_users))
        batch_users = test_users[start:end]
        
        # ALS Predictions
        ids_als, scores_als = model_als.recommend(batch_users, train_user_items[batch_users], N=n, filter_already_liked_items=False)
        
        # BM25 Predictions
        ids_bm25, scores_bm25 = model_bm25.recommend(batch_users, train_user_items[batch_users], N=n, filter_already_liked_items=False)
        
        for idx, user_id in enumerate(batch_users):
            # Dict to store unique items and their features
            # {item_id: {als_score, bm25_score, als_rank, bm25_rank}}
            u_cands = {}
            
            # Process ALS
            u_ids_als = ids_als[idx]
            u_scores_als = scores_als[idx]
            for rank, item_id in enumerate(u_ids_als):
                if item_id not in u_cands: u_cands[item_id] = {'als_score': 0, 'bm25_score': 0, 'als_rank': 999, 'bm25_rank': 999}
                u_cands[item_id]['als_score'] = u_scores_als[rank]
                u_cands[item_id]['als_rank'] = rank
                
            # Process BM25
            u_ids_bm25 = ids_bm25[idx]
            u_scores_bm25 = scores_bm25[idx]
            for rank, item_id in enumerate(u_ids_bm25):
                if item_id not in u_cands: u_cands[item_id] = {'als_score': 0, 'bm25_score': 0, 'als_rank': 999, 'bm25_rank': 999}
                u_cands[item_id]['bm25_score'] = u_scores_bm25[rank]
                u_cands[item_id]['bm25_rank'] = rank
            
            # Flatten for DataFrame
            for item_id, feats in u_cands.items():
                row = {
                    'u': user_id,
                    'i': item_id,
                    'als_score': feats['als_score'],
                    'bm25_score': feats['bm25_score'],
                    'als_rank': feats['als_rank'],
                    'bm25_rank': feats['bm25_rank']
                }
                candidates_list.append(row)
                
    return pd.DataFrame(candidates_list)

def main():
    train_df, test_df, n_users, n_items = load_and_split()
    train_csr = create_sparse_matrix(train_df, n_users, n_items)
    
    # Train Models (Best Params)
    print("Training ALS (F=500, A=80)...")
    train_csr_als = train_csr * 80
    model_als = AlternatingLeastSquares(factors=500, regularization=0.001, iterations=20, random_state=42)
    model_als.fit(train_csr_als, show_progress=True)
    
    print("Training BM25 (K=500, K1=2.5, B=0.1)...")
    model_bm25 = BM25Recommender(K=500, K1=2.5, B=0.1)
    model_bm25.fit(train_csr, show_progress=False)
    
    # Generate Candidates
    # Target Users: All users present in Test Set
    target_users = test_df['u'].unique()
    candidates_df = get_candidates(model_als, model_bm25, train_csr, target_users, n=50)
    
    print(f"Generated {len(candidates_df)} candidates.")
    
    # Add Labels
    print("Adding Labels...")
    # Create set of true user-item pairs
    test_truth = set(zip(test_df['u'], test_df['i']))
    
    def get_label(row):
        return 1 if (row['u'], row['i']) in test_truth else 0
        
    candidates_df['label'] = candidates_df.apply(get_label, axis=1)
    
    print(f"Positive Labels: {candidates_df['label'].sum()} / {len(candidates_df)}")
    
    # Save
    candidates_df.to_csv(CANDIDATES_FILE, index=False)
    print(f"Saved to {CANDIDATES_FILE}")

if __name__ == "__main__":
    main()
