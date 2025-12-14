
import pandas as pd
import numpy as np
import scipy.sparse as sparse
from implicit.als import AlternatingLeastSquares
from implicit.nearest_neighbours import BM25Recommender
from sklearn.ensemble import HistGradientBoostingClassifier
import os
import tqdm

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '../../01_Kaggle-data-original')
INTERACTIONS_FILE = os.path.join(DATA_DIR, 'interactions.csv')
ITEMS_FILE = os.path.join(DATA_DIR, 'items.csv')
CANDIDATES_TRAIN_FILE = os.path.join(BASE_DIR, '../Python Models/Hybrid_BM25-ALS_Stacking/candidates.csv')
SAMPLE_SUB_FILE = os.path.join(DATA_DIR, 'sample_submission.csv')
SUBMISSION_DIR = os.path.join(BASE_DIR, '../../04_Submission-CSV')

os.makedirs(SUBMISSION_DIR, exist_ok=True)

def load_data():
    print("Loading Original Data...")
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

def train_stacker():
    """Trains the Stacker on the candidates.csv (80/20 split data)."""
    print(f"Loading Stacker Training Data from {CANDIDATES_TRAIN_FILE}...")
    if not os.path.exists(CANDIDATES_TRAIN_FILE):
        raise FileNotFoundError("candidates.csv missing. Run Generate_Candidates_Code.py first.")
        
    df = pd.read_csv(CANDIDATES_TRAIN_FILE)
    feature_cols = ['als_score', 'bm25_score', 'als_rank', 'bm25_rank']
    target_col = 'label'
    
    X = df[feature_cols]
    y = df[target_col]
    
    print(f"Training HistGradientBoostingClassifier on {len(X)} rows...")
    # Use same params as Proposal B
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
    model.fit(X, y)
    print("Stacker Trained.")
    return model

def generate_inference_candidates(model_als, model_bm25, train_csr, target_users, n=50):
    """Generates candidates for the submission target users using Full Models."""
    print(f"Generating Inference Candidates for {len(target_users)} users...")
    
    candidates_list = []
    batch_size = 1000
    
    for start in tqdm.tqdm(range(0, len(target_users), batch_size)):
        end = min(start + batch_size, len(target_users))
        batch_users = target_users[start:end]
        
        # ALS Predictions
        ids_als, scores_als = model_als.recommend(batch_users, train_csr[batch_users], N=n, filter_already_liked_items=False)
        
        # BM25 Predictions
        ids_bm25, scores_bm25 = model_bm25.recommend(batch_users, train_csr[batch_users], N=n, filter_already_liked_items=False)
        
        for idx, user_id in enumerate(batch_users):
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
            
            # Flatten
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
    print("--- FINAL SUBMISSION: Stacking (Sklearn) ---")
    
    # 1. Train Stacker
    stacker_model = train_stacker()
    
    # 2. Train Full Base Models
    interactions, n_users, n_items = load_data()
    train_csr = create_sparse_matrix(interactions, n_users, n_items)
    
    print("Training Full ALS (Best Params)...")
    train_csr_als = train_csr * 80 # Alpha
    als_model = AlternatingLeastSquares(factors=500, regularization=0.001, iterations=20, random_state=42)
    als_model.fit(train_csr_als, show_progress=True)
    
    print("Training Full BM25 (Best Params)...")
    bm25_model = BM25Recommender(K=500, K1=2.5, B=0.1)
    bm25_model.fit(train_csr, show_progress=False)
    
    # 3. Determine Target Users
    if os.path.exists(SAMPLE_SUB_FILE):
        print(f"Loading target users from {SAMPLE_SUB_FILE}...")
        sample_sub = pd.read_csv(SAMPLE_SUB_FILE)
        target_users = sample_sub['user_id'].unique()
    else:
        print("Warning: Sample submission not found. Predicting for ALL known users.")
        target_users = sorted(interactions['u'].unique())
        
    # 4. Generate Inference Candidates
    inf_df = generate_inference_candidates(als_model, bm25_model, train_csr, target_users, n=50)
    print(f"Generated {len(inf_df)} candidates for inference.")
    
    # 5. Predict with Stacker
    print("Ranking Candidates...")
    feature_cols = ['als_score', 'bm25_score', 'als_rank', 'bm25_rank']
    probs = stacker_model.predict_proba(inf_df[feature_cols])[:, 1]
    inf_df['pred_score'] = probs
    
    # 6. Select Top 10 per User
    print("Selecting Top-10...")
    # Sort efficiently
    inf_df = inf_df.sort_values(['u', 'pred_score'], ascending=[True, False])
    
    preds_map = {}
    last_u = -1
    current_recs = []
    
    # Manual loop or groupby head
    # Groupby head is easiest
    top_10_df = inf_df.groupby('u').head(10)
    
    # Convert to dict for fast writing
    for u, group in top_10_df.groupby('u'):
        preds_map[u] = group['i'].tolist()
            
    # Write
    output_path = os.path.join(SUBMISSION_DIR, 'submission_stacking.csv')
    print(f"Writing to {output_path}...")
    
    with open(output_path, 'w') as f:
        f.write("user_id,recommendation\n")
        for u in target_users:
            if u in preds_map:
                rec_str = " ".join([str(x) for x in preds_map[u]])
                f.write(f"{u},{rec_str}\n")
            else:
                # Fallback: if user had no candidates? (Shouldn't happen for active users)
                # Or output random?
                f.write(f"{u},\n")
                
    print("✅ Done.")

if __name__ == "__main__":
    main()
