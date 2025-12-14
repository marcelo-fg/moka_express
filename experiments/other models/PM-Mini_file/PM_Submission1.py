
import pandas as pd
import numpy as np
import scipy.sparse as sparse
import os
import datetime
import warnings
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Suppress warnings
warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '../../01_Kaggle-data-original')
INTERACTIONS_FILE = os.path.join(DATA_DIR, 'interactions.csv') # Train on FULL DATA
ITEMS_FILE = os.path.join(DATA_DIR, 'items.csv')
SAMPLE_SUB_FILE = os.path.join(DATA_DIR, 'sample_submission.csv')
SUBMISSION_DIR = os.path.join(BASE_DIR, '../../04_Submission-CSV')
MODEL_NAME = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'

# Ensure submission directory exists
os.makedirs(SUBMISSION_DIR, exist_ok=True)

def load_data():
    """Loads interactions and items."""
    print(f"Loading data from {DATA_DIR}...")
    interactions = pd.read_csv(INTERACTIONS_FILE)
    items = pd.read_csv(ITEMS_FILE)
    
    n_users = interactions['u'].nunique()
    n_items = items['i'].nunique()
    print(f"Users: {n_users}, Items: {n_items}")
    
    return interactions, items, n_users, n_items

def create_item_embeddings(items, model):
    """Generates embeddings for items based on Title + Subjects (Concat)."""
    print(f"Loading Sentence Transformer model: {MODEL_NAME}...")
    st_model = SentenceTransformer(MODEL_NAME)
    
    print("Preprocessing item text...")
    items['Title'] = items['Title'].fillna('')
    items['Subjects'] = items['Subjects'].fillna('')
    items['Concat'] = items['Title'] + " " + items['Subjects']
    
    # Ensure sorted by 'i'
    items = items.sort_values('i')
    
    print("Encoding 'Title + Subjects' (Concat)...")
    emb_concat = st_model.encode(items['Concat'].tolist(), show_progress_bar=True)
    
    return emb_concat

def generate_predictions(interactions, item_embeddings, target_user_ids):
    """
    Generates Top-10 predictions for target users using Weighted Temporal Pooling.
    """
    print(f"Building User Profiles for {len(target_user_ids)} users (Pooling: Weighted Temporal)...")
    
    # Pre-calculate user history for ALL data
    # Store tuple (item_id, rank) for time weighting logic
    print("Pre-calculating user histories...")
    interactions['t'] = pd.to_numeric(interactions['t'])
    interactions["pct_rank"] = interactions.groupby("u")["t"].rank(pct=True, method='dense')
    
    user_train_data = interactions.groupby('u')[['i', 'pct_rank']].apply(lambda x: list(zip(x['i'], x['pct_rank']))).to_dict()
    
    predictions = {}
    
    batch_size = 100
    total = len(target_user_ids)
    
    for i in range(0, total, batch_size):
        if i % 1000 == 0:
            print(f"Processing users {i}/{total}...")
            
        batch_users = target_user_ids[i:i+batch_size]
        
        for u in batch_users:
            if u not in user_train_data:
                # Cold start user: recommend random or popular items?
                # Content-based can't run without history.
                # Fallback: We'll skip or return popular (placeholder)
                # For this script, we assume history exists or empty recs
                # Assuming empty means empty list in this context
                predictions[u] = [] 
                continue
                
            history = user_train_data[u]
            liked_items = [x[0] for x in history]
            time_weights = [x[1] for x in history]
            
            user_item_embeddings = item_embeddings[liked_items]
            
            # Weighted Temporal Pooling
            weights = np.array([1.0 + (1.0 * w) for w in time_weights]).reshape(-1, 1)
            user_profile = np.average(user_item_embeddings, axis=0, weights=weights.flatten()).reshape(1, -1)
            
            # Compute cosine similarity
            scores = cosine_similarity(user_profile, item_embeddings)[0]
            
            # Exclude already liked items?
            # Luka's logic was filter_already_liked_items=False ( Repeats allowed)
            # We follow that logic here too unless specified otherwise.
            # However, typically recommender systems exclude training items.
            # Given BM25/ALS allowed repeats, we will allow them here too for consistency.
            
            top_10_indices = scores.argsort()[-10:][::-1]
            predictions[u] = top_10_indices.tolist()
            
    return predictions

def run_submission_mode():
    """Runs Prediction on Full Data and generates CSV."""
    print("--- SUBMISSION MODE (PM-MiniLM-L12 Full Data) ---")
    
    interactions, items, n_users, n_items = load_data()
    
    # 1. Generate Embeddings
    emb_concat = create_item_embeddings(items, None)
    
    # 2. Determine Target Users
    if os.path.exists(SAMPLE_SUB_FILE):
        print(f"Loading target users from {SAMPLE_SUB_FILE}...")
        sample_sub = pd.read_csv(SAMPLE_SUB_FILE)
        target_users = sample_sub['user_id'].unique()
    else:
        print("Warning: Sample submission not found. Predicting for ALL known users.")
        target_users = sorted(interactions['u'].unique())

    # 3. Generate Predictions
    preds = generate_predictions(interactions, emb_concat, target_users)
    
    # 4. Write CSV
    output_path = os.path.join(SUBMISSION_DIR, 'submission_pm_1.csv')
    print(f"Writing submission to {output_path}...")
    
    with open(output_path, 'w') as f:
        f.write("user_id,recommendation\n")
        for u in target_users:
            if u in preds:
                rec_str = " ".join([str(x) for x in preds[u]])
                f.write(f"{u},{rec_str}\n")
            else:
                f.write(f"{u},\n") # Empty prediction for cold start if any
                
    print(f"✅ Success! Submission saved.")

if __name__ == "__main__":
    run_submission_mode()
