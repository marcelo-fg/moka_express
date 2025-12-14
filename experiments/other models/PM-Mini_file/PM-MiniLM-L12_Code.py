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
INTERACTIONS_FILE = os.path.join(DATA_DIR, 'interactions.csv')
ITEMS_FILE = os.path.join(DATA_DIR, 'items.csv')
EXPERIMENTS_FILE = os.path.join(DATA_DIR, 'experiments.md')
MODEL_NAME = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'

def load_data():
    """Loads interactions and items."""
    print(f"Loading data from {DATA_DIR}...")
    interactions = pd.read_csv(INTERACTIONS_FILE)
    items = pd.read_csv(ITEMS_FILE)
    
    # Ensure correct column names for items (0-based compatible with 'i')
    # items.csv has specific columns. We need a way to map 'i' to text.
    # We assume 'i' is the item ID.
    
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

def calculate_map_at_10(interactions_train, interactions_test, item_embeddings, n_users):
    """
    Calculates MAP@10 using Weighted Temporal Pooling.
    Weight = 1 + (1.0 * pct_rank)
    """
    print(f"Building User Profiles (Pooling: Weighted Temporal)...")
    
    # Group train interactions
    # Store tuple (item_id, pct_rank) for weighted pooling logic
    user_train_data = interactions_train.groupby('u')[['i', 'pct_rank']].apply(lambda x: list(zip(x['i'], x['pct_rank']))).to_dict()
    
    user_test_items = interactions_test.groupby('u')['i'].apply(set).to_dict()
    test_users = sorted(user_test_items.keys())
    aps = []
    
    for u in test_users:
        if u not in user_train_data:
            aps.append(0.0)
            continue
            
        train_interactions = user_train_data[u] # List of (i, pct_rank)
        liked_items = [x[0] for x in train_interactions]
        time_weights = [x[1] for x in train_interactions]
        
        user_item_embeddings = item_embeddings[liked_items]
        
        # Weighted Temporal Pooling
        # Weight = 1 + (1.0 * pct_rank) [Range 1.0 to 1.8 roughly]
        weights = np.array([1.0 + (1.0 * w) for w in time_weights]).reshape(-1, 1)
        
        # Weighted Average
        user_profile = np.average(user_item_embeddings, axis=0, weights=weights.flatten()).reshape(1, -1)
            
        scores = cosine_similarity(user_profile, item_embeddings)[0]
        top_10_items = scores.argsort()[-10:][::-1]
        
        actual = user_test_items[u]
        num_hits = 0; score = 0.0
        for k, item_id in enumerate(top_10_items):
            if item_id in actual:
                num_hits += 1
                score += num_hits / (k + 1.0)
        
        if not actual: aps.append(0.0)
        else: aps.append(score / min(len(actual), 10))
             
    return np.mean(aps)

def run_evaluation_mode():
    """Runs Best Configuration (Config 5)."""
    print("--- EVALUATION MODE (Content-Based Best Config) ---")
    
    interactions, items, n_users, n_items = load_data()
    
    # 1. Generate Embeddings (Concat only)
    emb_concat = create_item_embeddings(items, None)
    
    # 2. Split Data (Time-Based)
    print("Sorting interactions by User and Time...")
    interactions['t'] = pd.to_numeric(interactions['t'])
    interactions = interactions.sort_values(['u', 't'])
    print("Calculating User-Specific Time-Based Split (80/20)...")
    interactions["pct_rank"] = interactions.groupby("u")["t"].rank(pct=True, method='dense')
    train_df = interactions[interactions["pct_rank"] < 0.8].copy()
    test_df = interactions[interactions["pct_rank"] >= 0.8].copy()
    
    # 3. Calculate MAP@10
    map10 = calculate_map_at_10(train_df, test_df, emb_concat, n_users)
    print(f"Result MAP@10: {map10:.5f}")
    
    # Log
    data_source = f"{os.path.basename(INTERACTIONS_FILE)} + {os.path.basename(ITEMS_FILE)}"
    params = f"Text=Concat, Pool=WeightedTemporal"
    log_entry = f"| {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} | 📘 Content-Based_PM-MiniLM-L12 | {data_source} | {params} | 80/20 User-Time | 🟢 {map10:.5f} | Best Parameters (Config 5) |\n"
    
    with open(EXPERIMENTS_FILE, 'a') as f:
        f.write(log_entry)
    print(f"Logged to {EXPERIMENTS_FILE}")

if __name__ == "__main__":
    run_evaluation_mode()
