
import pandas as pd
import numpy as np
import scipy.sparse as sparse
from implicit.als import AlternatingLeastSquares
from implicit.nearest_neighbours import BM25Recommender
import os
import tqdm
from collections import Counter, defaultdict

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '../../../01_Kaggle-data-original')

EMBEDDINGS_FILE = os.path.join(BASE_DIR, 'items_embeddings_pca32.csv')

INTERACTIONS_FILE = os.path.join(DATA_DIR, 'interactions.csv')
ITEMS_FILE = os.path.join(DATA_DIR, 'items.csv')
CANDIDATES_FILE = os.path.join(BASE_DIR, 'candidates_ultimate.csv')

def load_data():
    print("Loading Data...")
    interactions = pd.read_csv(INTERACTIONS_FILE)
    items = pd.read_csv(ITEMS_FILE)
    
    # Fill NA
    items['Author'] = items['Author'].fillna('Unknown')
    items['Publisher'] = items['Publisher'].fillna('Unknown')
    items['Subjects'] = items['Subjects'].fillna('')
    
    print(f"Loading Embeddings from {EMBEDDINGS_FILE}...")
    df_emb = pd.read_csv(EMBEDDINGS_FILE)
    emb_cols = [c for c in df_emb.columns if c.startswith('emb_')]
    ids = df_emb['i'].values
    vectors = df_emb[emb_cols].values.astype(np.float32)
    
    # Store Raw Vectors (for A1) AND Normalized Vectors (for B1)
    
    # Raw map
    emb_dict_raw = {i: vec for i, vec in zip(ids, vectors)}
    
    # Norm map
    sums = np.linalg.norm(vectors, axis=1, keepdims=True)
    sums[sums == 0] = 1 
    vectors_norm = vectors / sums
    emb_dict_norm = {i: vec for i, vec in zip(ids, vectors_norm)}
    
    return interactions, items, emb_dict_raw, emb_dict_norm, len(emb_cols)

def split_data(interactions):
    print("Splitting Data (80/20 User-Time)...")
    interactions['t'] = pd.to_numeric(interactions['t'])
    interactions = interactions.sort_values(['u', 't'])
    interactions["pct_rank"] = interactions.groupby("u")["t"].rank(pct=True, method='dense')
    
    train_df = interactions[interactions["pct_rank"] < 0.8].copy()
    test_df = interactions[interactions["pct_rank"] >= 0.8].copy()
    
    return train_df, test_df

def create_sparse_matrix(interactions, n_users, n_items):
    rows = interactions['u'].values
    cols = interactions['i'].values
    data = np.ones(len(interactions))
    return sparse.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))

def precompute_user_features(train_df, items, emb_dict_norm):
    print("Pre-computing User Profiles (Embeddings, Authors, Subjects, Publishers)...")
    
    # 1. Item Property Maps
    item_author_map = dict(zip(items['i'], items['Author']))
    item_publisher_map = dict(zip(items['i'], items['Publisher']))
    
    item_subjects_map = {}
    for _, row in items.iterrows():
        subs = set(row['Subjects'].split(';')) if row['Subjects'] else set()
        item_subjects_map[row['i']] = subs
        
    # 2. User Aggregates
    user_profiles = {} # Mean embeddings
    user_authors = defaultdict(Counter) 
    user_publishers = defaultdict(Counter)
    user_subjects = defaultdict(set) 
    
    grouped = train_df.groupby('u')['i'].apply(list)
    
    for u, item_list in tqdm.tqdm(grouped.items(), desc="Building Profiles"):
        # Embeddings
        vecs = [emb_dict_norm[i] for i in item_list if i in emb_dict_norm]
        if vecs:
            avg_vec = np.mean(vecs, axis=0)
            norm = np.linalg.norm(avg_vec)
            if norm > 0: avg_vec = avg_vec / norm
            user_profiles[u] = avg_vec
        else:
            dim = len(next(iter(emb_dict_norm.values())))
            user_profiles[u] = np.zeros(dim, dtype=np.float32)
            
        # Metadata Counting
        for i in item_list:
            # Author
            auth = item_author_map.get(i)
            if auth and auth != 'Unknown': user_authors[u][auth] += 1
            
            # Publisher
            pub = item_publisher_map.get(i)
            if pub and pub != 'Unknown': user_publishers[u][pub] += 1
            
            # Subjects
            subs = item_subjects_map.get(i)
            if subs: user_subjects[u].update(subs)
                
    return user_profiles, user_authors, user_publishers, user_subjects, item_author_map, item_publisher_map, item_subjects_map

def get_candidates_and_features(model_als, model_bm25, train_csr, test_users, 
                                user_profiles, user_authors, user_publishers, user_subjects, 
                                item_author_map, item_publisher_map, item_subjects_map, 
                                emb_dict_raw, emb_dict_norm, emb_dim, n=50):
                                
    print(f"Generating Candidates (Ultimate) for {len(test_users)} users...")
    
    # Lists for DataFrame construction
    out_u = []
    out_i = []
    
    # Base
    out_als_score = []
    out_bm25_score = []
    out_als_rank = []
    out_bm25_rank = []
    
    # Advanced Content Features
    out_pm_sim = []
    out_author_count = []
    out_publisher_count = [] # NEW
    out_subject_overlap = []
    
    # PCA Embeddings (List of lists, will be flattened later)
    out_embs = [] 
    
    batch_size = 1000
    for start in tqdm.tqdm(range(0, len(test_users), batch_size)):
        end = min(start + batch_size, len(test_users))
        batch_users = test_users[start:end]
        
        ids_als, scores_als = model_als.recommend(batch_users, train_csr[batch_users], N=n, filter_already_liked_items=False)
        ids_bm25, scores_bm25 = model_bm25.recommend(batch_users, train_csr[batch_users], N=n, filter_already_liked_items=False)
        
        for idx, user_id in enumerate(batch_users):
            u_cands = {}
            # Merge logic
            for rank, item_id in enumerate(ids_als[idx]):
                if item_id not in u_cands: u_cands[item_id] = {'als': 0, 'bm25': 0, 'ra': 999, 'rb': 999}
                u_cands[item_id]['als'] = scores_als[idx][rank]
                u_cands[item_id]['ra'] = rank
            for rank, item_id in enumerate(ids_bm25[idx]):
                if item_id not in u_cands: u_cands[item_id] = {'als': 0, 'bm25': 0, 'ra': 999, 'rb': 999}
                u_cands[item_id]['bm25'] = scores_bm25[idx][rank]
                u_cands[item_id]['rb'] = rank
            
            # User profile data
            u_profile = user_profiles.get(user_id)
            u_auths = user_authors.get(user_id, Counter())
            u_pubs = user_publishers.get(user_id, Counter())
            u_subs = user_subjects.get(user_id, set())
            
            for item_id, feats in u_cands.items():
                out_u.append(user_id)
                out_i.append(item_id)
                out_als_score.append(feats['als'])
                out_bm25_score.append(feats['bm25'])
                out_als_rank.append(feats['ra'])
                out_bm25_rank.append(feats['rb'])
                
                # --- Advanced Features ---
                
                # B1: PM Sim (using Normalized vectors)
                i_emb_norm = emb_dict_norm.get(item_id)
                if u_profile is not None and i_emb_norm is not None:
                    sim = np.dot(u_profile, i_emb_norm)
                else:
                    sim = 0.0
                out_pm_sim.append(sim)
                
                # A4: Author Count
                auth = item_author_map.get(item_id)
                out_author_count.append(u_auths[auth] if auth else 0)
                
                # A4: Publisher Count (NEW)
                pub = item_publisher_map.get(item_id)
                out_publisher_count.append(u_pubs[pub] if pub else 0)
                
                # A4: Subject Overlap
                i_subs = item_subjects_map.get(item_id, set())
                out_subject_overlap.append(len(u_subs.intersection(i_subs)) if (i_subs and u_subs) else 0)
                
                # A1: Raw PCA Embeddings
                raw_emb = emb_dict_raw.get(item_id, np.zeros(emb_dim, dtype=np.float32))
                out_embs.append(raw_emb)

    # DataFrame construction
    print("Building Base DataFrame...")
    df = pd.DataFrame({
        'u': out_u,
        'i': out_i,
        'als_score': out_als_score,
        'bm25_score': out_bm25_score,
        'als_rank': out_als_rank,
        'bm25_rank': out_bm25_rank,
        'pm_sim': out_pm_sim,
        'author_count': out_author_count,
        'publisher_count': out_publisher_count,
        'subject_overlap': out_subject_overlap
    })
    
    print("Appending Embeddings Matrix...")
    if out_embs:
        emb_matrix = np.vstack(out_embs)
        emb_cols = [f'emb_{k}' for k in range(emb_dim)]
        df_emb = pd.DataFrame(emb_matrix, columns=emb_cols, index=df.index)
        df = pd.concat([df, df_emb], axis=1)
    
    return df

def main():
    print("--- STEP 2: GENERATE CANDIDATES (ULTIMATE) ---")
    
    interactions, items, emb_dict_raw, emb_dict_norm, emb_dim = load_data()
    train_df, test_df = split_data(interactions)
    n_users = interactions['u'].max() + 1
    n_items = interactions['i'].max() + 1
    
    train_csr = create_sparse_matrix(train_df, n_users, n_items)
    
    print("Training ALS...")
    train_csr_als = train_csr * 80
    model_als = AlternatingLeastSquares(factors=500, regularization=0.001, iterations=20, random_state=42)
    model_als.fit(train_csr_als, show_progress=False)
    
    print("Training BM25...")
    model_bm25 = BM25Recommender(K=500, K1=2.5, B=0.1)
    model_bm25.fit(train_csr, show_progress=False)
    
    # Precompute
    user_profiles, user_authors, user_publishers, user_subjects, item_author_map, item_publisher_map, item_subjects_map = \
        precompute_user_features(train_df, items, emb_dict_norm)
    
    # Generate
    target_users = test_df['u'].unique()
    df_candidates = get_candidates_and_features(
        model_als, model_bm25, train_csr, target_users,
        user_profiles, user_authors, user_publishers, user_subjects,
        item_author_map, item_publisher_map, item_subjects_map,
        emb_dict_raw, emb_dict_norm, emb_dim
    )
    
    # Labels
    print("Adding Labels...")
    test_truth = set(zip(test_df['u'], test_df['i']))
    df_candidates['label'] = [1 if (u, i) in test_truth else 0 for u, i in zip(df_candidates['u'], df_candidates['i'])]
    
    print(f"Saving to {CANDIDATES_FILE}...")
    df_candidates.to_csv(CANDIDATES_FILE, index=False)
    print("Done.")

if __name__ == "__main__":
    main()
