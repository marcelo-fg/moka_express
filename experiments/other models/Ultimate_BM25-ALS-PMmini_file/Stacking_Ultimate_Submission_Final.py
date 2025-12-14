
import pandas as pd
import numpy as np
import scipy.sparse as sparse
from implicit.als import AlternatingLeastSquares
from implicit.nearest_neighbours import BM25Recommender
from sklearn.ensemble import HistGradientBoostingClassifier
import os
import tqdm
from collections import Counter, defaultdict

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '../../01_Kaggle-data-original')
SUBMISSION_DIR = os.path.join(BASE_DIR, '../../04_Submission-CSV')

MODEL_ULTIMATE_DIR = os.path.join(BASE_DIR, '../Python Models/Hybrid_Stacking_Ultimate')
MODEL_CONTENT_DIR = os.path.join(BASE_DIR, '../Python Models/Hybrid_Stacking_Content') # Embs are here

INTERACTIONS_FILE = os.path.join(DATA_DIR, 'interactions.csv')
ITEMS_FILE = os.path.join(DATA_DIR, 'items.csv')
EMBEDDINGS_FILE = os.path.join(MODEL_CONTENT_DIR, 'items_embeddings_pca32.csv')

TRAIN_CANDIDATES_FILE = os.path.join(MODEL_ULTIMATE_DIR, 'candidates_ultimate.csv')

OUTPUT_FILE = os.path.join(SUBMISSION_DIR, 'submission_stacking_ultimate.csv')

def load_data():
    print("Loading Data...")
    interactions = pd.read_csv(INTERACTIONS_FILE)
    items = pd.read_csv(ITEMS_FILE)
    items['Author'] = items['Author'].fillna('Unknown')
    items['Subjects'] = items['Subjects'].fillna('')
    
    print(f"Loading Embeddings from {EMBEDDINGS_FILE}...")
    df_emb = pd.read_csv(EMBEDDINGS_FILE)
    emb_cols = [c for c in df_emb.columns if c.startswith('emb_')]
    ids = df_emb['i'].values
    vectors = df_emb[emb_cols].values.astype(np.float32)
    
    # Raw map (for A1 - Top 4)
    # Only need top 4 dims logic, but let's store all and slice later
    emb_dict_raw = {i: vec for i, vec in zip(ids, vectors)}
    
    # Norm map (for B1 - Sim)
    sums = np.linalg.norm(vectors, axis=1, keepdims=True)
    sums[sums == 0] = 1 
    vectors_norm = vectors / sums
    emb_dict_norm = {i: vec for i, vec in zip(ids, vectors_norm)}
    
    return interactions, items, emb_dict_raw, emb_dict_norm

def train_stacker():
    print(f"Loading Stacker Training Data from {TRAIN_CANDIDATES_FILE}...")
    if not os.path.exists(TRAIN_CANDIDATES_FILE):
        raise FileNotFoundError("Run 02_Generate_Candidates_Ultimate.py first.")
        
    df = pd.read_csv(TRAIN_CANDIDATES_FILE)
    
    # *** Feature Engineering: Ratios ***
    # Note: In training candidates, we MUST re-compute Ratios based on the TRAINING split history length
    # However, 'candidates_ultimate.csv' in the folder was generated using the Training Split (80%)
    # So we need to calculate user_len based on that split again.
    # OR, we can just load the interactions file and do the split here to be safe.
    
    print("Computing Training Ratios...")
    interactions = pd.read_csv(INTERACTIONS_FILE)
    interactions['t'] = pd.to_numeric(interactions['t'])
    interactions = interactions.sort_values(['u', 't'])
    interactions["pct_rank"] = interactions.groupby("u")["t"].rank(pct=True, method='dense')
    train_interactions = interactions[interactions["pct_rank"] < 0.8] # Matches generation split
    
    user_lens = train_interactions.groupby('u').size().to_frame('user_len')
    df = df.merge(user_lens, on='u', how='left')
    df['user_len'] = df['user_len'].fillna(1.0)
    
    df['author_ratio'] = df['author_count'] / df['user_len']
    df['subject_ratio'] = df['subject_overlap'] / df['user_len']
    
    # *** Feature Selection: Ultimate ***
    # Base + Advanced + Ratios + Top 4 Embs
    base_cols = [
        'als_score', 'bm25_score', 'als_rank', 'bm25_rank', 
        'pm_sim', 
        'author_count', 'subject_overlap',
        'author_ratio', 'subject_ratio'
    ]
    emb_cols = [f'emb_{i}' for i in range(4)]
    feature_cols = base_cols + emb_cols
    
    # Verify
    missing = [c for c in feature_cols if c not in df.columns]
    if missing: raise ValueError(f"Missing features: {missing}")
        
    X = df[feature_cols]
    y = df['label']
    
    print(f"Training Stacker on {len(df)} rows and {len(feature_cols)} features...")
    clf = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=1000, max_depth=8, # Depth 8
        random_state=42, class_weight='balanced'
    )
    clf.fit(X, y)
    print("Stacker trained.")
    return clf, feature_cols

def train_base_models(interactions):
    print("Training Base Models on FULL Data...")
    n_users = interactions['u'].max() + 1
    n_items = interactions['i'].max() + 1
    rows = interactions['u'].values; cols = interactions['i'].values; data = np.ones(len(interactions))
    csr = sparse.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))
    
    csr_als = csr * 80
    model_als = AlternatingLeastSquares(factors=500, regularization=0.001, iterations=20, random_state=42)
    model_als.fit(csr_als, show_progress=False)
    
    model_bm25 = BM25Recommender(K=500, K1=2.5, B=0.1)
    model_bm25.fit(csr, show_progress=False)
    
    return model_als, model_bm25, csr

def precompute_features(interactions, items, emb_dict_norm):
    print("Pre-computing Profiles on FULL Data...")
    item_author_map = dict(zip(items['i'], items['Author']))
    # item_publisher_map = dict(zip(items['i'], items['Publisher'])) # Not used in final
    item_subjects_map = {}
    for _, row in items.iterrows():
        subs = set(row['Subjects'].split(';')) if row['Subjects'] else set()
        item_subjects_map[row['i']] = subs
        
    user_profiles = {}
    user_authors = defaultdict(Counter)
    user_subjects = defaultdict(set)
    user_lens = defaultdict(int) # Precompute Full History Lengths
    
    grouped = interactions.groupby('u')['i'].apply(list)
    
    for u, item_list in tqdm.tqdm(grouped.items(), desc="Building Profiles"):
        user_lens[u] = len(item_list) # Full length
        
        vecs = [emb_dict_norm[i] for i in item_list if i in emb_dict_norm]
        if vecs:
            avg_vec = np.mean(vecs, axis=0)
            norm = np.linalg.norm(avg_vec)
            if norm > 0: avg_vec = avg_vec / norm
            user_profiles[u] = avg_vec
        else:
            dim = len(next(iter(emb_dict_norm.values())))
            user_profiles[u] = np.zeros(dim, dtype=np.float32)
            
        for i in item_list:
            auth = item_author_map.get(i)
            if auth and auth != 'Unknown': user_authors[u][auth] += 1
            
            subs = item_subjects_map.get(i)
            if subs: user_subjects[u].update(subs)
            
    return user_profiles, user_authors, user_subjects, user_lens, item_author_map, item_subjects_map

def generate_submission(model_als, model_bm25, train_csr, interactions, 
                        user_profiles, user_authors, user_subjects, user_lens,
                        item_author_map, item_subjects_map, emb_dict_raw, emb_dict_norm,
                        clf, feature_cols):
                        
    print("Generating Predictions (Ultimate)...")
    target_users = interactions['u'].unique(); target_users.sort()
    
    submission_rows = []
    batch_size = 1000
    
    # Pre-select columns needed for batch dataframe
    # We need to construct columns dynamically
    
    for start in tqdm.tqdm(range(0, len(target_users), batch_size)):
        end = min(start + batch_size, len(target_users))
        batch_users = target_users[start:end]
        
        ids_als, scores_als = model_als.recommend(batch_users, train_csr[batch_users], N=50, filter_already_liked_items=False)
        ids_bm25, scores_bm25 = model_bm25.recommend(batch_users, train_csr[batch_users], N=50, filter_already_liked_items=False)
        
        out_u = []
        out_i = []
        out_feats = defaultdict(list)
        out_embs = [] # list of arrays
        
        for idx, user_id in enumerate(batch_users):
            u_cands = {}
            for rank, item_id in enumerate(ids_als[idx]):
                if item_id not in u_cands: u_cands[item_id] = {'als': 0, 'bm25': 0, 'ra': 999, 'rb': 999}
                u_cands[item_id]['als'] = scores_als[idx][rank]; u_cands[item_id]['ra'] = rank
            for rank, item_id in enumerate(ids_bm25[idx]):
                if item_id not in u_cands: u_cands[item_id] = {'als': 0, 'bm25': 0, 'ra': 999, 'rb': 999}
                u_cands[item_id]['bm25'] = scores_bm25[idx][rank]; u_cands[item_id]['rb'] = rank
                
            u_profile = user_profiles.get(user_id)
            u_auths = user_authors.get(user_id, Counter())
            u_subs = user_subjects.get(user_id, set())
            u_len = user_lens.get(user_id, 1.0)
            if u_len == 0: u_len = 1.0
            
            for item_id, feats in u_cands.items():
                out_u.append(user_id)
                out_i.append(item_id)
                
                # Base
                out_feats['als_score'].append(feats['als'])
                out_feats['bm25_score'].append(feats['bm25'])
                out_feats['als_rank'].append(feats['ra'])
                out_feats['bm25_rank'].append(feats['rb'])
                
                # B1: PM Sim
                i_emb_norm = emb_dict_norm.get(item_id)
                sim = np.dot(u_profile, i_emb_norm) if (u_profile is not None and i_emb_norm is not None) else 0.0
                out_feats['pm_sim'].append(sim)
                
                # A4: Counts
                auth = item_author_map.get(item_id)
                a_count = u_auths[auth] if auth else 0
                out_feats['author_count'].append(a_count)
                
                i_subs = item_subjects_map.get(item_id, set())
                s_overlap = len(u_subs.intersection(i_subs)) if (i_subs and u_subs) else 0
                out_feats['subject_overlap'].append(s_overlap)
                
                # Ratios
                out_feats['author_ratio'].append(a_count / u_len)
                out_feats['subject_ratio'].append(s_overlap / u_len)
                
                # A1: Raw Emp (Top 4)
                # We need to extract them from emb_dict_raw
                # Or just store them in list and stack later?
                # Optimization: emb_dict_raw[item_id] returns 32 dim array. We only need 4.
                raw_full = emb_dict_raw.get(item_id)
                if raw_full is not None:
                    out_embs.append(raw_full[:4]) # Take first 4
                else:
                    out_embs.append(np.zeros(4, dtype=np.float32))

        # Build DataFrame
        batch_df = pd.DataFrame({'u': out_u, 'i': out_i})
        for k, v in out_feats.items():
            batch_df[k] = v
            
        if out_embs:
            emb_matrix = np.vstack(out_embs)
            for d in range(4):
                batch_df[f'emb_{d}'] = emb_matrix[:, d]
                
        # Predict
        if not batch_df.empty:
            # Reorder columns to match training
            X_batch = batch_df[feature_cols]
            probs = clf.predict_proba(X_batch)[:, 1]
            batch_df['score'] = probs
            
            top_10 = batch_df.sort_values(['u', 'score'], ascending=[True, False]).groupby('u').head(10)
            for user_id, group in top_10.groupby('u'):
                items_str = " ".join(map(str, group['i'].values))
                submission_rows.append(f"{user_id},{items_str}")
                
    return submission_rows

def main():
    if not os.path.exists(SUBMISSION_DIR): os.makedirs(SUBMISSION_DIR)
    
    interactions, items, emb_dict_raw, emb_dict_norm = load_data()
    
    clf, feature_cols = train_stacker()
    
    model_als, model_bm25, train_csr = train_base_models(interactions)
    
    user_profiles, user_authors, user_subjects, user_lens, item_author_map, item_subjects_map = \
        precompute_features(interactions, items, emb_dict_norm)
        
    lines = generate_submission(
        model_als, model_bm25, train_csr, interactions,
        user_profiles, user_authors, user_subjects, user_lens,
        item_author_map, item_subjects_map, emb_dict_raw, emb_dict_norm,
        clf, feature_cols
    )
    
    print(f"Writing {len(lines)} lines to {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, 'w') as f:
        f.write("user_id,recommendation\n")
        f.write("\n".join(lines))
    print("Done!")

if __name__ == "__main__":
    main()
