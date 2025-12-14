
import pandas as pd
import numpy as np
import scipy.sparse as sparse
from implicit.als import AlternatingLeastSquares
from implicit.nearest_neighbours import BM25Recommender
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer
import os
import tqdm
from collections import Counter, defaultdict

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '../data')
OUTPUT_FILE = os.path.join(BASE_DIR, '../submissions/submission_stacking_ultimate.csv')

# Ensure directories exist
if not os.path.exists(os.path.dirname(OUTPUT_FILE)):
    os.makedirs(os.path.dirname(OUTPUT_FILE))

# --- STEP 1: EMBEDDINGS ---
def generate_embeddings(items_df):
    print("--- STEP 1: GENERATE EMBEDDINGS ---")
    
    # Text Preparation
    items_df['Subjects'] = items_df['Subjects'].fillna('')
    items_df['Title'] = items_df['Title'].fillna('')
    text_blob = items_df['Title'] + ". " + items_df['Subjects']
    
    # Sort
    items_sorted = items_df.sort_values('i')
    texts = text_blob.loc[items_sorted.index].tolist()
    ids = items_sorted['i'].values
    
    # Encode
    MODEL_NAME = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
    print(f"Loading Model {MODEL_NAME} and encoding...")
    model = SentenceTransformer(MODEL_NAME)
    # Batch size reduced for stability
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=16)
    
    # PCA
    N_COMPONENTS = 32
    print(f"PCA Reduction to {N_COMPONENTS}...")
    pca = PCA(n_components=N_COMPONENTS, random_state=42)
    embeddings_pca = pca.fit_transform(embeddings)
    
    # Create Dicts (Raw and Norm)
    emb_dict_raw = {i: vec for i, vec in zip(ids, embeddings_pca)}
    
    sums = np.linalg.norm(embeddings_pca, axis=1, keepdims=True)
    sums[sums == 0] = 1 
    vectors_norm = embeddings_pca / sums
    emb_dict_norm = {i: vec for i, vec in zip(ids, vectors_norm)}
    
    return emb_dict_raw, emb_dict_norm, N_COMPONENTS

# --- HELPERS ---
def create_sparse_matrix(interactions, n_users, n_items):
    rows = interactions['u'].values
    cols = interactions['i'].values
    data = np.ones(len(interactions))
    return sparse.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))

def precompute_user_features(df_interactions, items, emb_dict_norm):
    print("Pre-computing User Profiles...")
    item_author_map = dict(zip(items['i'], items['Author']))
    item_publisher_map = dict(zip(items['i'], items['Publisher']))
    
    item_subjects_map = {}
    for _, row in items.iterrows():
        subs = set(row['Subjects'].split(';')) if row['Subjects'] else set()
        item_subjects_map[row['i']] = subs
        
    user_profiles = {}
    user_authors = defaultdict(Counter)
    user_publishers = defaultdict(Counter)
    user_subjects = defaultdict(set)
    
    grouped = df_interactions.groupby('u')['i'].apply(list)
    
    for u, item_list in tqdm.tqdm(grouped.items(), desc="Profiles"):
        # Mean Embedding
        vecs = [emb_dict_norm[i] for i in item_list if i in emb_dict_norm]
        if vecs:
            avg_vec = np.mean(vecs, axis=0)
            norm = np.linalg.norm(avg_vec)
            if norm > 0: avg_vec = avg_vec / norm
            user_profiles[u] = avg_vec
        else:
            dim = len(next(iter(emb_dict_norm.values())))
            user_profiles[u] = np.zeros(dim, dtype=np.float32)
            
        # Metadata
        for i in item_list:
            auth = item_author_map.get(i)
            if auth and auth != 'Unknown': user_authors[u][auth] += 1
            
            pub = item_publisher_map.get(i) # Specific to Ultimate
            if pub and pub != 'Unknown': user_publishers[u][pub] += 1
            
            subs = item_subjects_map.get(i)
            if subs: user_subjects[u].update(subs)
            
    return user_profiles, user_authors, user_publishers, user_subjects, item_author_map, item_publisher_map, item_subjects_map

# --- STEP 2: CREATE TRAINING DATA (CANDIDATES) ---
def create_training_data(interactions, items, emb_dict_raw, emb_dict_norm, emb_dim):
    print("--- STEP 2: CREATE TRAINING DATA ---")
    
    # Split
    interactions['t'] = pd.to_numeric(interactions['t'])
    interactions = interactions.sort_values(['u', 't'])
    interactions["pct_rank"] = interactions.groupby("u")["t"].rank(pct=True, method='dense')
    
    train_df = interactions[interactions["pct_rank"] < 0.8].copy()
    test_df = interactions[interactions["pct_rank"] >= 0.8].copy()
    
    n_users = interactions['u'].max() + 1
    n_items = interactions['i'].max() + 1
    train_csr = create_sparse_matrix(train_df, n_users, n_items)
    
    # Train Base Models on TRAIN split
    print("Training Base ALS (Split)...")
    train_csr_als = train_csr * 80
    model_als = AlternatingLeastSquares(factors=500, regularization=0.001, iterations=20, random_state=42)
    model_als.fit(train_csr_als, show_progress=False)
    
    print("Training Base BM25 (Split)...")
    model_bm25 = BM25Recommender(K=500, K1=2.5, B=0.1)
    model_bm25.fit(train_csr, show_progress=False)
    
    # Profiles on TRAIN split
    user_profiles, user_authors, user_publishers, user_subjects, item_author_map, item_publisher_map, item_subjects_map = \
        precompute_user_features(train_df, items, emb_dict_norm)
        
    # Generate Candidates for TEST users
    test_users = test_df['u'].unique()
    
    # Features List
    batch_size = 100
    out_data = defaultdict(list)
    
    print(f"Generating Training Candidates for {len(test_users)} users...")
    for start in tqdm.tqdm(range(0, len(test_users), batch_size)):
        end = min(start + batch_size, len(test_users))
        batch_users = test_users[start:end]
        
        ids_als, scores_als = model_als.recommend(batch_users, train_csr[batch_users], N=50, filter_already_liked_items=False)
        ids_bm25, scores_bm25 = model_bm25.recommend(batch_users, train_csr[batch_users], N=50, filter_already_liked_items=False)
        
        for idx, user_id in enumerate(batch_users):
            u_cands = {}
            for rank, item_id in enumerate(ids_als[idx]):
                if item_id not in u_cands: u_cands[item_id] = {'als': 0, 'bm25': 0, 'ra': 999, 'rb': 999}
                u_cands[item_id]['als'] = scores_als[idx][rank]
                u_cands[item_id]['ra'] = rank
            for rank, item_id in enumerate(ids_bm25[idx]):
                if item_id not in u_cands: u_cands[item_id] = {'als': 0, 'bm25': 0, 'ra': 999, 'rb': 999}
                u_cands[item_id]['bm25'] = scores_bm25[idx][rank]
                u_cands[item_id]['rb'] = rank
            
            u_profile = user_profiles.get(user_id)
            u_auths = user_authors.get(user_id, Counter())
            u_pubs = user_publishers.get(user_id, Counter())
            u_subs = user_subjects.get(user_id, set())
            
            for item_id, feats in u_cands.items():
                out_data['u'].append(user_id)
                out_data['i'].append(item_id)
                out_data['als_score'].append(feats['als'])
                out_data['bm25_score'].append(feats['bm25'])
                out_data['als_rank'].append(feats['ra'])
                out_data['bm25_rank'].append(feats['rb'])
                
                # Metadata Features
                # PM Sim
                i_emb = emb_dict_norm.get(item_id)
                sim = np.dot(u_profile, i_emb) if (u_profile is not None and i_emb is not None) else 0.0
                out_data['pm_sim'].append(sim)
                
                # Counts
                auth = item_author_map.get(item_id)
                out_data['author_count'].append(u_auths[auth] if auth else 0)
                
                pub = item_publisher_map.get(item_id)
                out_data['publisher_count'].append(u_pubs[pub] if pub else 0)
                
                i_subs = item_subjects_map.get(item_id, set())
                out_data['subject_overlap'].append(len(u_subs.intersection(i_subs)) if (i_subs and u_subs) else 0)
                
                # Top 4 Embeddings (Raw) - Only need 4 for Stacker training
                raw_emb = emb_dict_raw.get(item_id, np.zeros(emb_dim, dtype=np.float32))
                for k in range(4):
                    out_data[f'emb_{k}'].append(raw_emb[k])

    df = pd.DataFrame(out_data)
    
    # Add Labels
    test_truth = set(zip(test_df['u'], test_df['i']))
    df['label'] = [1 if (u, i) in test_truth else 0 for u, i in zip(df['u'], df['i'])]
    
    # Add Ratios (Ultimate Logic)
    # Re-calculate user length from TRAIN split
    user_lens = train_df.groupby('u').size().to_frame('user_len')
    df = df.merge(user_lens, on='u', how='left')
    df['user_len'] = df['user_len'].fillna(1.0)
    
    df['author_ratio'] = df['author_count'] / df['user_len']
    df['subject_ratio'] = df['subject_overlap'] / df['user_len']
    
    return df

# --- STEP 3: TRAIN STACKER ---
def train_stacker(train_df):
    print("--- STEP 3: TRAIN STACKER ---")
    
    # Features from 03_Train_Stacker_Ultimate.py
    base_cols = [
        'als_score', 'bm25_score', 'als_rank', 'bm25_rank', 
        'pm_sim', 
        'author_count', 'subject_overlap',
        'author_ratio', 'subject_ratio' # Ratios included!
    ]
    emb_cols = [f'emb_{i}' for i in range(4)] # Only first 4
    feature_cols = base_cols + emb_cols
    
    X = train_df[feature_cols]
    y = train_df['label']
    
    print(f"Training HistGradientBoostingClassifier on {len(X)} rows...")
    clf = HistGradientBoostingClassifier(
        learning_rate=0.05, 
        max_iter=1000, 
        max_depth=8, # From Ultimate config
        random_state=42, 
        class_weight='balanced',
        early_stopping=True, 
        validation_fraction=0.1, 
        n_iter_no_change=20
    )
    clf.fit(X, y)
    print("Model Trained.")
    return clf, feature_cols

# --- STEP 4: PREDICT FULL ---
def generate_full_predictions(interactions, items, emb_dict_raw, emb_dict_norm, emb_dim, clf, feature_cols):
    print("--- STEP 4: GENERATE FULL PREDICTIONS ---")
    
    # Full fit
    n_users = interactions['u'].max() + 1
    n_items = interactions['i'].max() + 1
    full_csr = create_sparse_matrix(interactions, n_users, n_items)
    
    print("Training Full ALS...")
    full_csr_als = full_csr * 80
    model_als = AlternatingLeastSquares(factors=500, regularization=0.001, iterations=20, random_state=42)
    model_als.fit(full_csr_als, show_progress=False)
    
    print("Training Full BM25...")
    model_bm25 = BM25Recommender(K=500, K1=2.5, B=0.1)
    model_bm25.fit(full_csr, show_progress=False)
    
    # Full Profiles
    user_profiles, user_authors, user_publishers, user_subjects, item_author_map, item_publisher_map, item_subjects_map = \
        precompute_user_features(interactions, items, emb_dict_norm)
        
    # User Lengths (Full for Ratios)
    user_lens_full = interactions.groupby('u').size().to_dict()
    
    # Generate
    target_users = interactions['u'].unique()
    target_users.sort()
    
    submission_rows = []
    batch_size = 1000
    
    print("Ranking Candidates...")
    for start in tqdm.tqdm(range(0, len(target_users), batch_size)):
        end = min(start + batch_size, len(target_users))
        batch_users = target_users[start:end]
        
        ids_als, scores_als = model_als.recommend(batch_users, full_csr[batch_users], N=50, filter_already_liked_items=False)
        ids_bm25, scores_bm25 = model_bm25.recommend(batch_users, full_csr[batch_users], N=50, filter_already_liked_items=False)
        
        # Build Batch DF
        out_data = defaultdict(list)
        
        for idx, user_id in enumerate(batch_users):
            u_len = user_lens_full.get(user_id, 1.0)
            u_cands = {}
            
            for rank, item_id in enumerate(ids_als[idx]):
                if item_id not in u_cands: u_cands[item_id] = {'als': 0, 'bm25': 0, 'ra': 999, 'rb': 999}
                u_cands[item_id]['als'] = scores_als[idx][rank]
                u_cands[item_id]['ra'] = rank
            for rank, item_id in enumerate(ids_bm25[idx]):
                if item_id not in u_cands: u_cands[item_id] = {'als': 0, 'bm25': 0, 'ra': 999, 'rb': 999}
                u_cands[item_id]['bm25'] = scores_bm25[idx][rank]
                u_cands[item_id]['rb'] = rank
                
            u_profile = user_profiles.get(user_id)
            u_auths = user_authors.get(user_id, Counter())
            u_pubs = user_publishers.get(user_id, Counter()) # Included for prediction
            u_subs = user_subjects.get(user_id, set())

            for item_id, feats in u_cands.items():
                out_data['u'].append(user_id)
                out_data['i'].append(item_id)
                out_data['als_score'].append(feats['als'])
                out_data['bm25_score'].append(feats['bm25'])
                out_data['als_rank'].append(feats['ra'])
                out_data['bm25_rank'].append(feats['rb'])
                
                # PM Sim
                i_emb = emb_dict_norm.get(item_id)
                sim = np.dot(u_profile, i_emb) if (u_profile is not None and i_emb is not None) else 0.0
                out_data['pm_sim'].append(sim)
                
                # Metadata
                auth = item_author_map.get(item_id)
                auth_count = u_auths[auth] if auth else 0
                out_data['author_count'].append(auth_count)
                out_data['author_ratio'].append(auth_count / u_len) # Ratio
                
                # Publisher (Not used in features?? Wait, Ultimate used it features?)
                # In 03: base_cols = [..., 'author_count', 'subject_overlap', 'author_ratio', 'subject_ratio']
                # Publisher is NOT in base_cols of 03_Train_Stacker_Ultimate.py. 
                # It WAS calculated in 02, but not seemingly used in 03 training features list.
                # Double check 03 lines 60-65: 'als_score', 'bm25_score', 'als_rank', 'bm25_rank', 'pm_sim', 'author_count', 'subject_overlap', 'author_ratio', 'subject_ratio'.
                # Correct, 'publisher_count' is NOT used. So I don't need to add it to out_data for prediction.
                
                i_subs = item_subjects_map.get(item_id, set())
                sub_overlap = len(u_subs.intersection(i_subs)) if (i_subs and u_subs) else 0
                out_data['subject_overlap'].append(sub_overlap)
                out_data['subject_ratio'].append(sub_overlap / u_len) # Ratio

                # Embeddings (Raw, Top 4)
                raw_emb = emb_dict_raw.get(item_id, np.zeros(emb_dim, dtype=np.float32))
                for k in range(4):
                    out_data[f'emb_{k}'].append(raw_emb[k])
                    
        batch_df = pd.DataFrame(out_data)
        
        if not batch_df.empty:
            # Predict
            probs = clf.predict_proba(batch_df[feature_cols])[:, 1]
            batch_df['score'] = probs
            
            # Rank
            batch_df = batch_df.sort_values(['u', 'score'], ascending=[True, False])
            top_10 = batch_df.groupby('u').head(10)
            
            for user_id, group in top_10.groupby('u'):
                items_str = " ".join(map(str, group['i'].values))
                submission_rows.append(f"{user_id},{items_str}")
                
    return submission_rows

def main():
    print("loading data...")
    items = pd.read_csv(os.path.join(DATA_DIR, 'items.csv'))
    interactions = pd.read_csv(os.path.join(DATA_DIR, 'interactions.csv'))
    
    # 1. Embeddings
    emb_dict_raw, emb_dict_norm, emb_dim = generate_embeddings(items)
    
    # 2. Train Stacker
    # Generate Train Dataset
    train_cands_df = create_training_data(interactions, items, emb_dict_raw, emb_dict_norm, emb_dim)
    # Train
    model_stacker, feature_cols = train_stacker(train_cands_df)
    
    # 3. Predict Ultimate
    lines = generate_full_predictions(interactions, items, emb_dict_raw, emb_dict_norm, emb_dim, model_stacker, feature_cols)
    
    # Save
    print(f"Saving to {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, 'w') as f:
        f.write("user_id,recommendation\n")
        f.write("\n".join(lines))
    print("Done.")

if __name__ == "__main__":
    main()
