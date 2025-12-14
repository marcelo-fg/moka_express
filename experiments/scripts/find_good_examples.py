
import pandas as pd
import numpy as np
from collections import Counter
import ast

def get_good_examples():
    print("Loading data...")
    # Load data
    try:
        items = pd.read_csv('data/items.csv')
        interactions = pd.read_csv('data/interactions.csv')
        # Fix column names to match standard u, i if needed, or user_id, item_id
        # Based on previous context, items has 'i', interactions has 'u', 'i'
        if 'i' not in items.columns: items = items.rename(columns={'item_id': 'i'})
        if 'u' not in interactions.columns: interactions = interactions.rename(columns={'user_id': 'u', 'item_id': 'i'})
        
        preds = pd.read_csv('submissions/submission_stacking_ultimate.csv')
    except FileNotFoundError:
        # Fallback for paths
        items = pd.read_csv('../../data/items.csv')
        interactions = pd.read_csv('../../data/interactions.csv')
        if 'i' not in items.columns: items = items.rename(columns={'item_id': 'i'})
        if 'u' not in interactions.columns: interactions = interactions.rename(columns={'user_id': 'u', 'item_id': 'i'})
        preds = pd.read_csv('../../submissions/submission_stacking_ultimate.csv')

    # Mappings
    item_map = items.set_index('i').to_dict('index')

    def get_item_str(iid):
        info = item_map.get(iid, {})
        title = info.get('Title', 'Unknown')
        subjects = info.get('Subjects', '')
        if pd.isna(subjects): subjects = ""
        # Truncate subjects
        return f"'{title}' (Subj: {subjects[:40]}...)"

    print("Analyzing users...")
    
    # Filter users with decent history
    user_counts = interactions.groupby('u').size()
    candidates = user_counts[(user_counts >= 5) & (user_counts <= 20)].index.tolist()
    
    found_count = 0
    
    # Shuffle candidates to get random good ones
    np.random.seed(42)
    np.random.shuffle(candidates)

    for old_uid in candidates:
        # The submission file might use formatted IDs or just ints. 
        # interactions 'u' are ints. 
        # Let's check a few.
        
        # Get History
        hist_ids = interactions[interactions['u'] == old_uid]['i'].tolist()
        
        # Get Recs
        # Submission format: user_id, 0 1 2 3 4 ...
        try:
            # check if user_id column exists
            if 'user_id' in preds.columns:
                row = preds[preds['user_id'] == old_uid]
            else:
                row = preds[preds['u'] == old_uid]
                
            if row.empty: continue
            
            # Rec string "[123, 456, ...]" or "123 456"
            rec_str = row.iloc[0]['recommendation'] # Adjust column name if needed
            if isinstance(rec_str, str):
                if '[' in rec_str:
                    rec_ids = ast.literal_eval(rec_str)
                else:
                    rec_ids = [int(x) for x in rec_str.split()]
            else:
                rec_ids = list(rec_str)
            
            rec_ids = rec_ids[:3] # Look at top 3
            
        except Exception as e:
            # print(f"Error parse: {e}")
            continue

        # Analyze Content Overlap
        hist_subjects = []
        hist_authors = []
        for iid in hist_ids:
            info = item_map.get(iid, {})
            sub = info.get('Subjects')
            auth = info.get('Author')
            if isinstance(sub, str): hist_subjects.extend([s.strip().lower() for s in sub.replace(',', ' ').split()])
            if isinstance(auth, str): hist_authors.append(auth.lower())
            
        rec_subjects = []
        rec_authors = []
        for iid in rec_ids:
            info = item_map.get(iid, {})
            sub = info.get('Subjects')
            auth = info.get('Author')
            if isinstance(sub, str): rec_subjects.extend([s.strip().lower() for s in sub.replace(',', ' ').split()])
            if isinstance(auth, str): rec_authors.append(auth.lower())

        # Scoring logic
        common_subj = set(hist_subjects) & set(rec_subjects)
        common_auth = set(hist_authors) & set(rec_authors)
        
        # We want meaningful matches
        if len(common_subj) > 2 or len(common_auth) > 0:
            print(f"\nUser: {old_uid}")
            print("HISTORY (Last 3):")
            for iid in hist_ids[-3:]:
                print(f" - {get_item_str(iid)}")
            
            print("RECOMMENDATIONS (Top 3):")
            for iid in rec_ids:
                print(f" - {get_item_str(iid)}")
                
            print(f"Overlap: Subj={list(common_subj)[:3]}, Auth={list(common_auth)}")
            
            found_count += 1
            if found_count >= 5: break

if __name__ == "__main__":
    get_good_examples()
