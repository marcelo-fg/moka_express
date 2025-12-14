
import pandas as pd
import numpy as np
import ast

def get_bad_examples():
    print("Loading data...")
    # Load data
    try:
        items = pd.read_csv('data/items.csv')
        interactions = pd.read_csv('data/interactions.csv')
        if 'i' not in items.columns: items = items.rename(columns={'item_id': 'i'})
        if 'u' not in interactions.columns: interactions = interactions.rename(columns={'user_id': 'u', 'item_id': 'i'})
        preds = pd.read_csv('submissions/submission_stacking_ultimate.csv')
    except FileNotFoundError:
        try:
            items = pd.read_csv('../../data/items.csv')
            interactions = pd.read_csv('../../data/interactions.csv')
            if 'i' not in items.columns: items = items.rename(columns={'item_id': 'i'})
            if 'u' not in interactions.columns: interactions = interactions.rename(columns={'user_id': 'u', 'item_id': 'i'})
            preds = pd.read_csv('../../submissions/submission_stacking_ultimate.csv')
        except:
            print("Error: Could not find data files.")
            return

    # Mappings
    item_map = items.set_index('i').to_dict('index')

    def get_item_str(iid):
        info = item_map.get(iid, {})
        title = info.get('Title', 'Unknown')
        subjects = info.get('Subjects', '')
        if pd.isna(subjects): subjects = ""
        return f"'{title}' [Subj: {subjects[:30]}...]"

    print("Scanning for 'bad' recommendations (Zero Overlap)...")
    
    # Filter users with consistent history matches to pinpoint misses better
    user_counts = interactions.groupby('u').size()
    # We want users with enough history to establish a pattern
    candidates = user_counts[(user_counts >= 5) & (user_counts <= 30)].index.tolist()
    
    found_count = 0
    np.random.seed(99) # Different seed
    np.random.shuffle(candidates)

    for old_uid in candidates:
        hist_ids = interactions[interactions['u'] == old_uid]['i'].tolist()
        
        # Get Recs
        try:
            if 'user_id' in preds.columns:
                row = preds[preds['user_id'] == old_uid]
            else:
                row = preds[preds['u'] == old_uid]
            
            if row.empty: continue
            
            rec_str = row.iloc[0]['recommendation']
            if isinstance(rec_str, str):
                if '[' in rec_str:
                    rec_ids = ast.literal_eval(rec_str)
                else:
                    rec_ids = [int(x) for x in rec_str.split()]
            else:
                rec_ids = list(rec_str)
            rec_ids = rec_ids[:3] 
            
        except:
            continue

        # Extract Subjects
        hist_subjects = set()
        for iid in hist_ids:
            info = item_map.get(iid, {})
            sub = info.get('Subjects')
            if isinstance(sub, str): 
                # Split slightly better
                parts = [s.strip().lower() for s in sub.replace(',', ';').split(';')]
                hist_subjects.update(parts)
            
        rec_subjects = set()
        for iid in rec_ids:
            info = item_map.get(iid, {})
            sub = info.get('Subjects')
            if isinstance(sub, str): 
                parts = [s.strip().lower() for s in sub.replace(',', ';').split(';')]
                rec_subjects.update(parts)

        # BAD CRITERIA:
        # Zero intersection
        common = hist_subjects.intersection(rec_subjects)
        
        # But allow stopwords overlap if any
        # Let's just look for empty intersection or very low
        
        if len(common) == 0:
            # Additional check: are the topics completely different?
            # e.g. History vs Science
            
            print(f"\nPotential Bad Match - User: {old_uid}")
            print("HISTORY (Last 5):")
            for iid in hist_ids[-5:]:
                print(f" - {get_item_str(iid)}")
            
            print("RECOMMENDATIONS (Top 3):")
            for iid in rec_ids:
                print(f" - {get_item_str(iid)}")
                
            found_count += 1
            if found_count >= 5: break

if __name__ == "__main__":
    get_bad_examples()
