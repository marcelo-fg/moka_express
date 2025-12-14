
import pandas as pd
import numpy as np
import os
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '../../../01_Kaggle-data-original')
ITEMS_FILE = os.path.join(DATA_DIR, 'items.csv')
EMBEDDINGS_FILE = os.path.join(BASE_DIR, 'items_embeddings_pca32.csv')

MODEL_NAME = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
N_COMPONENTS = 32

def main():
    print("--- STEP 1: GENERATE CONTENT EMBEDDINGS (ULTIMATE) ---")
    
    # 1. Load Items
    print(f"Loading {ITEMS_FILE}...")
    items = pd.read_csv(ITEMS_FILE)
    items['Subjects'] = items['Subjects'].fillna('')
    items['Title'] = items['Title'].fillna('')
    
    # 2. Text Preparation
    print("Preparing text (Title + Subjects)...")
    items['text_blob'] = items['Title'] + ". " + items['Subjects']
    
    # Sort by ID
    items = items.sort_values('i')
    texts = items['text_blob'].tolist()
    
    # 3. Encode
    print(f"Loading Model {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    
    print(f"Encoding {len(texts)} items...")
    embeddings = model.encode(texts, show_progress_bar=True)
    
    print(f"Original shape: {embeddings.shape}")
    
    # 4. Dimension Reduction (PCA)
    print(f"Reducing dimensions to {N_COMPONENTS} with PCA...")
    pca = PCA(n_components=N_COMPONENTS, random_state=42)
    embeddings_pca = pca.fit_transform(embeddings)
    
    explained_var = np.sum(pca.explained_variance_ratio_)
    print(f"Reduced shape: {embeddings_pca.shape}")
    print(f"Explained Variance retained: {explained_var:.2%}")
    
    # 5. Save
    print(f"Saving to {EMBEDDINGS_FILE}...")
    
    # Create DataFrame for CSV
    cols = [f'emb_{k}' for k in range(N_COMPONENTS)]
    df_emb = pd.DataFrame(embeddings_pca, columns=cols)
    df_emb['i'] = items['i'].values
    
    # Reorder to put 'i' first
    cols = ['i'] + cols
    df_emb = df_emb[cols]
    
    df_emb.to_csv(EMBEDDINGS_FILE, index=False)
        
    print("Done.")

if __name__ == "__main__":
    main()
