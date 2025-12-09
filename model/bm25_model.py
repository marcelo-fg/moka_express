"""
BM25 Recommender Model - Production Code

Ce module contient le modèle BM25 optimisé pour la production.
À utiliser dans le frontend pour générer des recommandations.
"""

import pandas as pd
import numpy as np
import scipy.sparse as sparse
from implicit.nearest_neighbours import BM25Recommender
import os
from pathlib import Path

class BM25RecommenderModel:
    """
    Wrapper pour le modèle BM25Recommender avec les hyperparamètres optimisés.
    
    Hyperparamètres optimisés (Score Kaggle: 0.15989):
        K = 1000   - Nombre de voisins
        K1 = 2.0   - Saturation BM25
        B = 0.2    - Normalisation de longueur
    """
    
    def __init__(self, K=1000, K1=2.0, B=0.2):
        """
        Initialise le modèle BM25.
        
        Args:
            K (int): Nombre de voisins pour la recherche des plus proches
            K1 (float): Paramètre de saturation BM25
            B (float): Paramètre de normalisation de longueur
        """
        self.K = K
        self.K1 = K1
        self.B = B
        self.model = None
        self.train_matrix = None
        self.n_users = None
        self.n_items = None
        
    def load_data(self, interactions_path):
        """
        Charge les données d'interactions depuis un fichier CSV.
        
        Args:
            interactions_path (str): Chemin vers le fichier interactions.csv
            
        Returns:
            tuple: (n_users, n_items, n_interactions)
        """
        if not os.path.exists(interactions_path):
            raise FileNotFoundError(f"Fichier non trouvé: {interactions_path}")
        
        interactions = pd.read_csv(interactions_path)
        self.n_users = interactions['u'].max() + 1
        self.n_items = interactions['i'].max() + 1
        n_interactions = len(interactions)
        
        # Création de la matrice sparse CSR
        rows = interactions['u'].values
        cols = interactions['i'].values
        data = np.ones(len(interactions))
        
        self.train_matrix = sparse.csr_matrix(
            (data, (rows, cols)), 
            shape=(self.n_users, self.n_items)
        )
        
        return self.n_users, self.n_items, n_interactions
    
    def fit(self):
        """
        Entraîne le modèle BM25 sur les données chargées.
        
        Raises:
            ValueError: Si les données n'ont pas été chargées
        """
        if self.train_matrix is None:
            raise ValueError("Chargez d'abord les données avec load_data()")
        
        self.model = BM25Recommender(K=self.K, K1=self.K1, B=self.B)
        self.model.fit(self.train_matrix)
        
    def recommend(self, user_ids, N=10, filter_already_liked=False):
        """
        Génère des recommandations pour une liste d'utilisateurs.
        
        Args:
            user_ids (list): Liste des IDs utilisateurs
            N (int): Nombre de recommandations par utilisateur
            filter_already_liked (bool): Si True, exclut les items déjà likés
            
        Returns:
            tuple: (item_ids, scores) - Arrays 2D de shape (len(user_ids), N)
        """
        if self.model is None:
            raise ValueError("Entraînez d'abord le modèle avec fit()")
        
        # Convertir en liste si c'est un seul utilisateur
        if isinstance(user_ids, int):
            user_ids = [user_ids]
        
        ids, scores = self.model.recommend(
            user_ids,
            self.train_matrix[user_ids],
            N=N,
            filter_already_liked_items=filter_already_liked
        )
        
        return ids, scores
    
    def get_model_info(self):
        """
        Retourne les informations sur le modèle.
        
        Returns:
            dict: Informations sur le modèle et les données
        """
        return {
            'hyperparameters': {
                'K': self.K,
                'K1': self.K1,
                'B': self.B
            },
            'data_info': {
                'n_users': self.n_users,
                'n_items': self.n_items,
                'density': (self.train_matrix.nnz / (self.n_users * self.n_items) * 100) 
                          if self.n_users and self.n_items else 0
            },
            'is_trained': self.model is not None
        }


def create_default_model(data_dir=None):
    """
    Crée une instance du modèle avec les paramètres optimisés par défaut.
    
    Args:
        data_dir (str, optional): Répertoire contenant les données.
                                  Par défaut: ../data/
    
    Returns:
        BM25RecommenderModel: Instance du modèle configurée
    """
    if data_dir is None:
        # Chemin par défaut relatif au répertoire model/
        data_dir = Path(__file__).parent.parent / 'data'
    
    model = BM25RecommenderModel(K=1000, K1=2.0, B=0.2)
    
    interactions_path = Path(data_dir) / 'interactions.csv'
    if interactions_path.exists():
        model.load_data(str(interactions_path))
        model.fit()
        print(f"[SUCCESS] Modèle chargé et entraîné avec succès")
        print(f"          {model.n_users} utilisateurs, {model.n_items} items")
    else:
        print(f"[WARNING] Fichier de données non trouvé: {interactions_path}")
    
    return model


if __name__ == "__main__":
    # Test du modèle
    print("Test du modèle BM25...")
    
    # Créer et charger le modèle
    model = create_default_model()
    
    # Afficher les infos
    info = model.get_model_info()
    print(f"\nInformations du modèle:")
    print(f"  Hyperparamètres: K={info['hyperparameters']['K']}, "
          f"K1={info['hyperparameters']['K1']}, B={info['hyperparameters']['B']}")
    print(f"  Données: {info['data_info']['n_users']} users, "
          f"{info['data_info']['n_items']} items")
    print(f"  Densité: {info['data_info']['density']:.4f}%")
    
    # Test de recommandation
    if model.model is not None:
        test_users = [0, 1, 2]
        ids, scores = model.recommend(test_users, N=5)
        print(f"\nTest de recommandation pour les utilisateurs {test_users}:")
        for i, user_id in enumerate(test_users):
            print(f"  User {user_id}: Items {ids[i].tolist()} "
                  f"(scores: {scores[i].tolist()})")
