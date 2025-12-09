"""
Model Package - BM25 Recommender System

Ce package contient le modèle de recommandation BM25 optimisé.
"""

from .bm25_model import BM25RecommenderModel, create_default_model

__all__ = ['BM25RecommenderModel', 'create_default_model']
