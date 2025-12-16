"""
Moteur de recherche avec support TF-IDF et BM25.
Calcule la similarité entre requêtes et documents et retourne les résultats classés.
"""

import pickle
import math
from pathlib import Path
from typing import List, Tuple, Dict
from abc import ABC, abstractmethod
import numpy as np

from indexer import DocumentPreprocessor


class SearchEngine(ABC):
    """Classe abstraite de base pour les moteurs de recherche."""
    
    def __init__(self, index_path: str = "index.pkl"):
        """
        Initialise le moteur de recherche.
        
        Args:
            index_path: Chemin vers le fichier d'index
        """
        self.index_path = index_path
        self.load_index()
        self.preprocessor = DocumentPreprocessor(language=self.language)
    
    def load_index(self) -> None:
        """Charge l'index depuis le fichier."""
        print(f"📂 Chargement de l'index depuis {self.index_path}...")
        
        with open(self.index_path, 'rb') as f:
            index_data = pickle.load(f)
        
        self.inverted_index = index_data['inverted_index']
        self.doc_lengths = index_data['doc_lengths']
        self.doc_count = index_data['doc_count']
        self.total_terms = index_data['total_terms']
        self.vocabulary = set(index_data['vocabulary'])
        self.avg_doc_length = index_data['avg_doc_length']
        self.documents = index_data['documents']
        self.language = index_data['language']
        
        print(f"✓ Index chargé: {self.doc_count} documents, {len(self.vocabulary)} termes")
    
    def preprocess_query(self, query: str) -> List[str]:
        """
        Prétraite une requête (même pipeline que les documents).
        
        Args:
            query: Requête en langage naturel
            
        Returns:
            Liste de termes prétraités
        """
        return self.preprocessor.preprocess(query)
    
    @abstractmethod
    def calculate_score(self, query_terms: List[str], doc_id: str) -> float:
        """
        Calcule le score de pertinence pour un document.
        
        Args:
            query_terms: Termes de la requête prétraités
            doc_id: Identifiant du document
            
        Returns:
            Score de pertinence
        """
        pass
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Recherche les documents pertinents pour une requête.
        
        Args:
            query: Requête en langage naturel
            top_k: Nombre de résultats à retourner
            
        Returns:
            Liste de (doc_id, score) triée par score décroissant
        """
        # Prétraitement de la requête
        query_terms = self.preprocess_query(query)
        
        if not query_terms:
            return []
        
        # Calcul des scores pour tous les documents pertinents
        scores = {}
        candidate_docs = set()
        
        # Collecte des documents candidats (contenant au moins un terme)
        for term in query_terms:
            if term in self.inverted_index:
                candidate_docs.update(self.inverted_index[term].keys())
        
        # Calcul des scores
        for doc_id in candidate_docs:
            score = self.calculate_score(query_terms, doc_id)
            if score > 0:
                scores[doc_id] = score
        
        # Tri par score décroissant
        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_results[:top_k]
    
    def get_document(self, doc_id: str) -> Dict:
        """Retourne les métadonnées d'un document."""
        return self.documents.get(doc_id, {})


class TFIDFSearchEngine(SearchEngine):
    """Moteur de recherche utilisant TF-IDF avec similarité cosinus."""
    
    def load_index(self) -> None:
        """Charge l'index et la matrice TF-IDF."""
        super().load_index()
        
        with open(self.index_path, 'rb') as f:
            index_data = pickle.load(f)
        
        self.tfidf_matrix = index_data.get('tfidf_matrix', {})
        print(f"✓ Matrice TF-IDF chargée")
    
    def calculate_tf(self, term: str, doc_id: str) -> float:
        """Calcule le TF."""
        freq = self.inverted_index.get(term, {}).get(doc_id, 0)
        doc_length = self.doc_lengths.get(doc_id, 1)
        return freq / doc_length if doc_length > 0 else 0
    
    def calculate_idf(self, term: str) -> float:
        """Calcule l'IDF."""
        df = len(self.inverted_index.get(term, {}))
        if df == 0:
            return 0
        return math.log(self.doc_count / df)
    
    def calculate_score(self, query_terms: List[str], doc_id: str) -> float:
        """
        Calcule la similarité cosinus entre la requête et le document.
        
        Score = sum(TF-IDF_query * TF-IDF_doc) / (||query|| * ||doc||)
        
        Args:
            query_terms: Termes de la requête
            doc_id: Identifiant du document
            
        Returns:
            Score de similarité cosinus
        """
        # Vecteur de la requête (TF-IDF)
        query_vector = {}
        for term in set(query_terms):
            if term in self.vocabulary:
                tf = query_terms.count(term) / len(query_terms)
                idf = self.calculate_idf(term)
                query_vector[term] = tf * idf
        
        if not query_vector:
            return 0
        
        # Produit scalaire
        dot_product = 0
        for term, query_weight in query_vector.items():
            doc_weight = self.tfidf_matrix.get(term, {}).get(doc_id, 0)
            dot_product += query_weight * doc_weight
        
        # Normes
        query_norm = math.sqrt(sum(w**2 for w in query_vector.values()))
        
        # Norme du document
        doc_weights = []
        for term in self.vocabulary:
            if doc_id in self.tfidf_matrix.get(term, {}):
                doc_weights.append(self.tfidf_matrix[term][doc_id])
        
        doc_norm = math.sqrt(sum(w**2 for w in doc_weights)) if doc_weights else 0
        
        # Similarité cosinus
        if query_norm == 0 or doc_norm == 0:
            return 0
        
        return dot_product / (query_norm * doc_norm)


class BM25SearchEngine(SearchEngine):
    """Moteur de recherche utilisant BM25."""
    
    def __init__(self, index_path: str = "index.pkl", k1: float = 1.5, b: float = 0.75):
        """
        Initialise le moteur BM25.
        
        Args:
            index_path: Chemin vers le fichier d'index
            k1: Paramètre de saturation
            b: Paramètre de normalisation de longueur
        """
        self.k1 = k1
        self.b = b
        super().__init__(index_path)
    
    def load_index(self) -> None:
        """Charge l'index et la matrice BM25."""
        super().load_index()
        
        with open(self.index_path, 'rb') as f:
            index_data = pickle.load(f)
        
        self.bm25_matrix = index_data.get('bm25_matrix', {})
        print(f"✓ Matrice BM25 chargée")
    
    def calculate_idf(self, term: str) -> float:
        """Calcule l'IDF pour BM25."""
        df = len(self.inverted_index.get(term, {}))
        N = self.doc_count
        
        numerator = N - df + 0.5
        denominator = df + 0.5
        
        return math.log(numerator / denominator + 1)
    
    def calculate_bm25_term(self, term: str, doc_id: str) -> float:
        """Calcule le score BM25 pour un terme."""
        freq = self.inverted_index.get(term, {}).get(doc_id, 0)
        
        if freq == 0:
            return 0
        
        doc_length = self.doc_lengths.get(doc_id, 0)
        idf = self.calculate_idf(term)
        
        length_norm = 1 - self.b + self.b * (doc_length / self.avg_doc_length)
        numerator = freq * (self.k1 + 1)
        denominator = freq + self.k1 * length_norm
        
        return idf * (numerator / denominator)
    
    def calculate_score(self, query_terms: List[str], doc_id: str) -> float:
        """
        Calcule le score BM25 pour un document.
        
        Score = sum(BM25(term, doc)) pour tous les termes de la requête
        
        Args:
            query_terms: Termes de la requête
            doc_id: Identifiant du document
            
        Returns:
            Score BM25
        """
        score = 0
        
        for term in set(query_terms):
            if term in self.vocabulary:
                # Utilise la matrice pré-calculée si disponible
                if term in self.bm25_matrix and doc_id in self.bm25_matrix[term]:
                    score += self.bm25_matrix[term][doc_id]
                else:
                    score += self.calculate_bm25_term(term, doc_id)
        
        return score


def demo_search():
    """Fonction de démonstration du moteur de recherche."""
    
    print("=" * 70)
    print("DÉMONSTRATION - Moteur de Recherche")
    print("=" * 70)
    
    # Vérification de l'existence de l'index
    if not Path("index.pkl").exists():
        print("\n⚠️  Index non trouvé!")
        print("Exécutez d'abord:")
        print("  1. python crawler.py")
        print("  2. python indexer.py")
        return
    
    # Requêtes de test
    test_queries = [
        "intelligence artificielle apprentissage automatique",
        "histoire guerre mondiale",
        "univers espace galaxie",
        "philosophie pensée socrate",
        "art peinture musée"
    ]
    
    print("\n🔍 Test avec TF-IDF (similarité cosinus)")
    print("-" * 70)
    
    tfidf_engine = TFIDFSearchEngine()
    
    for query in test_queries[:2]:  # Teste 2 requêtes
        print(f"\nRequête: '{query}'")
        results = tfidf_engine.search(query, top_k=5)
        
        if results:
            for rank, (doc_id, score) in enumerate(results, 1):
                doc = tfidf_engine.get_document(doc_id)
                print(f"  {rank}. [{score:.4f}] {doc.get('title', 'N/A')}")
        else:
            print("  Aucun résultat trouvé.")
    
    print("\n" + "=" * 70)
    print("🔍 Test avec BM25")
    print("-" * 70)
    
    bm25_engine = BM25SearchEngine()
    
    for query in test_queries[:2]:  # Teste 2 requêtes
        print(f"\nRequête: '{query}'")
        results = bm25_engine.search(query, top_k=5)
        
        if results:
            for rank, (doc_id, score) in enumerate(results, 1):
                doc = bm25_engine.get_document(doc_id)
                print(f"  {rank}. [{score:.4f}] {doc.get('title', 'N/A')}")
        else:
            print("  Aucun résultat trouvé.")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    demo_search()
