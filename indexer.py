"""
Module d'indexation pour le moteur de recherche.
Implémente le prétraitement, l'index inversé, TF-IDF et BM25.
"""

import json
import pickle
import re
import math
from pathlib import Path
from typing import Dict, List, Set, Tuple
from collections import defaultdict, Counter
import numpy as np

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem.snowball import SnowballStemmer
except ImportError:
    print("NLTK non installé. Exécutez: pip install nltk")
    raise


class DocumentPreprocessor:
    """Prétraitement des documents: tokenization, normalisation, stemming."""
    
    def __init__(self, language: str = 'french'):
        """
        Initialise le préprocesseur.
        
        Args:
            language: Langue pour le stemming et les stop words ('french' ou 'english')
        """
        self.language = language
        
        # Téléchargement des ressources NLTK si nécessaire
        try:
            self.stop_words = set(stopwords.words(language))
        except LookupError:
            print("Téléchargement des stop words NLTK...")
            nltk.download('stopwords', quiet=True)
            self.stop_words = set(stopwords.words(language))
        
        # Initialisation du stemmer
        self.stemmer = SnowballStemmer(language)
        
        # Pattern pour la tokenization
        self.token_pattern = re.compile(r'\b[a-zàâäéèêëïîôùûüÿæœç]+\b', re.IGNORECASE)
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize le texte.
        
        Args:
            text: Texte à tokenizer
            
        Returns:
            Liste de tokens
        """
        return self.token_pattern.findall(text.lower())
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Supprime les stop words.
        
        Args:
            tokens: Liste de tokens
            
        Returns:
            Liste de tokens sans stop words
        """
        return [token for token in tokens if token not in self.stop_words]
    
    def stem_tokens(self, tokens: List[str]) -> List[str]:
        """
        Applique le stemming aux tokens.
        
        Args:
            tokens: Liste de tokens
            
        Returns:
            Liste de tokens stemmés
        """
        return [self.stemmer.stem(token) for token in tokens]
    
    def preprocess(self, text: str, use_stemming: bool = True) -> List[str]:
        """
        Pipeline complet de prétraitement.
        
        Args:
            text: Texte à prétraiter
            use_stemming: Appliquer le stemming
            
        Returns:
            Liste de tokens prétraités
        """
        # Tokenization
        tokens = self.tokenize(text)
        
        # Suppression des stop words
        tokens = self.remove_stopwords(tokens)
        
        # Stemming
        if use_stemming:
            tokens = self.stem_tokens(tokens)
        
        return tokens


class InvertedIndex:
    """Index inversé: terme -> {doc_id: fréquence}"""
    
    def __init__(self):
        """Initialise l'index inversé."""
        self.index: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.doc_lengths: Dict[str, int] = {}
        self.doc_count: int = 0
        self.total_terms: int = 0
        self.vocabulary: Set[str] = set()
    
    def add_document(self, doc_id: str, tokens: List[str]) -> None:
        """
        Ajoute un document à l'index.
        
        Args:
            doc_id: Identifiant du document
            tokens: Liste de tokens du document
        """
        # Calcul des fréquences des termes
        term_freq = Counter(tokens)
        
        # Mise à jour de l'index inversé
        for term, freq in term_freq.items():
            self.index[term][doc_id] = freq
            self.vocabulary.add(term)
        
        # Longueur du document (nombre de tokens)
        self.doc_lengths[doc_id] = len(tokens)
        self.doc_count += 1
        self.total_terms += len(tokens)
    
    def get_term_frequency(self, term: str, doc_id: str) -> int:
        """Retourne la fréquence d'un terme dans un document."""
        return self.index.get(term, {}).get(doc_id, 0)
    
    def get_document_frequency(self, term: str) -> int:
        """Retourne le nombre de documents contenant un terme."""
        return len(self.index.get(term, {}))
    
    def get_avg_doc_length(self) -> float:
        """Retourne la longueur moyenne des documents."""
        if self.doc_count == 0:
            return 0
        return self.total_terms / self.doc_count


class TFIDFCalculator:
    """Calcul des poids TF-IDF."""
    
    def __init__(self, inverted_index: InvertedIndex):
        """
        Initialise le calculateur TF-IDF.
        
        Args:
            inverted_index: Index inversé
        """
        self.index = inverted_index
        self.tfidf_matrix: Dict[str, Dict[str, float]] = {}
        
    def calculate_tf(self, term: str, doc_id: str) -> float:
        """
        Calcule le Term Frequency.
        
        Args:
            term: Terme
            doc_id: Identifiant du document
            
        Returns:
            TF(term, doc)
        """
        freq = self.index.get_term_frequency(term, doc_id)
        doc_length = self.index.doc_lengths.get(doc_id, 1)
        return freq / doc_length if doc_length > 0 else 0
    
    def calculate_idf(self, term: str) -> float:
        """
        Calcule l'Inverse Document Frequency.
        
        Args:
            term: Terme
            
        Returns:
            IDF(term) = log(N / DF(term))
        """
        df = self.index.get_document_frequency(term)
        if df == 0:
            return 0
        return math.log(self.index.doc_count / df)
    
    def calculate_tfidf(self, term: str, doc_id: str) -> float:
        """
        Calcule le score TF-IDF.
        
        Args:
            term: Terme
            doc_id: Identifiant du document
            
        Returns:
            TF-IDF(term, doc) = TF * IDF
        """
        tf = self.calculate_tf(term, doc_id)
        idf = self.calculate_idf(term)
        return tf * idf
    
    def build_tfidf_matrix(self) -> None:
        """Construit la matrice TF-IDF pour tous les documents."""
        print("Calcul de la matrice TF-IDF...")
        
        for term in self.index.vocabulary:
            self.tfidf_matrix[term] = {}
            for doc_id in self.index.index[term].keys():
                tfidf_score = self.calculate_tfidf(term, doc_id)
                if tfidf_score > 0:
                    self.tfidf_matrix[term][doc_id] = tfidf_score
        
        print(f"✓ Matrice TF-IDF construite: {len(self.tfidf_matrix)} termes")


class BM25Calculator:
    """Calcul des scores BM25."""
    
    def __init__(self, inverted_index: InvertedIndex, k1: float = 1.5, b: float = 0.75):
        """
        Initialise le calculateur BM25.
        
        Args:
            inverted_index: Index inversé
            k1: Paramètre de saturation des fréquences (défaut: 1.5)
            b: Paramètre de normalisation de longueur (défaut: 0.75)
        """
        self.index = inverted_index
        self.k1 = k1
        self.b = b
        self.avg_doc_length = inverted_index.get_avg_doc_length()
        self.bm25_matrix: Dict[str, Dict[str, float]] = {}
    
    def calculate_idf(self, term: str) -> float:
        """
        Calcule l'IDF pour BM25.
        
        Args:
            term: Terme
            
        Returns:
            IDF BM25 = log((N - DF + 0.5) / (DF + 0.5))
        """
        df = self.index.get_document_frequency(term)
        N = self.index.doc_count
        
        numerator = N - df + 0.5
        denominator = df + 0.5
        
        return math.log(numerator / denominator + 1)  # +1 pour éviter log(0)
    
    def calculate_bm25(self, term: str, doc_id: str) -> float:
        """
        Calcule le score BM25 pour un terme dans un document.
        
        Args:
            term: Terme
            doc_id: Identifiant du document
            
        Returns:
            Score BM25
        """
        # Fréquence du terme dans le document
        freq = self.index.get_term_frequency(term, doc_id)
        
        if freq == 0:
            return 0
        
        # Longueur du document
        doc_length = self.index.doc_lengths.get(doc_id, 0)
        
        # IDF
        idf = self.calculate_idf(term)
        
        # Normalisation de longueur
        length_norm = 1 - self.b + self.b * (doc_length / self.avg_doc_length)
        
        # Score BM25
        numerator = freq * (self.k1 + 1)
        denominator = freq + self.k1 * length_norm
        
        return idf * (numerator / denominator)
    
    def build_bm25_matrix(self) -> None:
        """Construit la matrice BM25 pour tous les documents."""
        print("Calcul de la matrice BM25...")
        
        for term in self.index.vocabulary:
            self.bm25_matrix[term] = {}
            for doc_id in self.index.index[term].keys():
                bm25_score = self.calculate_bm25(term, doc_id)
                if bm25_score > 0:
                    self.bm25_matrix[term][doc_id] = bm25_score
        
        print(f"✓ Matrice BM25 construite: {len(self.bm25_matrix)} termes")


class Indexer:
    """Classe principale pour l'indexation des documents."""
    
    def __init__(self, docs_dir: str = "data/documents", language: str = 'french'):
        """
        Initialise l'indexeur.
        
        Args:
            docs_dir: Répertoire contenant les documents JSON
            language: Langue pour le prétraitement
        """
        self.docs_dir = Path(docs_dir)
        self.language = language
        self.preprocessor = DocumentPreprocessor(language)
        self.inverted_index = InvertedIndex()
        self.tfidf_calculator = None
        self.bm25_calculator = None
        self.documents: Dict[str, Dict] = {}
    
    def load_documents(self) -> None:
        """Charge tous les documents JSON du répertoire."""
        print(f"\n📁 Chargement des documents depuis {self.docs_dir}...")
        
        json_files = list(self.docs_dir.glob("*.json"))
        print(f"Trouvé {len(json_files)} fichiers JSON")
        
        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    doc = json.load(f)
                    self.documents[doc['id']] = doc
            except Exception as e:
                print(f"Erreur lors du chargement de {json_file}: {e}")
        
        print(f"✓ {len(self.documents)} documents chargés")
    
    def build_index(self) -> None:
        """Construit l'index inversé à partir des documents."""
        print("\n🔨 Construction de l'index inversé...")
        
        for doc_id, doc in self.documents.items():
            # Prétraitement du contenu
            tokens = self.preprocessor.preprocess(doc['content'])
            
            # Ajout à l'index
            self.inverted_index.add_document(doc_id, tokens)
        
        print(f"✓ Index inversé construit")
        print(f"  - {self.inverted_index.doc_count} documents indexés")
        print(f"  - {len(self.inverted_index.vocabulary)} termes uniques")
        print(f"  - Longueur moyenne: {self.inverted_index.get_avg_doc_length():.1f} tokens")
    
    def calculate_weights(self, use_bm25: bool = True) -> None:
        """
        Calcule les poids TF-IDF et BM25.
        
        Args:
            use_bm25: Calculer également BM25 (bonus)
        """
        # Calcul TF-IDF
        self.tfidf_calculator = TFIDFCalculator(self.inverted_index)
        self.tfidf_calculator.build_tfidf_matrix()
        
        # Calcul BM25 (bonus)
        if use_bm25:
            self.bm25_calculator = BM25Calculator(self.inverted_index)
            self.bm25_calculator.build_bm25_matrix()
    
    def save_index(self, output_file: str = "index.pkl") -> None:
        """
        Sauvegarde l'index et les données associées.
        
        Args:
            output_file: Nom du fichier de sortie
        """
        print(f"\n💾 Sauvegarde de l'index dans {output_file}...")
        
        index_data = {
            'inverted_index': dict(self.inverted_index.index),
            'doc_lengths': self.inverted_index.doc_lengths,
            'doc_count': self.inverted_index.doc_count,
            'total_terms': self.inverted_index.total_terms,
            'vocabulary': list(self.inverted_index.vocabulary),
            'avg_doc_length': self.inverted_index.get_avg_doc_length(),
            'tfidf_matrix': self.tfidf_calculator.tfidf_matrix if self.tfidf_calculator else {},
            'bm25_matrix': self.bm25_calculator.bm25_matrix if self.bm25_calculator else {},
            'documents': self.documents,
            'language': self.language,
            'metadata': {
                'created_at': str(Path(output_file).stat().st_mtime) if Path(output_file).exists() else 'N/A',
                'num_documents': len(self.documents),
                'vocabulary_size': len(self.inverted_index.vocabulary)
            }
        }
        
        with open(output_file, 'wb') as f:
            pickle.dump(index_data, f)
        
        print(f"✓ Index sauvegardé avec succès")
    
    def get_statistics(self) -> Dict:
        """Retourne les statistiques de l'index."""
        return {
            'num_documents': self.inverted_index.doc_count,
            'vocabulary_size': len(self.inverted_index.vocabulary),
            'total_terms': self.inverted_index.total_terms,
            'avg_doc_length': self.inverted_index.get_avg_doc_length(),
            'language': self.language
        }


def main():
    """Fonction principale pour exécuter l'indexation."""
    
    print("=" * 70)
    print("MODULE D'INDEXATION - Mini-Moteur de Recherche")
    print("=" * 70)
    
    # Initialisation de l'indexeur
    indexer = Indexer(docs_dir="data/documents", language='french')
    
    # Chargement des documents
    indexer.load_documents()
    
    if len(indexer.documents) == 0:
        print("\n⚠️  Aucun document trouvé!")
        print("Exécutez d'abord: python crawler.py")
        return
    
    # Construction de l'index
    indexer.build_index()
    
    # Calcul des poids TF-IDF et BM25
    indexer.calculate_weights(use_bm25=True)
    
    # Sauvegarde de l'index
    indexer.save_index("index.pkl")
    
    # Affichage des statistiques
    stats = indexer.get_statistics()
    print("\n" + "=" * 70)
    print("STATISTIQUES DE L'INDEX")
    print("=" * 70)
    print(f"Nombre de documents: {stats['num_documents']}")
    print(f"Taille du vocabulaire: {stats['vocabulary_size']}")
    print(f"Total de termes: {stats['total_terms']}")
    print(f"Longueur moyenne (tokens/doc): {stats['avg_doc_length']:.1f}")
    print(f"Langue: {stats['language']}")
    print("=" * 70)
    print("\n✅ Indexation terminée avec succès!")


if __name__ == "__main__":
    main()
