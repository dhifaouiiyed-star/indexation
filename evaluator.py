"""
Module d'évaluation du moteur de recherche.
Calcule les métriques de performance: Précision, Rappel, F-mesure, MAP, MRR.
"""

import csv
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from pathlib import Path
import matplotlib.pyplot as plt

from search_engine import TFIDFSearchEngine, BM25SearchEngine


class SearchEvaluator:
    """Évalue les performances d'un moteur de recherche."""
    
    def __init__(self, ground_truth_file: str = "ground_truth.csv"):
        """
        Initialise l'évaluateur.
        
        Args:
            ground_truth_file: Fichier CSV contenant les jugements de pertinence
        """
        self.ground_truth_file = ground_truth_file
        self.ground_truth = self.load_ground_truth()
        self.queries = list(self.ground_truth.keys())
    
    def load_ground_truth(self) -> Dict[str, Dict[str, int]]:
        """
        Charge les jugements de pertinence depuis le fichier CSV.
        
        Returns:
            {query: {doc_id: relevance}}
        """
        ground_truth = {}
        
        with open(self.ground_truth_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                query = row['query']
                doc_id = row['document_id']
                relevance = int(row['relevance'])
                
                if query not in ground_truth:
                    ground_truth[query] = {}
                
                ground_truth[query][doc_id] = relevance
        
        return ground_truth
    
    def calculate_precision_at_k(self, results: List[str], relevant: set, k: int = None) -> float:
        """
        Calcule la précision à K.
        
        Args:
            results: Liste ordonnée de doc_ids retournés
            relevant: Ensemble de doc_ids pertinents
            k: Nombre de résultats à considérer (None = tous)
            
        Returns:
            Précision@K
        """
        if k:
            results = results[:k]
        
        if not results:
            return 0.0
        
        relevant_retrieved = sum(1 for doc_id in results if doc_id in relevant)
        return relevant_retrieved / len(results)
    
    def calculate_recall_at_k(self, results: List[str], relevant: set, k: int = None) -> float:
        """
        Calcule le rappel à K.
        
        Args:
            results: Liste ordonnée de doc_ids retournés
            relevant: Ensemble de doc_ids pertinents
            k: Nombre de résultats à considérer (None = tous)
            
        Returns:
            Rappel@K
        """
        if k:
            results = results[:k]
        
        if not relevant:
            return 0.0
        
        relevant_retrieved = sum(1 for doc_id in results if doc_id in relevant)
        return relevant_retrieved / len(relevant)
    
    def calculate_f_measure(self, precision: float, recall: float) -> float:
        """
        Calcule la F-mesure.
        
        Args:
            precision: Précision
            recall: Rappel
            
        Returns:
            F-mesure
        """
        if precision + recall == 0:
            return 0.0
        return 2 * (precision * recall) / (precision + recall)
    
    def calculate_average_precision(self, results: List[str], relevant: set) -> float:
        """
        Calcule l'Average Precision (AP).
        
        Args:
            results: Liste ordonnée de doc_ids retournés
            relevant: Ensemble de doc_ids pertinents
            
        Returns:
            Average Precision
        """
        if not relevant:
            return 0.0
        
        precision_sum = 0.0
        relevant_count = 0
        
        for i, doc_id in enumerate(results, 1):
            if doc_id in relevant:
                relevant_count += 1
                precision_at_i = relevant_count / i
                precision_sum += precision_at_i
        
        return precision_sum / len(relevant) if len(relevant) > 0 else 0.0
    
    def calculate_reciprocal_rank(self, results: List[str], relevant: set) -> float:
        """
        Calcule le Reciprocal Rank (RR).
        
        Args:
            results: Liste ordonnée de doc_ids retournés
            relevant: Ensemble de doc_ids pertinents
            
        Returns:
            Reciprocal Rank
        """
        for i, doc_id in enumerate(results, 1):
            if doc_id in relevant:
                return 1.0 / i
        
        return 0.0
    
    def evaluate_query(self, engine, query: str, k_values: List[int] = [5, 10]) -> Dict:
        """
        Évalue une requête.
        
        Args:
            engine: Moteur de recherche
            query: Requête à évaluer
            k_values: Valeurs de K pour Precision@K et Recall@K
            
        Returns:
            Dictionnaire des métriques
        """
        # Récupération des documents pertinents
        relevant_docs = self.ground_truth.get(query, {})
        relevant_set = {doc_id for doc_id, rel in relevant_docs.items() if rel == 1}
        
        # Recherche
        results = engine.search(query, top_k=max(k_values) if k_values else 100)
        result_ids = [doc_id for doc_id, score in results]
        
        # Calcul des métriques
        metrics = {}
        
        # Précision, Rappel, F-mesure (tous les résultats)
        precision = self.calculate_precision_at_k(result_ids, relevant_set)
        recall = self.calculate_recall_at_k(result_ids, relevant_set)
        f_measure = self.calculate_f_measure(precision, recall)
        
        metrics['precision'] = precision
        metrics['recall'] = recall
        metrics['f_measure'] = f_measure
        
        # Precision@K et Recall@K
        for k in k_values:
            metrics[f'precision@{k}'] = self.calculate_precision_at_k(result_ids, relevant_set, k)
            metrics[f'recall@{k}'] = self.calculate_recall_at_k(result_ids, relevant_set, k)
        
        # Average Precision et Reciprocal Rank
        metrics['average_precision'] = self.calculate_average_precision(result_ids, relevant_set)
        metrics['reciprocal_rank'] = self.calculate_reciprocal_rank(result_ids, relevant_set)
        
        return metrics
    
    def evaluate_all(self, engine, k_values: List[int] = [5, 10]) -> pd.DataFrame:
        """
        Évalue toutes les requêtes de test.
        
        Args:
            engine: Moteur de recherche
            k_values: Valeurs de K pour les métriques@K
            
        Returns:
            DataFrame avec les résultats
        """
        results = []
        
        for query in self.queries:
            metrics = self.evaluate_query(engine, query, k_values)
            metrics['query'] = query
            results.append(metrics)
        
        df = pd.DataFrame(results)
        
        # Réorganise les colonnes
        cols = ['query'] + [col for col in df.columns if col != 'query']
        df = df[cols]
        
        return df
    
    def calculate_mean_metrics(self, df: pd.DataFrame) -> pd.Series:
        """
        Calcule les moyennes des métriques.
        
        Args:
            df: DataFrame des résultats
            
        Returns:
            Series avec les moyennes
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        return df[numeric_cols].mean()
    
    def compare_models(self, k_values: List[int] = [5, 10]) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Compare TF-IDF et BM25.
        
        Args:
            k_values: Valeurs de K pour les métriques@K
            
        Returns:
            (résultats_tfidf, résultats_bm25)
        """
        print("🔍 Évaluation du modèle TF-IDF...")
        tfidf_engine = TFIDFSearchEngine()
        tfidf_results = self.evaluate_all(tfidf_engine, k_values)
        
        print("\n🔍 Évaluation du modèle BM25...")
        bm25_engine = BM25SearchEngine()
        bm25_results = self.evaluate_all(bm25_engine, k_values)
        
        return tfidf_results, bm25_results
    
    def plot_precision_recall_curve(self, engine, output_file: str = "precision_recall.png") -> None:
        """
        Trace la courbe Précision-Rappel.
        
        Args:
            engine: Moteur de recherche
            output_file: Fichier de sortie
        """
        plt.figure(figsize=(10, 6))
        
        for query in self.queries[:5]:  # Limite à 5 requêtes pour la lisibilité
            relevant_docs = self.ground_truth.get(query, {})
            relevant_set = {doc_id for doc_id, rel in relevant_docs.items() if rel == 1}
            
            results = engine.search(query, top_k=50)
            result_ids = [doc_id for doc_id, score in results]
            
            precisions = []
            recalls = []
            
            for k in range(1, len(result_ids) + 1):
                p = self.calculate_precision_at_k(result_ids, relevant_set, k)
                r = self.calculate_recall_at_k(result_ids, relevant_set, k)
                precisions.append(p)
                recalls.append(r)
            
            plt.plot(recalls, precisions, marker='o', markersize=3, label=query[:30] + '...')
        
        plt.xlabel('Rappel', fontsize=12)
        plt.ylabel('Précision', fontsize=12)
        plt.title('Courbe Précision-Rappel', fontsize=14, fontweight='bold')
        plt.legend(loc='best', fontsize=8)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"\n✓ Courbe sauvegardée: {output_file}")


def main():
    """Fonction principale pour l'évaluation."""
    
    print("=" * 70)
    print("MODULE D'ÉVALUATION - Mini-Moteur de Recherche")
    print("=" * 70)
    
    # Vérification de l'index
    if not Path("index.pkl").exists():
        print("\n⚠️  Index non trouvé!")
        print("Exécutez d'abord: python indexer.py")
        return
    
    # Vérification du ground truth
    if not Path("ground_truth.csv").exists():
        print("\n⚠️  Fichier ground_truth.csv non trouvé!")
        return
    
    # Initialisation de l'évaluateur
    evaluator = SearchEvaluator()
    
    print(f"\n✓ {len(evaluator.queries)} requêtes de test chargées")
    print("\nRequêtes:")
    for i, query in enumerate(evaluator.queries, 1):
        print(f"  {i}. {query}")
    
    # Évaluation de TF-IDF
    print("\n" + "=" * 70)
    print("ÉVALUATION - TF-IDF (Similarité Cosinus)")
    print("=" * 70)
    
    tfidf_engine = TFIDFSearchEngine()
    tfidf_results = evaluator.evaluate_all(tfidf_engine, k_values=[5, 10])
    
    print("\nRésultats par requête:")
    print(tfidf_results.to_string(index=False))
    
    print("\n" + "-" * 70)
    print("MOYENNES - TF-IDF")
    print("-" * 70)
    tfidf_means = evaluator.calculate_mean_metrics(tfidf_results)
    for metric, value in tfidf_means.items():
        print(f"{metric:20s}: {value:.4f}")
    
    # Évaluation de BM25
    print("\n" + "=" * 70)
    print("ÉVALUATION - BM25")
    print("=" * 70)
    
    bm25_engine = BM25SearchEngine()
    bm25_results = evaluator.evaluate_all(bm25_engine, k_values=[5, 10])
    
    print("\nRésultats par requête:")
    print(bm25_results.to_string(index=False))
    
    print("\n" + "-" * 70)
    print("MOYENNES - BM25")
    print("-" * 70)
    bm25_means = evaluator.calculate_mean_metrics(bm25_results)
    for metric, value in bm25_means.items():
        print(f"{metric:20s}: {value:.4f}")
    
    # Comparaison des modèles
    print("\n" + "=" * 70)
    print("COMPARAISON DES MODÈLES")
    print("=" * 70)
    
    comparison = pd.DataFrame({
        'Métrique': tfidf_means.index,
        'TF-IDF': tfidf_means.values,
        'BM25': bm25_means.values
    })
    comparison['Différence'] = comparison['BM25'] - comparison['TF-IDF']
    comparison['Meilleur'] = comparison.apply(
        lambda row: 'BM25' if row['Différence'] > 0 else ('TF-IDF' if row['Différence'] < 0 else 'Égalité'),
        axis=1
    )
    
    print(comparison.to_string(index=False))
    
    # Sauvegarde des résultats
    tfidf_results.to_csv('evaluation_tfidf.csv', index=False)
    bm25_results.to_csv('evaluation_bm25.csv', index=False)
    comparison.to_csv('comparison.csv', index=False)
    
    print("\n" + "=" * 70)
    print("✓ Résultats sauvegardés:")
    print("  - evaluation_tfidf.csv")
    print("  - evaluation_bm25.csv")
    print("  - comparison.csv")
    
    # Génération de la courbe Précision-Rappel
    print("\n" + "=" * 70)
    print("Génération de la courbe Précision-Rappel...")
    print("=" * 70)
    
    try:
        evaluator.plot_precision_recall_curve(tfidf_engine, "precision_recall_tfidf.png")
        evaluator.plot_precision_recall_curve(bm25_engine, "precision_recall_bm25.png")
    except Exception as e:
        print(f"⚠️  Erreur lors de la génération des courbes: {e}")
    
    print("\n" + "=" * 70)
    print("✅ Évaluation terminée!")
    print("=" * 70)


if __name__ == "__main__":
    main()
