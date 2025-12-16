"""
Interface en ligne de commande (CLI) pour le moteur de recherche.
Permet la recherche interactive avec affichage formaté des résultats.
"""

import time
import argparse
from pathlib import Path
from typing import Optional

from search_engine import TFIDFSearchEngine, BM25SearchEngine


class SearchCLI:
    """Interface en ligne de commande pour la recherche."""
    
    def __init__(self, model: str = 'tfidf', top_k: int = 10):
        """
        Initialise l'interface CLI.
        
        Args:
            model: Modèle à utiliser ('tfidf' ou 'bm25')
            top_k: Nombre de résultats à afficher
        """
        self.model_name = model
        self.top_k = top_k
        
        # Initialisation du moteur de recherche
        if model.lower() == 'tfidf':
            self.engine = TFIDFSearchEngine()
            print("✓ Moteur TF-IDF initialisé")
        elif model.lower() == 'bm25':
            self.engine = BM25SearchEngine()
            print("✓ Moteur BM25 initialisé")
        else:
            raise ValueError(f"Modèle inconnu: {model}. Utilisez 'tfidf' ou 'bm25'.")
    
    def format_result(self, rank: int, doc_id: str, score: float, max_excerpt: int = 150) -> str:
        """
        Formate un résultat de recherche pour l'affichage.
        
        Args:
            rank: Rang du résultat
            doc_id: Identifiant du document
            score: Score de pertinence
            max_excerpt: Longueur maximale de l'extrait
            
        Returns:
            Résultat formaté
        """
        doc = self.engine.get_document(doc_id)
        
        title = doc.get('title', 'Sans titre')
        source = doc.get('source', 'N/A')
        content = doc.get('content', '')
        
        # Extrait du contenu
        excerpt = content[:max_excerpt]
        if len(content) > max_excerpt:
            excerpt += "..."
        
        # Formatage
        result = f"\n{'─' * 70}\n"
        result += f"#{rank} - Score: {score:.4f}\n"
        result += f"{'─' * 70}\n"
        result += f"📄 Titre: {title}\n"
        result += f"🔗 Source: {source}\n"
        result += f"📝 Extrait: {excerpt}\n"
        
        return result
    
    def display_results(self, query: str, results: list, search_time: float) -> None:
        """
        Affiche les résultats de recherche.
        
        Args:
            query: Requête de l'utilisateur
            results: Liste de (doc_id, score)
            search_time: Temps de recherche en secondes
        """
        print("\n" + "=" * 70)
        print(f"Requête: '{query}'")
        print(f"Modèle: {self.model_name.upper()}")
        print(f"Temps de recherche: {search_time*1000:.2f} ms")
        print(f"Résultats trouvés: {len(results)}")
        print("=" * 70)
        
        if not results:
            print("\n❌ Aucun résultat trouvé.")
            print("Essayez une autre requête ou des termes différents.")
            return
        
        for rank, (doc_id, score) in enumerate(results, 1):
            print(self.format_result(rank, doc_id, score))
    
    def display_statistics(self) -> None:
        """Affiche les statistiques du corpus."""
        print("\n" + "=" * 70)
        print("STATISTIQUES DU CORPUS")
        print("=" * 70)
        print(f"Nombre de documents: {self.engine.doc_count}")
        print(f"Taille du vocabulaire: {len(self.engine.vocabulary)}")
        print(f"Total de termes: {self.engine.total_terms}")
        print(f"Longueur moyenne (tokens/doc): {self.engine.avg_doc_length:.1f}")
        print(f"Langue: {self.engine.language}")
        print("=" * 70)
    
    def display_help(self) -> None:
        """Affiche l'aide."""
        print("\n" + "=" * 70)
        print("AIDE - Mini-Moteur de Recherche")
        print("=" * 70)
        print("""
Commandes disponibles:
  - Tapez votre requête pour rechercher des documents
  - 'stats'   : Affiche les statistiques du corpus
  - 'help'    : Affiche cette aide
  - 'quit'    : Quitte l'application
  - 'exit'    : Quitte l'application
  - 'q'       : Quitte l'application

Exemples de requêtes:
  - intelligence artificielle
  - histoire guerre mondiale
  - art renaissance peinture
  - philosophie socrate pensée

Paramètres:
  - Modèle actuel: {model}
  - Top K résultats: {k}

Pour changer de modèle, relancez avec:
  python main.py --model tfidf|bm25 --top-k NOMBRE
        """.format(model=self.model_name.upper(), k=self.top_k))
        print("=" * 70)
    
    def run(self) -> None:
        """Lance la boucle interactive."""
        
        print("\n" + "=" * 70)
        print("🔍 MINI-MOTEUR DE RECHERCHE - Interface Interactive")
        print("=" * 70)
        print(f"Modèle: {self.model_name.upper()} | Top-K: {self.top_k}")
        print("Tapez 'help' pour l'aide, 'quit' pour quitter")
        print("=" * 70)
        
        while True:
            try:
                # Saisie de la requête
                query = input("\n🔎 Recherche > ").strip()
                
                if not query:
                    continue
                
                # Commandes spéciales
                if query.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Au revoir!")
                    break
                
                elif query.lower() == 'help':
                    self.display_help()
                    continue
                
                elif query.lower() == 'stats':
                    self.display_statistics()
                    continue
                
                # Recherche
                start_time = time.time()
                results = self.engine.search(query, top_k=self.top_k)
                search_time = time.time() - start_time
                
                # Affichage des résultats
                self.display_results(query, results, search_time)
                
            except KeyboardInterrupt:
                print("\n\n👋 Au revoir!")
                break
            
            except Exception as e:
                print(f"\n❌ Erreur: {e}")
                print("Tapez 'help' pour l'aide")


def main():
    """Point d'entrée principal."""
    
    # Vérification de l'index
    if not Path("index.pkl").exists():
        print("\n" + "=" * 70)
        print("❌ ERREUR: Index non trouvé")
        print("=" * 70)
        print("""
L'index n'existe pas encore. Veuillez suivre ces étapes:

1. Collecte des documents:
   python crawler.py

2. Indexation:
   python indexer.py

3. Relancez ensuite:
   python main.py
        """)
        print("=" * 70)
        return
    
    # Arguments en ligne de commande
    parser = argparse.ArgumentParser(
        description='Mini-Moteur de Recherche - Interface CLI',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--model', '-m',
        type=str,
        default='tfidf',
        choices=['tfidf', 'bm25'],
        help='Modèle de recherche (défaut: tfidf)'
    )
    
    parser.add_argument(
        '--top-k', '-k',
        type=int,
        default=10,
        help='Nombre de résultats à afficher (défaut: 10)'
    )
    
    args = parser.parse_args()
    
    # Initialisation et lancement de l'interface
    try:
        cli = SearchCLI(model=args.model, top_k=args.top_k)
        cli.run()
    
    except FileNotFoundError:
        print("\n❌ Erreur: Fichier d'index non trouvé")
        print("Exécutez d'abord: python indexer.py")
    
    except Exception as e:
        print(f"\n❌ Erreur: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
