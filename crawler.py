"""
Module de collecte de documents pour le moteur de recherche.
Supporte le web scraping (Wikipedia) et l'import de fichiers texte locaux.
"""

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional
import requests
from bs4 import BeautifulSoup
import time


class DocumentCrawler:
    """Collecteur de documents avec support web scraping et fichiers locaux."""
    
    def __init__(self, output_dir: str = "data/documents"):
        """
        Initialise le crawler.
        
        Args:
            output_dir: Répertoire de sauvegarde des documents
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.documents = []
        self.doc_counter = 1
        
    def clean_text(self, text: str) -> str:
        """
        Nettoie le texte extrait.
        
        Args:
            text: Texte brut
            
        Returns:
            Texte nettoyé
        """
        # Supprime les espaces multiples
        text = re.sub(r'\s+', ' ', text)
        # Supprime les espaces en début/fin
        text = text.strip()
        return text
    
    def scrape_wikipedia_article(self, url: str, retry: int = 3) -> Optional[Dict]:
        """
        Scrape un article Wikipedia.
        
        Args:
            url: URL de l'article Wikipedia
            retry: Nombre de tentatives en cas d'échec
            
        Returns:
            Dictionnaire contenant les données du document ou None
        """
        for attempt in range(retry):
            try:
                headers = {
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
                }
                response = requests.get(url, headers=headers, timeout=10)
                response.raise_for_status()
                
                soup = BeautifulSoup(response.content, 'html.parser')
                
                # Extraction du titre
                title_tag = soup.find('h1', {'id': 'firstHeading'})
                title = title_tag.get_text() if title_tag else "Sans titre"
                
                # Extraction du contenu
                content_div = soup.find('div', {'id': 'mw-content-text'})
                if not content_div:
                    return None
                
                # Supprime les éléments non désirés
                for unwanted in content_div.find_all(['table', 'script', 'style', 'sup', 'div.reflist']):
                    unwanted.decompose()
                
                # Extraction des paragraphes
                paragraphs = content_div.find_all('p')
                content = ' '.join([p.get_text() for p in paragraphs if p.get_text().strip()])
                content = self.clean_text(content)
                
                # Vérification du contenu minimal
                if len(content) < 100:
                    print(f"Contenu trop court pour {url}, ignoré.")
                    return None
                
                doc_id = f"doc{self.doc_counter:03d}"
                self.doc_counter += 1
                
                document = {
                    'id': doc_id,
                    'title': title,
                    'source': url,
                    'date': datetime.now().strftime('%Y-%m-%d'),
                    'content': content
                }
                
                print(f"✓ Article collecté: {title} ({len(content)} caractères)")
                return document
                
            except requests.RequestException as e:
                print(f"Erreur lors du scraping de {url} (tentative {attempt+1}/{retry}): {e}")
                time.sleep(2)
                
        return None
    
    def scrape_wikipedia_category(self, category_urls: List[str], max_articles: int = 60) -> List[Dict]:
        """
        Scrape plusieurs articles Wikipedia.
        
        Args:
            category_urls: Liste d'URLs Wikipedia à scraper
            max_articles: Nombre maximum d'articles à collecter
            
        Returns:
            Liste de documents collectés
        """
        print(f"\n🔍 Début de la collecte de {min(len(category_urls), max_articles)} articles Wikipedia...")
        
        collected = 0
        for url in category_urls:
            if collected >= max_articles:
                break
                
            doc = self.scrape_wikipedia_article(url)
            if doc:
                self.documents.append(doc)
                self.save_document(doc)
                collected += 1
                
            # Pause pour éviter de surcharger le serveur
            time.sleep(1)
        
        print(f"\n✅ Collecte terminée: {collected} articles collectés.")
        return self.documents
    
    def load_text_file(self, filepath: str, title: Optional[str] = None) -> Optional[Dict]:
        """
        Charge un fichier texte local.
        
        Args:
            filepath: Chemin du fichier
            title: Titre du document (optionnel, sinon nom du fichier)
            
        Returns:
            Dictionnaire contenant les données du document ou None
        """
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            content = self.clean_text(content)
            
            if len(content) < 50:
                print(f"Fichier {filepath} trop court, ignoré.")
                return None
            
            doc_id = f"doc{self.doc_counter:03d}"
            self.doc_counter += 1
            
            document = {
                'id': doc_id,
                'title': title or Path(filepath).stem,
                'source': filepath,
                'date': datetime.now().strftime('%Y-%m-%d'),
                'content': content
            }
            
            print(f"✓ Fichier chargé: {document['title']} ({len(content)} caractères)")
            return document
            
        except Exception as e:
            print(f"Erreur lors du chargement de {filepath}: {e}")
            return None
    
    def load_text_directory(self, directory: str, extension: str = '.txt') -> List[Dict]:
        """
        Charge tous les fichiers texte d'un répertoire.
        
        Args:
            directory: Répertoire à scanner
            extension: Extension des fichiers à charger
            
        Returns:
            Liste de documents collectés
        """
        print(f"\n📁 Chargement des fichiers depuis {directory}...")
        
        dir_path = Path(directory)
        if not dir_path.exists():
            print(f"Erreur: Le répertoire {directory} n'existe pas.")
            return []
        
        files = list(dir_path.glob(f'*{extension}'))
        print(f"Trouvé {len(files)} fichiers {extension}")
        
        for filepath in files:
            doc = self.load_text_file(str(filepath))
            if doc:
                self.documents.append(doc)
                self.save_document(doc)
        
        print(f"\n✅ Chargement terminé: {len(files)} fichiers traités.")
        return self.documents
    
    def save_document(self, document: Dict) -> None:
        """
        Sauvegarde un document au format JSON.
        
        Args:
            document: Document à sauvegarder
        """
        filepath = self.output_dir / f"{document['id']}.json"
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(document, f, ensure_ascii=False, indent=2)
    
    def get_statistics(self) -> Dict:
        """
        Retourne les statistiques de collecte.
        
        Returns:
            Dictionnaire des statistiques
        """
        if not self.documents:
            return {}
        
        total_chars = sum(len(doc['content']) for doc in self.documents)
        avg_chars = total_chars / len(self.documents)
        
        return {
            'total_documents': len(self.documents),
            'total_characters': total_chars,
            'average_characters': int(avg_chars),
            'output_directory': str(self.output_dir)
        }


# Liste d'articles Wikipedia français sur divers sujets
FRENCH_WIKIPEDIA_ARTICLES = [
    # Sciences et technologie
    "https://fr.wikipedia.org/wiki/Intelligence_artificielle",
    "https://fr.wikipedia.org/wiki/Apprentissage_automatique",
    "https://fr.wikipedia.org/wiki/R%C3%A9seau_de_neurones_artificiels",
    "https://fr.wikipedia.org/wiki/Physique_quantique",
    "https://fr.wikipedia.org/wiki/Th%C3%A9orie_de_la_relativit%C3%A9",
    "https://fr.wikipedia.org/wiki/ADN",
    "https://fr.wikipedia.org/wiki/%C3%89volution_(biologie)",
    "https://fr.wikipedia.org/wiki/Cryptographie",
    "https://fr.wikipedia.org/wiki/Blockchain",
    "https://fr.wikipedia.org/wiki/Informatique_quantique",
    
    # Histoire
    "https://fr.wikipedia.org/wiki/R%C3%A9volution_fran%C3%A7aise",
    "https://fr.wikipedia.org/wiki/Premi%C3%A8re_Guerre_mondiale",
    "https://fr.wikipedia.org/wiki/Seconde_Guerre_mondiale",
    "https://fr.wikipedia.org/wiki/Renaissance",
    "https://fr.wikipedia.org/wiki/Empire_romain",
    "https://fr.wikipedia.org/wiki/%C3%89gypte_antique",
    "https://fr.wikipedia.org/wiki/Napol%C3%A9on_Ier",
    "https://fr.wikipedia.org/wiki/Jules_C%C3%A9sar",
    
    # Géographie
    "https://fr.wikipedia.org/wiki/Amazonie",
    "https://fr.wikipedia.org/wiki/Himalaya",
    "https://fr.wikipedia.org/wiki/Sahara",
    "https://fr.wikipedia.org/wiki/Antarctique",
    "https://fr.wikipedia.org/wiki/Grande_barri%C3%A8re_de_corail",
    
    # Philosophie et sciences humaines
    "https://fr.wikipedia.org/wiki/Philosophie",
    "https://fr.wikipedia.org/wiki/Socrate",
    "https://fr.wikipedia.org/wiki/Platon",
    "https://fr.wikipedia.org/wiki/Aristote",
    "https://fr.wikipedia.org/wiki/Ren%C3%A9_Descartes",
    "https://fr.wikipedia.org/wiki/Emmanuel_Kant",
    "https://fr.wikipedia.org/wiki/Psychologie",
    "https://fr.wikipedia.org/wiki/Sociologie",
    
    # Arts et culture
    "https://fr.wikipedia.org/wiki/L%C3%A9onard_de_Vinci",
    "https://fr.wikipedia.org/wiki/Pablo_Picasso",
    "https://fr.wikipedia.org/wiki/Vincent_van_Gogh",
    "https://fr.wikipedia.org/wiki/Mus%C3%A9e_du_Louvre",
    "https://fr.wikipedia.org/wiki/Tour_Eiffel",
    "https://fr.wikipedia.org/wiki/William_Shakespeare",
    "https://fr.wikipedia.org/wiki/Victor_Hugo",
    "https://fr.wikipedia.org/wiki/Moli%C3%A8re",
    
    # Sciences économiques
    "https://fr.wikipedia.org/wiki/%C3%89conomie",
    "https://fr.wikipedia.org/wiki/Capitalisme",
    "https://fr.wikipedia.org/wiki/Mondialisation",
    "https://fr.wikipedia.org/wiki/D%C3%A9veloppement_durable",
    
    # Environnement
    "https://fr.wikipedia.org/wiki/R%C3%A9chauffement_climatique",
    "https://fr.wikipedia.org/wiki/Biodiversit%C3%A9",
    "https://fr.wikipedia.org/wiki/%C3%89nergie_renouvelable",
    "https://fr.wikipedia.org/wiki/D%C3%A9forestation",
    
    # Espace
    "https://fr.wikipedia.org/wiki/Syst%C3%A8me_solaire",
    "https://fr.wikipedia.org/wiki/Mars_(plan%C3%A8te)",
    "https://fr.wikipedia.org/wiki/Lune",
    "https://fr.wikipedia.org/wiki/Trou_noir",
    "https://fr.wikipedia.org/wiki/Big_Bang",
    "https://fr.wikipedia.org/wiki/Galaxie",
    
    # Médecine et santé
    "https://fr.wikipedia.org/wiki/M%C3%A9decine",
    "https://fr.wikipedia.org/wiki/Vaccin",
    "https://fr.wikipedia.org/wiki/Antibiotique",
    "https://fr.wikipedia.org/wiki/G%C3%A9n%C3%A9tique",
    "https://fr.wikipedia.org/wiki/Syst%C3%A8me_immunitaire",
    
    # Sports
    "https://fr.wikipedia.org/wiki/Jeux_olympiques",
    "https://fr.wikipedia.org/wiki/Football",
    "https://fr.wikipedia.org/wiki/Coupe_du_monde_de_football",
]


def main():
    """Fonction principale pour exécuter la collecte de documents."""
    
    print("=" * 70)
    print("MODULE DE COLLECTE DE DOCUMENTS - Mini-Moteur de Recherche")
    print("=" * 70)
    
    crawler = DocumentCrawler()
    
    # Option 1: Scraping Wikipedia (par défaut)
    print("\n📚 MODE: Web Scraping Wikipedia (Français)")
    print("-" * 70)
    
    # Collecter 60 articles pour avoir une marge
    crawler.scrape_wikipedia_category(FRENCH_WIKIPEDIA_ARTICLES, max_articles=60)
    
    # Option 2: Pour charger des fichiers locaux à la place, décommenter:
    # crawler.load_text_directory('chemin/vers/vos/fichiers', extension='.txt')
    
    # Affichage des statistiques
    stats = crawler.get_statistics()
    print("\n" + "=" * 70)
    print("STATISTIQUES DE COLLECTE")
    print("=" * 70)
    print(f"Total de documents collectés: {stats['total_documents']}")
    print(f"Total de caractères: {stats['total_characters']:,}")
    print(f"Moyenne de caractères par document: {stats['average_characters']:,}")
    print(f"Répertoire de sortie: {stats['output_directory']}")
    print("=" * 70)
    
    if stats['total_documents'] >= 50:
        print(f"\n✅ Objectif atteint: {stats['total_documents']} documents collectés (≥50 requis)")
    else:
        print(f"\n⚠️  Attention: Seulement {stats['total_documents']} documents collectés (<50 requis)")


if __name__ == "__main__":
    main()
