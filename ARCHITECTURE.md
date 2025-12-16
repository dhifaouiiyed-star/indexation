# Guide Technique - Architecture et Workflow

## Vue d'ensemble

Ce document explique en détail le fonctionnement de chaque module du Mini-Moteur de Recherche et décrit le workflow complet du système.

---

## 📁 Structure des Fichiers

```
indexation/
├── crawler.py          # Module 1: Collecte de données
├── indexer.py          # Module 2: Prétraitement & Indexation
├── search_engine.py    # Module 3: Moteurs de recherche
├── main.py             # Module 4a: Interface CLI
├── app.py              # Module 4b: Interface Web Streamlit
├── evaluator.py        # Module 5: Évaluation
├── ground_truth.csv    # Données d'évaluation
├── requirements.txt    # Dépendances Python
└── data/documents/     # Documents collectés (JSON)
```

---

## 🔄 Workflow du Projet

```mermaid
graph TB
    A[1. COLLECTE<br/>crawler.py] --> B[Documents JSON<br/>data/documents/]
    B --> C[2. INDEXATION<br/>indexer.py]
    C --> D[Index Sérialisé<br/>index.pkl]
    D --> E[3. RECHERCHE<br/>search_engine.py]
    E --> F1[4a. Interface CLI<br/>main.py]
    E --> F2[4b. Interface Web<br/>app.py]
    D --> G[5. ÉVALUATION<br/>evaluator.py]
    H[ground_truth.csv] --> G
    G --> I[Résultats CSV<br/>+ Graphiques PNG]
    
    style A fill:#667eea,color:#fff
    style C fill:#764ba2,color:#fff
    style E fill:#f093fb,color:#fff
    style F1 fill:#4facfe,color:#fff
    style F2 fill:#00f2fe,color:#fff
    style G fill:#43e97b,color:#fff
```

### Pipeline Complet

1. **Collecte** → Documents bruts (Wikipedia/fichiers)
2. **Prétraitement** → Nettoyage, tokenization, stemming
3. **Indexation** → Index inversé + TF-IDF/BM25
4. **Recherche** → Calcul similarité + ranking
5. **Interface** → Affichage résultats
6. **Évaluation** → Métriques de performance

---

## 📄 Module 1: crawler.py - Collecte de Données

### Objectif
Collecter au minimum 50 documents textuels avec métadonnées complètes.

### Architecture

```python
DocumentCrawler
├── __init__()                    # Initialisation du crawler
├── scrape_wikipedia_article()    # Scrape 1 article Wikipedia
├── scrape_wikipedia_category()   # Scrape plusieurs articles
├── load_text_file()              # Charge fichier local
├── load_text_directory()         # Charge répertoire de fichiers
├── clean_text()                  # Nettoyage du texte
├── save_document()               # Sauvegarde JSON
└── get_statistics()              # Statistiques collecte
```

### Workflow

```
1. Initialisation
   ↓
2. Pour chaque URL Wikipedia:
   ├─ Requête HTTP (avec User-Agent)
   ├─ Parse HTML avec BeautifulSoup
   ├─ Extraction titre (h1#firstHeading)
   ├─ Extraction contenu (div#mw-content-text > p)
   ├─ Suppression éléments non-désirés (tables, scripts)
   └─ Nettoyage texte (regex)
   ↓
3. Création document JSON:
   {
     "id": "doc001",
     "title": "...",
     "source": "URL",
     "date": "2025-12-16",
     "content": "texte nettoyé"
   }
   ↓
4. Sauvegarde → data/documents/doc001.json
```

### Points Clés

- **Gestion d'erreurs:** Retry automatique (3 tentatives)
- **Rate limiting:** Pause 1s entre requêtes
- **Validation:** Contenu minimum 100 caractères
- **Format:** JSON avec encoding UTF-8

### Exécution
```bash
python crawler.py
# Output: 60 fichiers JSON dans data/documents/
```

---

## 🔧 Module 2: indexer.py - Prétraitement & Indexation

### Objectif
Transformer les documents bruts en index structuré avec poids TF-IDF et BM25.

### Architecture

```python
DocumentPreprocessor
├── __init__()           # Init stemmer + stop words
├── tokenize()           # Découpage en tokens
├── remove_stopwords()   # Filtrage mots vides
├── stem_tokens()        # Stemming (Snowball)
└── preprocess()         # Pipeline complet

InvertedIndex
├── add_document()               # Ajoute doc à l'index
├── get_term_frequency()         # TF d'un terme
├── get_document_frequency()     # DF d'un terme
└── get_avg_doc_length()         # Longueur moyenne

TFIDFCalculator
├── calculate_tf()        # Term Frequency
├── calculate_idf()       # Inverse Document Frequency
├── calculate_tfidf()     # TF * IDF
└── build_tfidf_matrix()  # Matrice complète

BM25Calculator
├── calculate_idf()       # IDF pour BM25
├── calculate_bm25()      # Score BM25
└── build_bm25_matrix()   # Matrice complète

Indexer (Orchestrateur)
├── load_documents()      # Charge tous les JSON
├── build_index()         # Construit index inversé
├── calculate_weights()   # Calcule TF-IDF/BM25
├── save_index()          # Sérialise en pickle
└── get_statistics()      # Stats de l'index
```

### Workflow Détaillé

```
1. CHARGEMENT
   ├─ Lecture data/documents/*.json
   └─ Stockage en mémoire {doc_id: metadata}

2. PRÉTRAITEMENT (pour chaque document)
   ├─ Tokenization: "Intelligence artificielle" 
   │                 → ["intelligence", "artificielle"]
   ├─ Normalisation: ["intelligence", "artificielle"]
   │                 → ["intelligence", "artificielle"] (minuscules)
   ├─ Stop words: ["intelligence", "artificielle", "la", "de"]
   │              → ["intelligence", "artificielle"]
   └─ Stemming: ["intelligence", "artificielle"]
                → ["intellig", "artifici"]

3. INDEX INVERSÉ
   {
     "intellig": {"doc001": 5, "doc003": 2},
     "artifici": {"doc001": 3, "doc005": 1}
   }

4. CALCUL TF-IDF
   Pour chaque terme t dans document d:
   ├─ TF(t,d) = freq(t,d) / longueur(d)
   ├─ IDF(t) = log(N / DF(t))
   └─ TF-IDF(t,d) = TF × IDF

5. CALCUL BM25 (BONUS)
   Pour chaque terme t dans document d:
   ├─ IDF = log((N - DF + 0.5) / (DF + 0.5))
   ├─ norm = 1 - b + b × (longueur(d) / longueur_moyenne)
   └─ BM25(t,d) = IDF × (freq × (k1+1)) / (freq + k1 × norm)

6. SAUVEGARDE
   └─ Pickle → index.pkl
      ├─ inverted_index
      ├─ tfidf_matrix
      ├─ bm25_matrix
      ├─ doc_lengths
      ├─ vocabulary
      └─ documents
```

### Formules Mathématiques

**TF-IDF:**
```
TF(t,d) = freq(t,d) / |d|
IDF(t) = log(N / DF(t))
TF-IDF(t,d) = TF(t,d) × IDF(t)
```

**BM25:**
```
k1 = 1.5 (saturation)
b = 0.75 (normalisation)

IDF(t) = log((N - DF(t) + 0.5) / (DF(t) + 0.5))
BM25(t,d) = IDF(t) × (freq(t,d) × (k1 + 1)) / (freq(t,d) + k1 × (1 - b + b × |d|/avgdl))
```

### Exécution
```bash
python indexer.py
# Output: index.pkl (fichier sérialisé)
```

---

## 🔍 Module 3: search_engine.py - Moteurs de Recherche

### Objectif
Implémenter les algorithmes de ranking TF-IDF et BM25 pour rechercher des documents.

### Architecture

```python
SearchEngine (Classe Abstraite)
├── load_index()          # Charge index.pkl
├── preprocess_query()    # Prétraite la requête
├── search()              # Recherche + ranking
├── calculate_score()     # [ABSTRACT] Calcul score
└── get_document()        # Récupère métadonnées

TFIDFSearchEngine (Hérite de SearchEngine)
├── calculate_score()     # Similarité cosinus
├── calculate_tf()        # TF d'un terme
└── calculate_idf()       # IDF d'un terme

BM25SearchEngine (Hérite de SearchEngine)
├── calculate_score()     # Score BM25
├── calculate_bm25_term() # BM25 pour un terme
└── calculate_idf()       # IDF BM25
```

### Workflow de Recherche

```
REQUÊTE: "intelligence artificielle apprentissage"
   ↓
1. PRÉTRAITEMENT (même pipeline que documents)
   ├─ Tokenization: ["intelligence", "artificielle", "apprentissage"]
   ├─ Stop words: ["intelligence", "artificielle", "apprentissage"]
   └─ Stemming: ["intellig", "artifici", "apprentissag"]
   ↓
2. COLLECTE DES CANDIDATS
   Documents contenant au moins un terme:
   {"doc001", "doc002", "doc003", "doc005", ...}
   ↓
3. CALCUL DES SCORES
   
   Option A - TF-IDF (Similarité Cosinus):
   ├─ Vecteur requête: q = [w1, w2, w3]
   ├─ Vecteur document: d = [w1', w2', w3']
   ├─ Produit scalaire: q·d = Σ(qi × di)
   ├─ Normes: ||q|| = √(Σqi²), ||d|| = √(Σdi²)
   └─ Similarité: cos(q,d) = (q·d) / (||q|| × ||d||)
   
   Option B - BM25:
   └─ Score = Σ BM25(terme, doc) pour chaque terme
   ↓
4. RANKING
   Tri décroissant par score:
   [
     ("doc003", 0.8542),
     ("doc001", 0.7231),
     ("doc005", 0.6890),
     ...
   ]
   ↓
5. TOP-K RÉSULTATS
   Retourne les K premiers résultats
```

### Similarité Cosinus (TF-IDF)

```
Requête: q = [0.5, 0.3, 0.2]  (3 termes)
Doc003:  d = [0.6, 0.4, 0.1]

q·d = 0.5×0.6 + 0.3×0.4 + 0.2×0.1 = 0.30 + 0.12 + 0.02 = 0.44

||q|| = √(0.5² + 0.3² + 0.2²) = √(0.25 + 0.09 + 0.04) = √0.38 ≈ 0.616
||d|| = √(0.6² + 0.4² + 0.1²) = √(0.36 + 0.16 + 0.01) = √0.53 ≈ 0.728

cos(q,d) = 0.44 / (0.616 × 0.728) ≈ 0.982
```

### Utilisation Programmatique

```python
from search_engine import TFIDFSearchEngine, BM25SearchEngine

# TF-IDF
engine = TFIDFSearchEngine()
results = engine.search("intelligence artificielle", top_k=10)
# → [("doc003", 0.8542), ("doc001", 0.7231), ...]

# BM25
engine = BM25SearchEngine()
results = engine.search("intelligence artificielle", top_k=10)
# → [("doc003", 12.45), ("doc001", 10.23), ...]
```

---

## 💻 Module 4a: main.py - Interface CLI

### Objectif
Fournir une interface en ligne de commande pour interagir avec le moteur de recherche.

### Architecture

```python
SearchCLI
├── __init__()              # Init moteur (TF-IDF/BM25)
├── format_result()         # Formate 1 résultat
├── display_results()       # Affiche tous résultats
├── display_statistics()    # Stats corpus
├── display_help()          # Aide
└── run()                   # Boucle interactive
```

### Workflow Interactif

```
1. INITIALISATION
   ├─ Parse arguments (--model, --top-k)
   ├─ Charge index.pkl
   └─ Init moteur de recherche
   ↓
2. BOUCLE INTERACTIVE
   ┌─────────────────────────────┐
   │ 🔎 Recherche > [INPUT]      │
   └─────────────────────────────┘
   ↓
   ├─ Si "quit" → Sortie
   ├─ Si "help" → Affiche aide
   ├─ Si "stats" → Affiche statistiques
   └─ Sinon → Recherche
       ↓
       ├─ Mesure temps (start)
       ├─ engine.search(query, top_k)
       ├─ Mesure temps (end)
       └─ Affiche résultats formatés
   ↓
3. RETOUR À LA BOUCLE
```

### Format d'Affichage

```
══════════════════════════════════════════════════════════════════════
Requête: 'intelligence artificielle'
Modèle: TFIDF
Temps de recherche: 45.23 ms
Résultats trouvés: 10
══════════════════════════════════════════════════════════════════════

──────────────────────────────────────────────────────────────────────
#1 - Score: 0.8542
──────────────────────────────────────────────────────────────────────
📄 Titre: Intelligence artificielle
🔗 Source: https://fr.wikipedia.org/wiki/Intelligence_artificielle
📝 Extrait: L'intelligence artificielle (IA) est un ensemble de...

[...9 autres résultats...]
```

### Commandes Disponibles

| Commande | Description |
|----------|-------------|
| `<requête>` | Recherche normale |
| `stats` | Statistiques du corpus |
| `help` | Affiche l'aide |
| `quit`, `exit`, `q` | Quitte l'application |

### Exécution
```bash
# TF-IDF par défaut
python main.py

# BM25 avec 20 résultats
python main.py --model bm25 --top-k 20
```

---

## 🌐 Module 4b: app.py - Interface Web Streamlit

### Objectif
Interface web moderne avec les mêmes fonctionnalités que le CLI.

### Architecture

```python
Fonctions Principales:
├── load_search_engine()      # [CACHED] Charge moteur
├── format_result_card()      # Formate carte HTML
├── display_statistics()      # Stats dans sidebar
└── main()                    # Application principale

Composants Streamlit:
├── st.set_page_config()      # Config page
├── st.markdown()             # CSS personnalisé
├── st.sidebar                # Panel latéral
├── st.text_input()           # Barre recherche
├── st.button()               # Boutons action
├── st.spinner()              # Indicateur chargement
└── st.expander()             # Sections pliables
```

### Workflow Interface

```
1. CHARGEMENT PAGE
   ├─ Configuration Streamlit
   ├─ Injection CSS personnalisé
   └─ Vérification index.pkl existe
   ↓
2. SIDEBAR (Configuration)
   ├─ Sélecteur modèle (TF-IDF/BM25)
   ├─ Slider top-K (5-50)
   └─ Statistiques corpus
   ↓
3. ZONE PRINCIPALE
   ├─ Barre de recherche
   ├─ Boutons: Rechercher | Stats | Effacer
   └─ Zone résultats
   ↓
4. RECHERCHE (au clic)
   ├─ Validation requête
   ├─ Affichage spinner
   ├─ Exécution recherche
   ├─ Mesure temps
   └─ Affichage résultats en cartes
   ↓
5. RÉSULTATS
   ├─ Métadonnées (requête, modèle, temps)
   ├─ Cartes formatées (titre, score, extrait)
   └─ Tableau récapitulatif (expander)
```

### Composants UI

**Carte de Résultat:**
```html
<div class="result-card">
  <div>
    <span>#1</span>
    <span class="result-score">Score: 0.8542</span>
  </div>
  <div class="result-title">📄 Titre</div>
  <div class="result-source">🔗 Source</div>
  <div class="result-excerpt">Extrait...</div>
</div>
```

**Statistiques:**
```
┌──────────────────┐  ┌──────────────────┐
│      60          │  │     22,973       │
│   Documents      │  │   Termes Uniques │
└──────────────────┘  └──────────────────┘
```

### Caching Streamlit

```python
@st.cache_resource
def load_search_engine(model_type: str):
    # Chargé 1 seule fois, réutilisé ensuite
    return TFIDFSearchEngine() or BM25SearchEngine()
```

### Exécution
```bash
streamlit run app.py
# → Ouvre http://localhost:8501
```

---

## 📊 Module 5: evaluator.py - Évaluation

### Objectif
Évaluer les performances du moteur avec des métriques académiques.

### Architecture

```python
SearchEvaluator
├── load_ground_truth()              # Charge ground_truth.csv
├── calculate_precision_at_k()       # Précision@K
├── calculate_recall_at_k()          # Rappel@K
├── calculate_f_measure()            # F-mesure
├── calculate_average_precision()    # Average Precision
├── calculate_reciprocal_rank()      # Reciprocal Rank
├── evaluate_query()                 # Évalue 1 requête
├── evaluate_all()                   # Évalue toutes requêtes
├── compare_models()                 # Compare TF-IDF vs BM25
└── plot_precision_recall_curve()    # Courbe P-R
```

### Workflow Évaluation

```
1. CHARGEMENT DONNÉES
   ├─ ground_truth.csv → {query: {doc_id: relevance}}
   └─ 7 requêtes de test
   ↓
2. POUR CHAQUE REQUÊTE
   ├─ Exécute recherche
   ├─ Récupère top-K résultats
   └─ Compare avec ground truth
   ↓
3. CALCUL MÉTRIQUES (pour chaque requête)
   ├─ Précision = TP / (TP + FP)
   ├─ Rappel = TP / (TP + FN)
   ├─ F-mesure = 2 × (P × R) / (P + R)
   ├─ Precision@5, Precision@10
   ├─ Recall@5, Recall@10
   ├─ Average Precision (MAP)
   └─ Reciprocal Rank (MRR)
   ↓
4. AGRÉGATION
   ├─ Moyenne de chaque métrique
   └─ Tableau comparatif
   ↓
5. VISUALISATION
   ├─ Courbe Précision-Rappel (TF-IDF)
   ├─ Courbe Précision-Rappel (BM25)
   └─ Export CSV + PNG
```

### Métriques Détaillées

**Précision et Rappel:**
```
Résultats retournés: [doc1, doc2, doc3, doc4, doc5]
Documents pertinents: {doc1, doc3, doc7, doc9}

TP (True Positives) = {doc1, doc3} → 2
FP (False Positives) = {doc2, doc4, doc5} → 3
FN (False Negatives) = {doc7, doc9} → 2

Précision = TP/(TP+FP) = 2/(2+3) = 2/5 = 0.40
Rappel = TP/(TP+FN) = 2/(2+2) = 2/4 = 0.50
F-mesure = 2×(P×R)/(P+R) = 2×(0.40×0.50)/(0.40+0.50) = 0.44
```

**Average Precision (AP):**
```
Résultats: [doc1✓, doc2✗, doc3✓, doc4✗, doc5✗, doc6✓]
Pertinents: {doc1, doc3, doc6}

Précisions aux positions pertinentes:
- Position 1 (doc1): P@1 = 1/1 = 1.00
- Position 3 (doc3): P@3 = 2/3 = 0.67
- Position 6 (doc6): P@6 = 3/6 = 0.50

AP = (1.00 + 0.67 + 0.50) / 3 = 0.72
```

**Reciprocal Rank (RR):**
```
Résultats: [doc2✗, doc5✗, doc1✓, ...]
Premier pertinent à position 3

RR = 1/3 = 0.33
```

### Fichiers Générés

| Fichier | Contenu |
|---------|---------|
| `evaluation_tfidf.csv` | Résultats détaillés TF-IDF |
| `evaluation_bm25.csv` | Résultats détaillés BM25 |
| `comparison.csv` | Tableau comparatif |
| `precision_recall_tfidf.png` | Courbe P-R TF-IDF |
| `precision_recall_bm25.png` | Courbe P-R BM25 |

### Exécution
```bash
python evaluator.py
# → Génère 5 fichiers de résultats
```

---

## 📋 ground_truth.csv - Jugements de Pertinence

### Format

```csv
query,document_id,relevance
intelligence artificielle apprentissage,doc001,1
intelligence artificielle apprentissage,doc002,1
intelligence artificielle apprentissage,doc005,0
...
```

### Structure

- **query:** Requête de test (langage naturel)
- **document_id:** Identifiant du document
- **relevance:** 0 (non pertinent) ou 1 (pertinent)

### Contenu

- 7 requêtes de test
- ~7 jugements par requête
- 48 jugements au total
- Jugements manuels binaires

---

## 🔗 Dépendances entre Modules

```
crawler.py
    ↓
data/documents/*.json
    ↓
indexer.py
    ↓
index.pkl ─────┬──→ search_engine.py ─┬──→ main.py
               │                       │
               │                       └──→ app.py
               │
               └──→ evaluator.py
                         ↑
                   ground_truth.csv
```

### Ordre d'Exécution Requis

1. ✅ `python crawler.py` (génère data/documents/)
2. ✅ `python indexer.py` (génère index.pkl)
3. Ensuite au choix:
   - `python main.py` (CLI)
   - `streamlit run app.py` (Web)
   - `python evaluator.py` (Évaluation)

---

## 🎯 Points Techniques Importants

### 1. Sérialisation (Pickle)

**Pourquoi Pickle?**
- Sauvegarde structures Python complexes (dicts imbriqués)
- Plus rapide que JSON pour grandes structures
- Préserve les types Python

**Format index.pkl:**
```python
{
    'inverted_index': dict,
    'tfidf_matrix': dict,
    'bm25_matrix': dict,
    'doc_lengths': dict,
    'vocabulary': list,
    'documents': dict,
    'metadata': dict
}
```

### 2. Prétraitement NLTK

**Ressources:**
- Stop words français: 132 mots
- Snowball Stemmer français

**Auto-téléchargement:**
```python
try:
    stopwords.words('french')
except LookupError:
    nltk.download('stopwords')
```

### 3. Optimisations

**Caching Streamlit:**
```python
@st.cache_resource  # Charge 1 seule fois
def load_search_engine(model):
    return Engine()
```

**Matrices pré-calculées:**
- TF-IDF et BM25 calculés à l'indexation
- Recherche = lookup rapide au lieu de recalcul

### 4. Gestion Mémoire

- Documents chargés en RAM (60 docs acceptable)
- Index inversé sparse (stocke que les non-zéros)
- Vocabulaire en set (lookup O(1))

---

## 🚀 Exemple Complet Bout en Bout

### Scénario: Recherche "intelligence artificielle"

```
ÉTAPE 1 - COLLECTE (crawler.py)
→ Scrape Wikipedia
→ Sauvegarde: data/documents/doc001.json
  {
    "id": "doc001",
    "title": "Intelligence artificielle",
    "content": "L'intelligence artificielle (IA) est..."
  }

ÉTAPE 2 - INDEXATION (indexer.py)
→ Charge doc001.json
→ Tokenize: ["l", "intelligence", "artificielle", "ia", "est", ...]
→ Stop words: ["intelligence", "artificielle", "ia", ...]
→ Stem: ["intellig", "artifici", "ia", ...]
→ Index inversé:
  {
    "intellig": {"doc001": 5},
    "artifici": {"doc001": 3}
  }
→ TF-IDF:
  tfidf["intellig"]["doc001"] = (5/300) × log(60/12) = 0.0289
→ Sauvegarde: index.pkl

ÉTAPE 3 - RECHERCHE (main.py ou app.py)
→ Requête: "intelligence artificielle"
→ Prétraite: ["intellig", "artifici"]
→ Candidats: {doc001, doc002, doc003, ...}
→ Calcul similarité cosinus:
  - Vecteur requête: [0.5, 0.5]
  - Vecteur doc001: [0.6, 0.4]
  - Similarité: 0.8542
→ Ranking: [(doc001, 0.8542), (doc003, 0.7231), ...]
→ Affichage top-10

ÉTAPE 4 - ÉVALUATION (evaluator.py)
→ Charge ground_truth.csv
→ Requête: "intelligence artificielle apprentissage"
→ Résultats TF-IDF: [doc001, doc002, doc003]
→ Ground truth: {doc001: 1, doc002: 1, doc005: 0}
→ Précision: 2/3 = 0.67
→ Rappel: 2/2 = 1.00
→ F-mesure: 0.80
```

---

## 📚 Références Techniques

### Algorithmes
- TF-IDF: Salton & McGill (1983)
- BM25: Robertson & Zaragoza (2009)
- Stemming: Porter (1980), Snowball

### Bibliothèques
- **NLTK:** Tokenization, stop words, stemming
- **NumPy:** opérations vectorielles
- **Pandas:** manipulation données
- **Matplotlib:** visualisations
- **Streamlit:** interface web
- **BeautifulSoup:** web scraping

---

## 💡 Conclusion

Ce système implémente un pipeline complet de Recherche d'Information avec:

✅ **5 modules indépendants** mais interconnectés  
✅ **2 modèles de ranking** (TF-IDF + BM25)  
✅ **2 interfaces** (CLI + Web)  
✅ **Évaluation rigoureuse** (6 métriques)  
✅ **Code modulaire** et documenté  

Le workflow est **linéaire et reproductible**, permettant une compréhension complète du processus de Recherche d'Information.
