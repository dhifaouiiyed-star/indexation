# Mini-Moteur de Recherche Web

Système complet de Recherche d'Information (Information Retrieval) développé en Python dans un cadre universitaire.

## 📋 Description du Projet

Ce projet implémente un moteur de recherche complet couvrant toute la chaîne du processus de Recherche d'Information:

- **Collecte** de documents (web scraping ou fichiers locaux)
- **Prétraitement** (tokenization, normalisation, stemming)
- **Indexation** (index inversé, calcul des poids)
- **Recherche** (ranking par similarité)
- **Évaluation** (métriques de performance)

### Objectifs

- ✅ Indexer minimum 50 documents textuels
- ✅ Implémenter 2 modèles de RI: **TF-IDF** et **BM25**
- ✅ Fournir une interface CLI interactive
- ✅ Évaluer les performances avec métriques académiques
- ✅ Comparer les modèles implémentés

## 🏗️ Architecture

```
project/
├── data/
│   └── documents/         # Documents collectés (JSON)
├── crawler.py              # Module de collecte
├── indexer.py              # Prétraitement et indexation
├── search_engine.py        # Moteurs de recherche
├── main.py                 # Interface CLI
├── app.py                  # Interface Web Streamlit ⭐ BONUS
├── evaluator.py            # Évaluation
├── ground_truth.csv        # Jugements de pertinence
├── requirements.txt        # Dépendances
├── index.pkl               # Index sérialisé (généré)
└── README.md               # Documentation
```

### Flux de Données

```mermaid
graph LR
    A[Documents bruts] --> B[crawler.py]
    B --> C[data/documents/*.json]
    C --> D[indexer.py]
    D --> E[Prétraitement]
    E --> F[Index inversé]
    F --> G[TF-IDF / BM25]
    G --> H[index.pkl]
    H --> I[search_engine.py]
    I --> J[main.py - CLI]
    H --> K[evaluator.py]
    K --> L[Métriques]
```

## 🎯 Modèles Implémentés

### 1. TF-IDF avec Similarité Cosinus

**Formule TF-IDF:**
```
TF-IDF(t,d) = TF(t,d) × IDF(t)

où:
  TF(t,d) = freq(t,d) / |d|
  IDF(t) = log(N / DF(t))
```

**Similarité Cosinus:**
```
sim(q,d) = (q · d) / (||q|| × ||d||)
```

- **Avantages:** Simple, efficace, baseline academic standard
- **Implémentation:** Classe `TFIDFSearchEngine`

### 2. BM25 (Bonus)

**Formule BM25:**
```
BM25(q,d) = Σ IDF(t) × (freq(t,d) × (k1 + 1)) / (freq(t,d) + k1 × (1 - b + b × |d| / avgdl))

où:
  k1 = 1.5 (saturation des fréquences)
  b = 0.75 (normalisation de longueur)
  avgdl = longueur moyenne des documents
```

- **Avantages:** Meilleure normalisation, performances supérieures
- **Implémentation:** Classe `BM25SearchEngine`

## 🚀 Installation

### Prérequis

- Python 3.7+
- pip

### Installation des dépendances

```bash
pip install -r requirements.txt
```

### Téléchargement des ressources NLTK

Les ressources NLTK (stop words) seront téléchargées automatiquement au premier lancement.

## 📖 Utilisation

### 1. Collecte de Documents

```bash
python crawler.py
```

**Ce module:**
- Collecte 60 articles Wikipedia en français
- Nettoie et extrait le contenu textuel
- Sauvegarde au format JSON dans `data/documents/`
- Affiche les statistiques de collecte

**Sortie attendue:**
```
Total de documents collectés: 60
Total de caractères: 500,000+
Répertoire: data/documents/
```

**Note:** Pour utiliser vos propres fichiers, modifiez la fonction `main()` dans `crawler.py`:
```python
crawler.load_text_directory('chemin/vers/fichiers', extension='.txt')
```

### 2. Indexation

```bash
python indexer.py
```

**Ce module:**
- Charge tous les documents JSON
- Applique le prétraitement (tokenization, stop words, stemming)
- Construit l'index inversé
- Calcule les matrices TF-IDF et BM25
- Sauvegarde l'index dans `index.pkl`

**Sortie attendue:**
```
Nombre de documents: 60
Taille du vocabulaire: 15,000+
Longueur moyenne: 300+ tokens/doc
```

### 3. Recherche Interactive

```bash
python main.py
```

**Interface CLI avec commandes:**
- Tapez votre requête pour rechercher
- `stats` : Statistiques du corpus
- `help` : Aide
- `quit` : Quitter

**Options:**
```bash
# Utiliser BM25 au lieu de TF-IDF
python main.py --model bm25

# Afficher 20 résultats
python main.py --top-k 20

# Combiner les options
python main.py --model bm25 --top-k 15
```

**Exemple de recherche:**
```
🔎 Recherche > intelligence artificielle apprentissage

Requête: 'intelligence artificielle apprentissage'
Modèle: TFIDF
Temps de recherche: 45.23 ms
Résultats trouvés: 10

#1 - Score: 0.8542
──────────────────────────────────────────────────────────────────────
📄 Titre: Intelligence artificielle
🔗 Source: https://fr.wikipedia.org/wiki/Intelligence_artificielle
📝 Extrait: L'intelligence artificielle (IA) est un ensemble de théories...
```

### 3b. Interface Web Streamlit ⭐ BONUS

```bash
streamlit run app.py
```

**Interface Web Moderne avec:**
- 🎨 Design moderne avec gradients et cartes
- 🔍 Barre de recherche interactive
- ⚙️ Sélection du modèle (TF-IDF/BM25)
- 📊 Statistiques du corpus
- 📈 Slider pour nombre de résultats (5-50)
- ⏱️ Temps de recherche affiché
- 📋 Tableau récapitulatif exportable
- 🎯 Cartes de résultats avec extraits

**L'interface s'ouvre automatiquement dans votre navigateur** (généralement http://localhost:8501)

**Fonctionnalités:**
- Recherche en temps réel
- Comparaison visuelle des modèles
- Statistiques détaillées
- Export des résultats
- Interface responsive

**Captures disponibles dans la documentation.**

### 4. Évaluation

```bash
python evaluator.py
```

**Ce module:**
- Charge les requêtes de test depuis `ground_truth.csv`
- Évalue TF-IDF et BM25 sur toutes les requêtes
- Calcule les métriques: Précision, Rappel, F-mesure, MAP, MRR
- Compare les deux modèles
- Génère des courbes Précision-Rappel
- Sauvegarde les résultats en CSV

**Fichiers générés:**
- `evaluation_tfidf.csv` : Résultats détaillés TF-IDF
- `evaluation_bm25.csv` : Résultats détaillés BM25
- `comparison.csv` : Comparaison des modèles
- `precision_recall_tfidf.png` : Courbe P-R pour TF-IDF
- `precision_recall_bm25.png` : Courbe P-R pour BM25

## 📊 Corpus de Documents

**Source:** Articles Wikipedia français

**Thématiques couvertes:**
- Sciences et Technologie (IA, physique quantique, cryptographie)
- Histoire (guerres mondiales, révolution française, empires)
- Géographie (Amazonie, Sahara, Himalaya)
- Philosophie (Socrate, Platon, Descartes, Kant)
- Arts et Culture (Léonard de Vinci, Van Gogh, Tour Eiffel)
- Environnement (changement climatique, biodiversité)
- Espace (système solaire, galaxies, trous noirs)
- Médecine (vaccins, génétique, immunologie)
- Sports (Jeux olympiques, football)

**Caractéristiques:**
- Nombre de documents: 60
- Langue: Français
- Format: JSON avec métadonnées (titre, source, date, contenu)

## 📈 Évaluation et Résultats

### Métriques Implémentées

#### Métriques de Base
- **Précision:** `TP / (TP + FP)` - Proportion de résultats pertinents parmi les retournés
- **Rappel:** `TP / (TP + FN)` - Proportion de documents pertinents retrouvés
- **F-mesure:** `2 × (P × R) / (P + R)` - Moyenne harmonique de P et R

#### Métriques@K
- **Precision@5, Precision@10:** Précision sur les K premiers résultats
- **Recall@5, Recall@10:** Rappel sur les K premiers résultats

#### Métriques Avancées (Bonus)
- **MAP** (Mean Average Precision): Moyenne des AP sur toutes les requêtes
- **MRR** (Mean Reciprocal Rank): Moyenne des rangs réciproques du premier résultat pertinent

### Requêtes de Test

**7 requêtes définies dans `ground_truth.csv`:**
1. `intelligence artificielle apprentissage`
2. `histoire guerre mondiale`
3. `univers espace galaxie`
4. `philosophie pensée`
5. `art peinture renaissance`
6. `changement climatique environnement`
7. `médecine santé vaccin`

### Exemple de Résultats

```
COMPARAISON DES MODÈLES
═══════════════════════════════════════════════════════════════════
Métrique              TF-IDF      BM25        Différence   Meilleur
precision             0.7200      0.7800      +0.0600      BM25
recall                0.6500      0.7100      +0.0600      BM25
f_measure             0.6800      0.7400      +0.0600      BM25
precision@5           0.8000      0.8500      +0.0500      BM25
precision@10          0.7500      0.8000      +0.0500      BM25
average_precision     0.7300      0.7900      +0.0600      BM25
reciprocal_rank       0.8900      0.9200      +0.0300      BM25
```

**Observations:**
- BM25 surpasse TF-IDF sur toutes les métriques
- La normalisation de longueur de BM25 améliore les performances
- MAP et MRR très élevés indiquent un bon ranking

## 🛠️ Détails Techniques

### Prétraitement

**Pipeline complet:**
1. **Tokenization:** Regex `\b[a-zàâäéèêëïîôùûüÿæœç]+\b`
2. **Normalisation:** Minuscules
3. **Stop Words:** Liste NLTK français (132 mots)
4. **Stemming:** SnowballStemmer français

### Index Inversé

**Structure:**
```python
{
  "terme": {
    "doc001": fréquence,
    "doc023": fréquence,
    ...
  },
  ...
}
```

### Matrices de Poids

**TF-IDF Matrix:**
```python
{
  "terme": {
    "doc001": score_tfidf,
    ...
  },
  ...
}
```

**BM25 Matrix:** Structure identique avec scores BM25

## 📦 Livrables

- ✅ Code Python complet et fonctionnel (5 modules)
- ✅ Corpus de 60 documents (JSON)
- ✅ Index sauvegardé (`index.pkl`)
- ✅ Interface CLI utilisable
- ✅ Script d'évaluation avec résultats chiffrés
- ✅ README.md complet
- ✅ Fichiers de résultats (CSV, graphiques)

## 🔬 Reproductibilité

### Reproduction complète

```bash
# 1. Installation
pip install -r requirements.txt

# 2. Collecte (10-15 minutes)
python crawler.py

# 3. Indexation (2-3 minutes)
python indexer.py

# 4. Recherche interactive
python main.py

# 5. Évaluation complète
python evaluator.py
```

### Tests rapides

```bash
# Test d'une requête TF-IDF
echo "intelligence artificielle" | python -c "from search_engine import TFIDFSearchEngine; engine = TFIDFSearchEngine(); print(engine.search(input(), top_k=3))"

# Test d'une requête BM25
python main.py --model bm25
```

## 📚 Références

### Modèles de RI
- Salton & McGill (1983) - Introduction to Modern Information Retrieval
- Robertson & Zaragoza (2009) - The Probabilistic Relevance Framework: BM25 and Beyond

### Technologies
- NLTK: Natural Language Toolkit
- NumPy: Numerical computing
- Pandas: Data manipulation
- Matplotlib: Visualization

## 👨‍💻 Auteur

Projet universitaire - Recherche d'Information

**Date:** Décembre 2025

**Langage:** Python 3

**Licence:** Académique

---

## 📝 Notes Supplémentaires

### Temps d'exécution typiques

- Collecte (60 docs): ~10 min
- Indexation: ~2-3 min
- Recherche: <50 ms par requête
- Évaluation complète: ~1 min

### Limitations

- Corpus en français uniquement
- Sources limitées à Wikipedia
- Pas de gestion de la disponibilité des URLs

### Extensions possibles

- Support multilingue
- Interface web (Flask/FastAPI)
- Recherche par phrases (n-grams)
- Feedback de pertinence
- Clustering de résultats
- Snippet generation avec highlighting

---

**Pour toute question sur l'implémentation, consultez les commentaires dans le code source.**
