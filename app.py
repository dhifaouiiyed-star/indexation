"""
Interface web Streamlit pour le moteur de recherche.
Fonctionnalités équivalentes à main.py avec une interface graphique moderne.
"""

import streamlit as st
import time
from pathlib import Path
import pandas as pd

from search_engine import TFIDFSearchEngine, BM25SearchEngine


# Configuration de la page
st.set_page_config(
    page_title="Mini-Moteur de Recherche",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé pour un design moderne
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(120deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    .result-card {
        background-color: #f8f9fa;
        border-left: 4px solid #667eea;
        padding: 1.5rem;
        margin: 1rem 0;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .result-title {
        font-size: 1.3rem;
        font-weight: bold;
        color: #2c3e50;
        margin-bottom: 0.5rem;
    }
    .result-score {
        display: inline-block;
        background: linear-gradient(120deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-weight: bold;
        font-size: 0.9rem;
    }
    .result-source {
        color: #7f8c8d;
        font-size: 0.9rem;
        margin: 0.5rem 0;
    }
    .result-excerpt {
        color: #34495e;
        font-size: 1rem;
        line-height: 1.6;
        margin-top: 0.8rem;
    }
    .stat-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .stat-value {
        font-size: 2.5rem;
        font-weight: bold;
    }
    .stat-label {
        font-size: 1rem;
        opacity: 0.9;
        margin-top: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_search_engine(model_type: str):
    """
    Charge le moteur de recherche (avec cache pour performances).
    
    Args:
        model_type: 'tfidf' ou 'bm25'
        
    Returns:
        Instance du moteur de recherche
    """
    if model_type == 'tfidf':
        return TFIDFSearchEngine()
    else:
        return BM25SearchEngine()


def format_result_card(rank: int, doc_id: str, score: float, doc: dict, max_excerpt: int = 200):
    """
    Formate un résultat sous forme de carte HTML.
    
    Args:
        rank: Rang du résultat
        doc_id: ID du document
        score: Score de pertinence
        doc: Métadonnées du document
        max_excerpt: Longueur max de l'extrait
        
    Returns:
        HTML formaté
    """
    title = doc.get('title', 'Sans titre')
    source = doc.get('source', 'N/A')
    content = doc.get('content', '')
    
    # Extrait
    excerpt = content[:max_excerpt]
    if len(content) > max_excerpt:
        excerpt += "..."
    
    html = f"""
    <div class="result-card">
        <div>
            <span style="font-size: 1.5rem; color: #667eea; font-weight: bold;">#{rank}</span>
            <span class="result-score">Score: {score:.4f}</span>
        </div>
        <div class="result-title">📄 {title}</div>
        <div class="result-source">🔗 {source}</div>
        <div class="result-excerpt">{excerpt}</div>
    </div>
    """
    
    return html


def display_statistics(engine):
    """
    Affiche les statistiques du corpus dans la sidebar.
    
    Args:
        engine: Moteur de recherche
    """
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Statistiques du Corpus")
    
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    color: white; padding: 1rem; border-radius: 8px; text-align: center;">
            <div style="font-size: 1.8rem; font-weight: bold;">{engine.doc_count}</div>
            <div style="font-size: 0.8rem; opacity: 0.9;">Documents</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); 
                    color: white; padding: 1rem; border-radius: 8px; text-align: center;">
            <div style="font-size: 1.8rem; font-weight: bold;">{len(engine.vocabulary):,}</div>
            <div style="font-size: 0.8rem; opacity: 0.9;">Termes</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.sidebar.markdown(f"""
    - **Langue:** {engine.language}
    - **Longueur moy.:** {engine.avg_doc_length:.1f} tokens
    - **Total tokens:** {engine.total_terms:,}
    """)


def main():
    """Application principale Streamlit."""
    
    # En-tête
    st.markdown('<h1 class="main-header">🔍 Mini-Moteur de Recherche</h1>', unsafe_allow_html=True)
    
    # Vérification de l'index
    if not Path("index.pkl").exists():
        st.error("❌ **Index non trouvé!**")
        st.info("""
        L'index n'existe pas encore. Veuillez exécuter:
        1. `python crawler.py` - Collecte des documents
        2. `python indexer.py` - Indexation
        3. Relancez ensuite: `streamlit run app.py`
        """)
        st.stop()
    
    # === SIDEBAR - Configuration ===
    st.sidebar.title("⚙️ Configuration")
    
    # Sélection du modèle
    model_type = st.sidebar.selectbox(
        "Modèle de recherche",
        options=['tfidf', 'bm25'],
        format_func=lambda x: 'TF-IDF (Similarité Cosinus)' if x == 'tfidf' else 'BM25 (Probabiliste)',
        help="Choisissez le modèle de ranking à utiliser"
    )
    
    # Nombre de résultats
    top_k = st.sidebar.slider(
        "Nombre de résultats",
        min_value=5,
        max_value=50,
        value=10,
        step=5,
        help="Nombre de résultats à afficher"
    )
    
    # Chargement du moteur
    try:
        with st.spinner(f"🔄 Chargement du moteur {model_type.upper()}..."):
            engine = load_search_engine(model_type)
        st.sidebar.success(f"✅ Moteur {model_type.upper()} chargé")
        
        # Affichage des statistiques
        display_statistics(engine)
        
    except Exception as e:
        st.error(f"❌ Erreur lors du chargement: {e}")
        st.stop()
    
    # === ZONE PRINCIPALE - Recherche ===
    st.markdown("---")
    
    # Barre de recherche
    query = st.text_input(
        "🔎 Entrez votre requête",
        placeholder="Ex: intelligence artificielle apprentissage automatique",
        help="Tapez votre recherche en langage naturel"
    )
    
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        search_button = st.button("🔍 Rechercher", type="primary", use_container_width=True)
    
    with col2:
        if st.button("📊 Statistiques détaillées", use_container_width=True):
            st.session_state['show_stats'] = True
    
    with col3:
        if st.button("🗑️ Effacer", use_container_width=True):
            st.session_state['results'] = None
            st.rerun()
    
    # Affichage des statistiques détaillées
    if st.session_state.get('show_stats', False):
        st.markdown("---")
        st.markdown("### 📊 Statistiques Détaillées du Corpus")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-value">{engine.doc_count}</div>
                <div class="stat-label">Documents</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-value">{len(engine.vocabulary):,}</div>
                <div class="stat-label">Termes Uniques</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-value">{engine.total_terms:,}</div>
                <div class="stat-label">Total Tokens</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-value">{int(engine.avg_doc_length)}</div>
                <div class="stat-label">Longueur Moy.</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        st.session_state['show_stats'] = False
    
    # Recherche
    if search_button and query:
        st.markdown("---")
        
        # Exécution de la recherche
        with st.spinner("🔄 Recherche en cours..."):
            start_time = time.time()
            results = engine.search(query, top_k=top_k)
            search_time = (time.time() - start_time) * 1000  # en ms
        
        # Affichage des métadonnées de recherche
        st.markdown(f"""
        ### 🎯 Résultats de la recherche
        
        **Requête:** `{query}`  
        **Modèle:** {model_type.upper()}  
        **Temps de recherche:** {search_time:.2f} ms  
        **Résultats trouvés:** {len(results)}
        """)
        
        if not results:
            st.warning("❌ Aucun résultat trouvé. Essayez avec d'autres termes.")
        else:
            # Affichage des résultats
            st.markdown("---")
            
            for rank, (doc_id, score) in enumerate(results, 1):
                doc = engine.get_document(doc_id)
                result_html = format_result_card(rank, doc_id, score, doc)
                st.markdown(result_html, unsafe_allow_html=True)
            
            # Tableau récapitulatif (optionnel, dans un expander)
            with st.expander("📋 Voir le tableau récapitulatif"):
                df = pd.DataFrame([
                    {
                        'Rang': rank,
                        'ID': doc_id,
                        'Score': f"{score:.4f}",
                        'Titre': engine.get_document(doc_id).get('title', 'N/A')
                    }
                    for rank, (doc_id, score) in enumerate(results, 1)
                ])
                st.dataframe(df, use_container_width=True, hide_index=True)
    
    elif search_button and not query:
        st.warning("⚠️ Veuillez entrer une requête de recherche.")
    
    # === FOOTER ===
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #7f8c8d; padding: 2rem 0;">
        <p>🎓 <strong>Mini-Moteur de Recherche</strong> - Projet Indexation</p>
        <p style="font-size: 0.9rem;">Développé Par Dhifaoui Iyed | 
        Modèles: TF-IDF & BM25 | 
        Interface: Streamlit</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
