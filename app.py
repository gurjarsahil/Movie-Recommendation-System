import pickle
import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import os

# Configure page
st.set_page_config(
    page_title="Movie Recommender",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Load your dataset with error handling
@st.cache_resource
def load_data():
    """Load movie data and TF-IDF vectorizer with caching for performance."""
    try:
        df = pd.read_csv("clustered_df.csv")
        overview_tfidf = pickle.load(open("overview_tfidf.pkl", 'rb'))
        return df, overview_tfidf
    except FileNotFoundError as e:
        st.error(f"Error: Required file not found - {e}")
        st.stop()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.stop()

df, overview_tfidf = load_data()


def recommend_movies(title, df, overview_tfidf, num_recommendations=6):
    """
    Recommend movies based on cosine similarity within the same cluster.
    
    Args:
        title: Movie title to get recommendations for
        df: DataFrame containing movie data
        overview_tfidf: TF-IDF vectorizer object
        num_recommendations: Number of movies to recommend
        
    Returns:
        DataFrame with recommended movies or error message
    """
    if title not in df['Series_Title'].values:
        return "Movie not found in dataset."

    try:
        cluster_label = df[df['Series_Title'] == title]['Cluster'].values[0]
        cluster_movies = df[df['Cluster'] == cluster_label]
        movie_vector = overview_tfidf[df[df['Series_Title'] == title].index[0]]
        similarities = cosine_similarity(movie_vector, overview_tfidf[cluster_movies.index]).flatten()
        similar_indices = similarities.argsort()[-(num_recommendations + 1):-1][::-1]
        recommendations = cluster_movies.iloc[similar_indices][['Series_Title', 'Overview', 'IMDB_Rating', 'Poster_Link']]
        return recommendations.reset_index(drop=True)
    except Exception as e:
        return f"Error generating recommendations: {e}"


# Streamlit UI
st.title("🎬 Movie Recommendation System")
st.write("Find similar movies based on your favorite film!")

# Sidebar for additional settings
with st.sidebar:
    st.header("Settings")
    num_recommendations = st.slider("Number of recommendations", 3, 12, 6)
    st.markdown("---")
    st.info("This app uses DBSCAN clustering and TF-IDF vectorization to recommend movies similar to your selection.")

# Main content
movie_list = sorted(df['Series_Title'].unique())
selected_movie = st.selectbox("Select a Movie", movie_list, help="Choose a movie to get recommendations")

# Display selected movie info
if selected_movie:
    movie_info = df[df['Series_Title'] == selected_movie].iloc[0]
    col1, col2 = st.columns([1, 3])
    with col1:
        st.image(movie_info['Poster_Link'], width=100)
    with col2:
        st.write(f"**Rating:** {movie_info['IMDB_Rating']} ⭐")
        st.write(f"**Overview:** {movie_info['Overview'][:100]}...")

st.markdown("---")

if st.button("🎯 Get Recommendations", key="recommend_btn"):
    with st.spinner("Finding similar movies..."):
        output = recommend_movies(selected_movie, df, overview_tfidf, num_recommendations)

        if isinstance(output, str):
            st.error(output)
        else:
            st.success(f"Found {len(output)} similar movies!")
            for i in range(0, len(output), 3):
                cols = st.columns(3)
                for j in range(3):
                    if i + j < len(output):
                        row = output.iloc[i + j]
                        with cols[j]:
                            st.markdown(f"### {row['Series_Title']}")
                            try:
                                st.image(row['Poster_Link'], width=150, use_column_width=True)
                            except:
                                st.warning("Poster not available")
                            st.write(f"**IMDB Rating:** {row['IMDB_Rating']} ⭐")
                            st.write(f"**Overview:** {row['Overview'][:60]}...")
                            st.markdown("---")


# Footer
st.markdown("---")
col1, col2, col3 = st.columns(3)
with col2:
    st.markdown("<div style='text-align: center; color: #ff6b6b; font-size: 16px; font-weight: bold;'>Made with ❤️ by Sahil</div>", unsafe_allow_html=True)

# Additional info
with st.expander("ℹ️ About This App"):
    st.markdown("""
    ### Movie Recommendation System
    
    This application uses advanced machine learning techniques to recommend movies:
    
    - **Clustering**: DBSCAN algorithm groups similar movies
    - **Vectorization**: TF-IDF transforms movie overviews into numerical vectors
    - **Similarity**: Cosine similarity measures how similar movies are
    
    **Features:**
    - Browse thousands of movies from the IMDB top 1000 list
    - Adjust number of recommendations (3-12 movies)
    - View movie ratings and overviews
    - Discover movies in the same cluster
    
    Built with ❤️ using Streamlit and Scikit-learn
    """)
