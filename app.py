import streamlit as st
import random
import json
from sentence_transformers import SentenceTransformer, util

# ---- Load curated movies ----
with open("curated_movies.json", "r", encoding="utf-8") as f:
    movies = json.load(f)

# ---- Load embedding model for similarity queries ----
model = SentenceTransformer("all-MiniLM-L6-v2")
movie_texts = [movie["description"] for movie in movies]
movie_embeddings = model.encode(movie_texts, convert_to_tensor=True)

# ---- Helper functions ----
def recommend_random():
    movie = random.choice(movies)
    return f"{movie['movie_name']} - {movie.get('genre', 'Unknown')}"

def recommend_by_text(user_text, top_n=1):
    query_emb = model.encode(user_text, convert_to_tensor=True)
    scores = util.cos_sim(query_emb, movie_embeddings)[0]
    top_results = scores.topk(top_n)
    results = []
    for idx, score in zip(top_results.indices, top_results.values):
        movie = movies[idx]
        results.append({
            "movie_name": movie["movie_name"],
            "genre": movie.get("genre"),
            "description": movie.get("description"),
        })
    return results

# ---- Streamlit frontend ----
st.title("🎬 AI Movie Recommender")

st.write("Choose how you want a movie recommendation:")

# Button 1: Random movie
if st.button("Recommend Random Movie"):
    movie = recommend_random()
    st.success(f"🎥 {movie}")

# Button 2: Recommend by mood
if st.button("Recommend by Mood"):
    mood = st.radio("Select your mood:", ("Happy", "Sad", "Angry", "Lazy"))
    if mood:
        results = recommend_by_text(f"I feel {mood.lower()}", top_n=1)
        movie = results[0]
        st.success(f"🎥 {movie['movie_name']} - {movie.get('genre', 'Unknown')}")
        if movie.get("description"):
            st.write(movie["description"])

# Button 3: Recommend by occasion
if st.button("Recommend by Occasion"):
    occasion = st.radio("Select your occasion:", ("Alone", "With Partner", "With Family", "With Friends"))
    if occasion:
        results = recommend_by_text(f"Best movie to watch {occasion.lower()}", top_n=1)
        movie = results[0]
        st.success(f"🎥 {movie['movie_name']} - {movie.get('genre', 'Unknown')}")
        if movie.get("description"):
            st.write(movie["description"])
