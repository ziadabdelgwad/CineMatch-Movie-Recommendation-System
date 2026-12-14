import ast
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import requests
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="CineMatch | Movie Recommendations",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =========================================================
# 2. PATHS
# app.py is expected inside Movie_Recommendation_GUI/
# and the data folder is expected beside that folder.
# =========================================================
APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
DATA_DIR = PROJECT_DIR / "data"

MOVIES_FILE = DATA_DIR / "movies_metadata.csv"
CREDITS_FILE = DATA_DIR / "credits.csv"
KEYWORDS_FILE = DATA_DIR / "keywords.csv"

POSTER_BASE_URL = "https://image.tmdb.org/t/p/w500"
POSTER_PLACEHOLDER = "https://placehold.co/500x750/20232e/ffffff?text=Poster+Unavailable"


# =========================================================
# 3. LIGHTWEIGHT CUSTOM DESIGN
# =========================================================
st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at 10% 0%, rgba(110, 75, 170, 0.16), transparent 30%),
            linear-gradient(135deg, #10111a 0%, #171923 55%, #10131c 100%);
        color: #f4f4f7;
    }
    [data-testid="stHeader"] { background: rgba(0,0,0,0); }
    .main .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1450px; }
    .hero {
        padding: 1.6rem 1.8rem;
        border: 1px solid rgba(255,255,255,.10);
        border-radius: 22px;
        background: linear-gradient(120deg, rgba(91,61,145,.30), rgba(32,39,58,.72));
        margin-bottom: 1.4rem;
    }
    .hero h1 { margin: 0; font-size: 2.6rem; letter-spacing: -.04em; }
    .credit-line { text-align: center; color: #aeb4c8; font-size: .82rem; letter-spacing: .12em; text-transform: uppercase; padding: .8rem 0; opacity: .9; }
    .hero p { color: #c5c8d5; margin: .45rem 0 0 0; font-size: 1.05rem; }
    .section-title { font-size: 1.55rem; font-weight: 750; margin: 1.3rem 0 .8rem 0; }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(29, 32, 45, .88);
        border: 1px solid rgba(255,255,255,.10);
        border-radius: 17px;
    }
    div[data-testid="stMetric"] {
        background: rgba(255,255,255,.045);
        border: 1px solid rgba(255,255,255,.08);
        padding: 13px 16px;
        border-radius: 14px;
    }
    div[data-testid="stMetricLabel"] { color: #bfc4d3; }
    div[data-testid="stMetricValue"] { color: #ffffff; }
    div[data-testid="stVerticalBlockBorderWrapper"] { padding: .55rem; }
    div[data-testid="stImage"] { display: flex; justify-content: center; }
    div[data-testid="stImage"] img { height: 300px; width: 200px; max-width: 100%; object-fit: contain; border-radius: 10px; }
    .movie-title { font-size: 1.08rem; font-weight: 750; line-height: 1.35; margin: .65rem 0 .3rem 0; min-height: 2.8rem; }
    .movie-meta { color: #b9bfd0; font-size: .88rem; margin-bottom: .6rem; }
    .similarity {
        display: inline-block;
        background: rgba(46, 204, 145, .13);
        color: #63e6b1;
        border: 1px solid rgba(99,230,177,.28);
        border-radius: 999px;
        padding: .35rem .7rem;
        font-weight: 750;
        font-size: .9rem;
    }
    div.stButton > button[kind="primary"] {
        border: 0;
        border-radius: 10px;
        font-weight: 750;
        min-height: 2.8rem;
        padding: 0 1.4rem;
        background: linear-gradient(90deg, #8b5cf6, #6366f1);
    }
    div.stButton > button[kind="primary"]:hover { filter: brightness(1.12); }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 4. DATA LOADING
# =========================================================
@st.cache_data(show_spinner=False)
def load_data():
    required_files = [MOVIES_FILE, CREDITS_FILE, KEYWORDS_FILE]
    missing = [str(path) for path in required_files if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "The following dataset file(s) could not be found:\n"
            + "\n".join(missing)
            + "\n\nMake sure the project has this structure:\n"
              "Movie_Grouping_Project/\n"
              "├── data/\n"
              "│   ├── movies_metadata.csv\n"
              "│   ├── credits.csv\n"
              "│   └── keywords.csv\n"
              "└── Movie_Recommendation_GUI/\n"
              "    └── app.py"
        )

    movies = pd.read_csv(MOVIES_FILE, low_memory=False)
    credits = pd.read_csv(CREDITS_FILE, low_memory=False)
    keywords = pd.read_csv(KEYWORDS_FILE, low_memory=False)
    return movies, credits, keywords


# =========================================================
# 5. PREPROCESSING HELPERS
# =========================================================
def safe_parse(value):
    """Safely convert stringified lists/dictionaries into Python lists."""
    if isinstance(value, list):
        return value
    if value is None:
        return []
    if not isinstance(value, str):
        try:
            if pd.isna(value):
                return []
        except (TypeError, ValueError):
            pass
        return []

    value = value.strip()
    if not value:
        return []

    try:
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError, TypeError):
        return []


def extract_names(items):
    return [
        str(item.get("name", "")).strip()
        for item in items
        if isinstance(item, dict) and item.get("name")
    ]


def extract_cast(items, limit=5):
    return [
        str(item.get("name", "")).strip()
        for item in items[:limit]
        if isinstance(item, dict) and item.get("name")
    ]


def extract_director(crew):
    for person in crew:
        if (
            isinstance(person, dict)
            and person.get("job") == "Director"
            and person.get("name")
        ):
            return str(person["name"]).strip()
    return ""


def normalize_ids(df):
    if "id" not in df.columns:
        raise ValueError("A dataset is missing the required 'id' column.")

    result = df.copy()
    result["id"] = pd.to_numeric(result["id"], errors="coerce")
    result = result.dropna(subset=["id"]).copy()
    result["id"] = result["id"].astype("int64")
    # Prevent duplicate-key joins from multiplying movie rows.
    result = result.drop_duplicates(subset=["id"], keep="first")
    return result


@st.cache_data(show_spinner=False)
def preprocess_data(movies, credits, keywords):
    movies = normalize_ids(movies)
    credits = normalize_ids(credits)
    keywords = normalize_ids(keywords)

    required_movie_columns = {"title", "genres"}
    required_credit_columns = {"cast", "crew"}
    required_keyword_columns = {"keywords"}

    if not required_movie_columns.issubset(movies.columns):
        raise ValueError("movies_metadata.csv must contain title and genres columns.")
    if not required_credit_columns.issubset(credits.columns):
        raise ValueError("credits.csv must contain cast and crew columns.")
    if not required_keyword_columns.issubset(keywords.columns):
        raise ValueError("keywords.csv must contain a keywords column.")

    movies["genres"] = movies["genres"].apply(safe_parse)
    keywords["keywords"] = keywords["keywords"].apply(safe_parse)
    credits["cast"] = credits["cast"].apply(safe_parse)
    credits["crew"] = credits["crew"].apply(safe_parse)

    movies["genres_names"] = movies["genres"].apply(extract_names)
    keywords["keywords_names"] = keywords["keywords"].apply(extract_names)
    credits["cast_names"] = credits["cast"].apply(extract_cast)
    credits["director"] = credits["crew"].apply(extract_director)

    movie_data = movies.merge(
        credits[["id", "cast_names", "director"]],
        on="id",
        how="inner",
        validate="one_to_one",
    )
    movie_data = movie_data.merge(
        keywords[["id", "keywords_names"]],
        on="id",
        how="inner",
        validate="one_to_one",
    )

    movie_data["title"] = movie_data["title"].fillna("").astype(str).str.strip()
    movie_data = movie_data[movie_data["title"] != ""].copy()
    movie_data = movie_data.drop_duplicates(subset=["id"], keep="first")
    movie_data = movie_data.reset_index(drop=True)

    for column in ["genres_names", "keywords_names", "cast_names"]:
        movie_data[column] = movie_data[column].apply(
            lambda value: value if isinstance(value, list) else []
        )

    movie_data["director"] = movie_data["director"].fillna("").astype(str)
    movie_data["genres_text"] = movie_data["genres_names"].apply(" ".join)
    movie_data["keywords_text"] = movie_data["keywords_names"].apply(" ".join)
    movie_data["cast_text"] = movie_data["cast_names"].apply(" ".join)
    movie_data["director_text"] = movie_data["director"].astype(str)

    return movie_data


# =========================================================
# 6. TF-IDF FEATURE MATRICES
# =========================================================
def build_tfidf_matrix(texts, max_features=None):
    """Build a TF-IDF matrix; safely handle a feature column that is all empty."""
    cleaned = pd.Series(texts).fillna("").astype(str).tolist()

    if not any(text.strip() for text in cleaned):
        return csr_matrix((len(cleaned), 0), dtype=np.float32)

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        token_pattern=r"(?u)\b\w+\b",
        dtype=np.float32,
    )
    try:
        return vectorizer.fit_transform(cleaned)
    except ValueError as error:
        if "empty vocabulary" in str(error).lower():
            return csr_matrix((len(cleaned), 0), dtype=np.float32)
        raise


@st.cache_data(show_spinner=False)
def build_feature_matrices(genres_text, keywords_text, cast_text, director_text):
    return (
        build_tfidf_matrix(genres_text),
        build_tfidf_matrix(keywords_text, max_features=10000),
        build_tfidf_matrix(cast_text),
        build_tfidf_matrix(director_text),
    )


# =========================================================
# 7. RECOMMENDATION FUNCTION
# =========================================================
def get_recommendations(movie_index, feature_matrices, movie_count, top_n=10):
    genres_matrix, keywords_matrix, cast_matrix, director_matrix = feature_matrices

    weights = (5, 3, 1, 2)
    matrices = (
        genres_matrix,
        keywords_matrix,
        cast_matrix,
        director_matrix,
    )

    final_scores = np.zeros(movie_count, dtype=np.float32)

    for weight, matrix in zip(weights, matrices):
        if matrix.shape[1] == 0:
            continue
        similarities = cosine_similarity(
            matrix[movie_index],
            matrix,
        ).ravel()
        final_scores += weight * similarities

    final_scores /= sum(weights)
    final_scores[movie_index] = -1.0

    # Stable ordering makes results reproducible when scores are tied.
    ranked_indices = np.argsort(-final_scores, kind="stable")
    ranked_indices = [
        index for index in ranked_indices
        if index != movie_index and final_scores[index] >= 0
    ][:top_n]

    return ranked_indices, final_scores[ranked_indices]


# =========================================================
# 8. POSTER DISPLAY
# =========================================================
@st.cache_data(ttl=86400, show_spinner=False)
def fetch_image(image_url):
    """Download an image only when the response is a valid image."""
    try:
        response = requests.get(
            image_url,
            timeout=8,
            headers={"User-Agent": "Mozilla/5.0 CineMatch/1.0"},
        )
        content_type = response.headers.get("Content-Type", "")
        if response.status_code == 200 and content_type.startswith("image/"):
            return response.content
    except requests.RequestException:
        pass
    return None


def get_optional_secret(name):
    """Read an optional API key from Streamlit secrets or environment variables."""
    try:
        value = st.secrets.get(name, "")
    except Exception:
        value = ""
    return value or os.getenv(name, "")


@st.cache_data(ttl=86400, show_spinner=False)
def get_tmdb_poster(tmdb_id, movie_title, release_year, api_key):
    """
    Main recovery source: ask TMDB for the actual movie record and poster.
    Uses the dataset TMDB id first, then searches by exact movie title/year.
    """
    if not api_key:
        return None

    headers = {"accept": "application/json"}
    base = "https://api.themoviedb.org/3"

    try:
        # First try the movie's own TMDB ID from the dataset.
        if tmdb_id is not None and str(tmdb_id).strip().isdigit():
            response = requests.get(
                f"{base}/movie/{int(float(tmdb_id))}",
                params={"api_key": api_key},
                headers=headers,
                timeout=8,
            )
            if response.ok:
                poster_path = response.json().get("poster_path")
                if poster_path:
                    image = fetch_image(f"https://image.tmdb.org/t/p/w500{poster_path}")
                    if image:
                        return image

        # If the ID is absent or invalid, search using title and year.
        if movie_title and str(movie_title).strip():
            params = {"api_key": api_key, "query": str(movie_title).strip()}
            if release_year and str(release_year).isdigit():
                params["year"] = str(release_year)

            response = requests.get(
                f"{base}/search/movie",
                params=params,
                headers=headers,
                timeout=8,
            )
            response.raise_for_status()
            results = response.json().get("results", [])

            wanted = str(movie_title).strip().casefold()
            results.sort(
                key=lambda item: (
                    item.get("title", "").strip().casefold() != wanted,
                    not bool(item.get("poster_path")),
                    -float(item.get("popularity") or 0),
                )
            )
            for item in results:
                poster_path = item.get("poster_path")
                if poster_path:
                    image = fetch_image(f"https://image.tmdb.org/t/p/w500{poster_path}")
                    if image:
                        return image
    except (requests.RequestException, ValueError, TypeError):
        pass

    return None


@st.cache_data(ttl=86400, show_spinner=False)
def get_omdb_poster_by_title(movie_title, release_year, api_key):
    """Search OMDb by exact title/year when an IMDb ID is missing."""
    if not movie_title or not api_key:
        return None
    try:
        params = {"t": str(movie_title).strip(), "apikey": api_key, "type": "movie"}
        if release_year and str(release_year).isdigit():
            params["y"] = str(release_year)
        response = requests.get("https://www.omdbapi.com/", params=params, timeout=8)
        response.raise_for_status()
        poster_url = response.json().get("Poster")
        if poster_url and poster_url != "N/A":
            return fetch_image(poster_url)
    except (requests.RequestException, ValueError, TypeError):
        pass
    return None


@st.cache_data(ttl=86400, show_spinner=False)
def get_omdb_poster(imdb_id, api_key):
    """Second source: OMDb poster, matched by the movie's IMDb ID."""
    if not imdb_id or not api_key:
        return None

    try:
        response = requests.get(
            "https://www.omdbapi.com/",
            params={"i": str(imdb_id), "apikey": api_key},
            timeout=8,
        )
        response.raise_for_status()
        data = response.json()
        poster_url = data.get("Poster")
        if poster_url and poster_url != "N/A":
            return fetch_image(poster_url)
    except (requests.RequestException, ValueError, TypeError):
        pass
    return None


@st.cache_data(ttl=86400, show_spinner=False)
def get_fanart_poster(imdb_id, api_key):
    """Third source: Fanart.tv movie posters, matched by IMDb ID."""
    if not imdb_id or not api_key:
        return None

    try:
        response = requests.get(
            f"https://webservice.fanart.tv/v3/movies/{imdb_id}",
            params={"api_key": api_key},
            timeout=8,
        )
        response.raise_for_status()
        data = response.json()
        posters = data.get("movieposter", [])
        if posters:
            # Prefer English artwork, then use the first available poster.
            posters.sort(key=lambda item: item.get("lang") not in ("en", "00"))
            for item in posters:
                poster_url = item.get("url")
                if poster_url:
                    image_bytes = fetch_image(poster_url)
                    if image_bytes:
                        return image_bytes
    except (requests.RequestException, ValueError, TypeError):
        pass
    return None


def show_poster(poster_path, imdb_id, tmdb_id, movie_title, release_year):
    """
    Poster lookup priority:
    1) Stored TMDB poster_path from the dataset
    2) TMDB API lookup by TMDB ID, then title/year
    3) OMDb by IMDb ID, then title/year
    4) Fanart.tv by IMDb ID
    All fallbacks are movie-poster providers, not general image search.
    """
    if isinstance(poster_path, str) and poster_path.strip():
        raw_path = poster_path.strip()
        if raw_path.startswith(("http://", "https://")):
            poster_urls = [raw_path]
        else:
            poster_urls = [
                f"https://image.tmdb.org/t/p/w500{raw_path}",
                f"https://image.tmdb.org/t/p/w342{raw_path}",
                f"https://image.tmdb.org/t/p/original{raw_path}",
            ]

        for poster_url in poster_urls:
            image_bytes = fetch_image(poster_url)
            if image_bytes:
                st.image(image_bytes, width=205)
                return

    tmdb_key = get_optional_secret("TMDB_API_KEY")
    tmdb_image = get_tmdb_poster(
        str(tmdb_id or ""),
        str(movie_title or ""),
        str(release_year or ""),
        tmdb_key,
    )
    if tmdb_image:
        st.image(tmdb_image, width=205)
        return

    omdb_key = get_optional_secret("OMDB_API_KEY")
    omdb_image = get_omdb_poster(str(imdb_id or ""), omdb_key)
    if not omdb_image:
        omdb_image = get_omdb_poster_by_title(
            str(movie_title or ""), str(release_year or ""), omdb_key
        )
    if omdb_image:
        st.image(omdb_image, width=205)
        return

    fanart_key = get_optional_secret("FANART_API_KEY")
    fanart_image = get_fanart_poster(str(imdb_id or ""), fanart_key)
    if fanart_image:
        st.image(fanart_image, width=205)
        return

    st.image(POSTER_PLACEHOLDER, width=205)


# =========================================================
# 9. MAIN APPLICATION
# =========================================================
def main():
    st.markdown('<div class="credit-line">Prepared by Zezo</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hero">
            <h1>🎬 CineMatch</h1>
            <p>Your next favorite movie is one recommendation away.</p>
            <p>Hybrid Content-Based Movie Recommendation System</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        with st.spinner("Loading movie datasets..."):
            movies, credits, keywords = load_data()

        stat1, stat2, stat3 = st.columns(3)
        stat1.metric("🎞️ Movies Dataset", f"{len(movies):,}")
        stat2.metric("🎭 Credits Records", f"{len(credits):,}")
        stat3.metric("🔎 Keywords Records", f"{len(keywords):,}")

        with st.spinner("Cleaning data and preparing movie features..."):
            movies_processed = preprocess_data(movies, credits, keywords)

        if movies_processed.empty:
            st.error("No movies remained after preprocessing. Please check the dataset files.")
            st.stop()

        with st.spinner("Building the recommendation engine..."):
            feature_matrices = build_feature_matrices(
                tuple(movies_processed["genres_text"]),
                tuple(movies_processed["keywords_text"]),
                tuple(movies_processed["cast_text"]),
                tuple(movies_processed["director_text"]),
            )

        st.success("CineMatch is ready. Choose a movie to discover similar titles.")

        info1, info2, info3 = st.columns(3)
        info1.metric("Movies Ready", f"{len(movies_processed):,}")
        info2.metric("Unique Movie IDs", f"{movies_processed['id'].nunique():,}")
        info3.metric(
            "Duplicate IDs",
            f"{movies_processed['id'].duplicated().sum():,}",
        )

        st.divider()
        st.markdown('<div class="section-title">🍿 Find Your Next Movie</div>', unsafe_allow_html=True)

        # Keep the selected title and matching row index together.
        title_options = (
            movies_processed[["title"]]
            .drop_duplicates()
            .sort_values("title")["title"]
            .tolist()
        )

        selected_title = st.selectbox(
            "Search or select a movie",
            options=title_options,
            index=title_options.index("The Dark Knight")
            if "The Dark Knight" in title_options else 0,
            help="Start typing a movie title to find it quickly.",
        )

        if st.button("✨ Get Recommendations", type="primary", use_container_width=False):
            matching_indices = movies_processed.index[
                movies_processed["title"] == selected_title
            ].tolist()

            if not matching_indices:
                st.warning("The selected movie could not be found. Please choose another title.")
                return

            selected_index = matching_indices[0]

            with st.spinner("Finding movies with similar content..."):
                top_indices, scores = get_recommendations(
                    selected_index,
                    feature_matrices,
                    len(movies_processed),
                    top_n=10,
                )

            if not top_indices:
                st.info("No similar movies were found for this title.")
                return

            selected_movie = movies_processed.iloc[selected_index]
            selected_year = (
                str(selected_movie.get("release_date", ""))[:4]
                if pd.notna(selected_movie.get("release_date"))
                else "Year unknown"
            )

            st.markdown(
                f"### Recommendations similar to **{selected_title}**"
            )
            st.caption(
                f"Selected movie: {selected_title} · {selected_year} · "
                f"{len(top_indices)} recommendations"
            )

            recommendations = movies_processed.iloc[top_indices].copy()
            recommendations["similarity_score"] = scores * 100

            # Three cards per row: poster first, then movie information.
            for start in range(0, len(recommendations), 3):
                batch = recommendations.iloc[start:start + 3]
                columns = st.columns(3, gap="medium")

                for column, (_, movie) in zip(columns, batch.iterrows()):
                    with column:
                        with st.container(border=True):
                            release_value = movie.get("release_date")
                            poster_year = str(release_value)[:4] if pd.notna(release_value) else ""
                            show_poster(
                                movie.get("poster_path"),
                                movie.get("imdb_id", ""),
                                movie.get("id", ""),
                                movie.get("title", ""),
                                poster_year,
                            )

                            st.markdown(
                                f'<div class="movie-title">{movie["title"]}</div>',
                                unsafe_allow_html=True,
                            )

                            release_date = movie.get("release_date")
                            if pd.notna(release_date) and str(release_date).strip():
                                year = str(release_date)[:4]
                            else:
                                year = "Year unknown"

                            st.markdown(
                                f'<div class="movie-meta">📅 Release year: {year}</div>',
                                unsafe_allow_html=True,
                            )

                            st.markdown(
                                f'<span class="similarity">Similarity: '
                                f'{movie["similarity_score"]:.2f}%</span>',
                                unsafe_allow_html=True,
                            )

                            genres = movie.get("genres_names", [])
                            if genres:
                                st.caption("🎭 " + " · ".join(genres[:3]))

        with st.expander("ℹ️ About CineMatch"):
            st.write(
                "CineMatch compares movie genres, keywords, the first five cast "
                "members, and director information using TF-IDF and cosine similarity."
            )
            st.write(
                "Feature weights: Genres = 5, Keywords = 3, Cast = 1, Director = 2. "
                "The final score is the weighted average of the four similarity scores."
            )

    except FileNotFoundError as error:
        st.error(str(error))
    except pd.errors.EmptyDataError:
        st.error("One of the CSV files is empty. Please check the files in the data folder.")
    except Exception as error:
        st.error(f"An unexpected error occurred: {error}")
        st.caption("Check that all three CSV files are in the project's data folder.")



    st.markdown("---")
    st.markdown('<div class="credit-line">Prepared by Zezo · CineMatch</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
