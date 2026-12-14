# 🎬 CineMatch – Movie Recommendation System

A **Hybrid Content-Based Movie Recommendation System** that helps users discover movies based on their interests and similarities between movies.

CineMatch uses movie metadata, genres, keywords, cast, and directors to generate relevant recommendations through an interactive **Streamlit GUI**.

## ✨ Features

- **Movie Clustering:** Groups similar movies using K-Means clustering.
- **Content-Based Recommendations:** Finds movies with similar characteristics.
- **Hybrid Recommendation System:** Combines multiple movie features to improve recommendation relevance.
- **Interactive GUI:** A user-friendly Streamlit interface for exploring movies and recommendations.
- **Movie Information:** Displays available movie details and metadata.
- **Data Analysis & Visualization:** Includes preprocessing, clustering evaluation, and visual analysis.

## 🧠 Machine Learning

The project explores multiple clustering algorithms:

- K-Means
- Hierarchical Clustering
- Gaussian Mixture Model (GMM)
- DBSCAN

The final clustering approach uses **K-Means with 20 clusters**.

The feature representation is built using:
- Genres
- Keywords
- Cast
- Directors

TF-IDF and feature weighting are used to represent movie information, followed by dimensionality reduction using Truncated SVD.

## 🛠️ Technologies Used

- Python
- Pandas & NumPy
- Scikit-learn
- Matplotlib & Seaborn
- Streamlit
- Jupyter Notebook
- Git & GitHub

## 📁 Project Structure

```text
CineMatch-Movie-Recommendation-System/
│
├── data/
│   ├── movies_metadata.csv
│   ├── credits.csv
│   ├── keywords.csv
│   └── ...
│
├── Movie_Recommendation_GUI/
│   ├── app.py
│   └── .streamlit/
│       └── secrets.toml
│
├── 01_Movie_Grouping.ipynb
├── 02_Movie_Grouping_Final_Complete_Organized.ipynb
├── .gitignore
└── README.md
```

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/ziadabdelgwad/CineMatch-Movie-Recommendation-System.git
cd CineMatch-Movie-Recommendation-System
```

### 2. Create and Activate a Virtual Environment

```bash
python -m venv venv
```

On Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset

Download the required movie datasets and place the CSV files inside the `data/` directory.

The project uses movie metadata, credits, and keywords datasets.

**Note:** Dataset files are not included in this repository because of their large size.

### 5. Configure API Keys

Create a `secrets.toml` file inside:

```text
Movie_Recommendation_GUI/.streamlit/
```

Add your own API credentials:

```toml
TMDB_API_KEY = "YOUR_TMDB_API_KEY"
OMDB_API_KEY = "YOUR_OMDB_API_KEY"
FANART_API_KEY = "YOUR_FANART_API_KEY"
```

Never upload your actual API keys or secrets to GitHub.

### 6. Run the Application

```bash
cd Movie_Recommendation_GUI
streamlit run app.py
```

The application will open in your browser.

## 📊 Project Results

The project includes:

- Data cleaning and preprocessing.
- Feature extraction and engineering.
- Movie clustering and evaluation.
- Comparison of multiple clustering algorithms.
- Interactive movie recommendation interface.

## 👨‍💻 Author

**Ziad Abdelgwad**

GitHub: [@ziadabdelgwad](https://github.com/ziadabdelgwad)

---

⭐ If you find this project interesting, feel free to explore the repository!
