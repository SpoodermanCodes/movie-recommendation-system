# 🎬 Movie Recommendation System using Machine Learning

A **Machine Learning project** designed to recommend movies based on user preferences and content similarity. The project uses **Python**, **Scikit-learn**, and advanced ML algorithms to provide personalized movie suggestions with a **Netflix-style web interface**.

---

## 📁 Features

### 🎯 Recommendation Algorithms
- 📊 **Content-Based Filtering** - Recommends movies similar to your favorites  
- 👥 **Collaborative Filtering** - Suggests movies based on user behavior patterns  
- 🔥 **Popular Movies** - Discover trending and highly-rated films  
- 🔍 **Smart Search** - Fuzzy matching with typo tolerance  

### 🚀 Performance Optimizations
- ⚡ **80% Memory Reduction** - Optimized algorithms for faster processing  
- 🎯 **Multi-Factor Scoring** - Content + Genre + Year + Popularity matching  
- 📱 **Responsive Design** - Netflix-style dark theme interface  
- 🔄 **Real-time Predictions** - Instant recommendations via REST API  

### 🎨 Web Interface
- 🌙 **Netflix-inspired UI** - Dark theme with red accents  
- 📱 **Mobile Responsive** - Works on all devices  
- 🎭 **Interactive Cards** - Hover effects and smooth animations  
- 📊 **Similarity Metrics** - Shows match scores and breakdowns  

---

## 🛠️ Technologies Used
- **Programming Language:** Python 3.x  
- **ML Libraries:** scikit-learn, pandas, numpy  
- **Web Framework:** Flask  
- **Frontend:** HTML5, CSS3, JavaScript  
- **Model Storage:** Pickle (.pkl) format  
- **Algorithms:** TF-IDF, SVD, Cosine Similarity  

---

## 📂 Folder Structure

```
MOVIE_RECOMMENDATION_SYSTEM/
├── movieTrain.py                    # ML model training & algorithms
├── movieFlask.py                    # Flask web server & API endpoints
├── templates/
│   └── index.html                   # Netflix-style web interface
├── requirements.txt                 # Python dependencies
├── setup.py                         # Package installation
├── .gitignore                       # Git ignore rules
├── LICENSE                          # MIT license
├── README.md                        # Project documentation
├── movie_recommender_model.pkl      # Trained ML model (generated after training)
├── movies_metadata.csv              # Movie dataset (download required)
└── ratings_small.csv                # User ratings dataset (download required)
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+  
- pip (Python package manager)  
- Movie datasets (MovieLens)  

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/SpoodermanCodes/movie-recommendation-system
   cd MOVIE_RECOMMENDATION_SYSTEM
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   
   *Or install as package:*
   ```bash
   pip install -e .
   ```

3. **Download datasets** (Required - not included in repository)
   - Download `movies_metadata.csv` and `ratings_small.csv`
   - Available from [MovieLens Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset)
   - Place both CSV files in the project root directory

4. **Train the model**
   ```bash
   python movieTrain.py
   ```
   *This creates `movie_recommender_model.pkl` (takes 2-5 minutes)*

5. **Run the web application**
   ```bash
   python movieFlask.py
   ```

6. **Open browser**
   ```
   http://localhost:5000
   ```

---

## 📜 How It Works

1. **Data Processing**  
   Filters movies with 20+ ratings and users with 10+ ratings for performance.

2. **Content-Based Algorithm**  
   Uses TF-IDF vectorization and cosine similarity with genre/year weighting.

3. **Collaborative Filtering**  
   Employs SVD matrix factorization to predict user preferences.

4. **Multi-Factor Scoring**  
   - Content Similarity (60%)  
   - Genre Overlap (25%)  
   - Release Year Proximity (10%)  
   - Popularity Bonus (5%)

5. **Web Interface**  
   Flask serves REST API endpoints consumed by Netflix-style frontend.

---

## 🏗️ Architecture

- **`movieTrain.py`** → ML model training, data preprocessing, recommendation algorithms  
- **`movieFlask.py`** → Flask web server, API endpoints, model loading  
- **`index.html`** → Netflix-style UI with responsive design  
- **`.pkl model`** → Trained recommendation system stored as pickle file  

---

## 🔧 API Endpoints

### Movie Recommendations
- `GET /api/popular` - Get top popular movies  
- `POST /api/content_recommend` - Content-based recommendations  
- `POST /api/collaborative_recommend` - Collaborative filtering  
- `GET /api/search_movies` - Search movies with fuzzy matching  
- `GET /api/stats` - Dataset statistics  

### Request Examples
```javascript
// Content-based recommendations
POST /api/content_recommend
{
  "movie_title": "The Matrix",
  "count": 10
}

// Collaborative filtering
POST /api/collaborative_recommend  
{
  "user_id": 123,
  "count": 10
}
```

---

## 🌟 Key ML Features Used

- **Data Preprocessing**: Smart filtering, genre extraction, feature engineering  
- **TF-IDF Vectorization**: Text analysis for content similarity  
- **SVD Matrix Factorization**: Collaborative filtering with dimensionality reduction  
- **Cosine Similarity**: Content matching algorithm  
- **Fuzzy String Matching**: Typo-tolerant search  
- **Model Persistence**: Pickle for saving & loading trained models  

---

## ⚡ Performance Optimizations

> **Note**: This is a **simplified, optimized version** for better performance and device compatibility.

- **Memory Usage**: Reduced from 2-3GB to ~500MB  
- **Training Time**: Optimized from 10-15 minutes to 2-5 minutes  
- **Dataset Filtering**: Only popular movies (20+ ratings) and active users (10+ ratings)  
- **On-Demand Computation**: Calculate similarities when needed  
- **Reduced Model Complexity**: TF-IDF features (5000→1500), SVD components (50→25)

### 🔧 Full Dataset Version
To use the **complete 45,000 movies** dataset, remove these filtering lines in `movieTrain.py`:
```python
# REMOVE THESE LINES FOR FULL DATASET:
# Line ~65-70: movie_rating_counts = self.ratings_df['movieId'].value_counts()
# Line ~66-67: popular_movies = movie_rating_counts[movie_rating_counts >= 20].index
# Line ~71-73: user_rating_counts = self.ratings_df['userId'].value_counts()
# Line ~74-75: active_users = user_rating_counts[user_rating_counts >= 10].index
```
**Warning**: Full dataset requires 2-3GB RAM and 10-15 minutes training time.  

---

## 🚀 GitHub Setup & Deployment

### 📚 Repository Setup
```bash
# Initialize Git repository
git init
git add .
git commit -m "Initial commit: Movie Recommendation System"

# Connect to GitHub
git remote add origin https://github.com/yourusername/movie-recommendation-system.git
git push -u origin main
```

### 📝 Important Notes
- **Dataset files** (`*.csv`) are excluded from Git due to size
- **Model files** (`*.pkl`) are excluded - users must train locally
- Users need to download datasets from [MovieLens](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset)

### 🌐 Deployment Options
1. **Local Development**: `python movieFlask.py`  
2. **Production**: Gunicorn + Nginx  
3. **Cloud**: AWS/Heroku with environment variables  
4. **Docker**: Containerize for scalable deployment  

---

## 🎯 Sample Recommendations

**Input**: "The Matrix"  
**Output**: Sci-fi action movies from late 90s/early 2000s with similar themes

**Features**:
- Genre matching bonus for sci-fi/action films  
- Year proximity bonus for movies from same era  
- Content similarity based on plot descriptions  
- Popularity weighting for well-known films  

---

## 📊 Dataset Requirements

### Current Optimized Version:
- **Movies**: ~8,000 popular movies (filtered from 45,000)  
- **Ratings**: ~80,000 ratings from active users  
- **Filtering**: Movies with 20+ ratings, Users with 10+ ratings  
- **Format**: CSV files with proper encoding

### Full Dataset (if filters removed):
- **Movies**: ~45,000 movies with metadata  
- **Ratings**: ~100,000 user ratings  
- **Memory**: 2-3GB RAM required  
- **Training**: 10-15 minutes  

---

## 🔮 Future Enhancements

- 🎭 **Deep Learning**: Neural collaborative filtering  
- 🖼️ **Image Analysis**: Movie poster similarity  
- 🎵 **Audio Features**: Soundtrack-based recommendations  
- 📱 **Mobile App**: React Native implementation  
- 🔄 **Real-time Updates**: Live rating integration  

---
