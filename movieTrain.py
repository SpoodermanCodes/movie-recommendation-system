import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import pickle
import warnings
import ast
from difflib import SequenceMatcher
warnings.filterwarnings('ignore')

class MovieRecommendationSystem:
    def __init__(self):
        self.movies_df = None
        self.ratings_df = None
        
        # Models
        self.content_model = None
        self.collaborative_model = None
        
        # Vectorizers and matrices
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.user_item_matrix = None
        self.movie_indices = {}
        
    def load_data(self):
        """Load the datasets"""
        try:
            # Load datasets
            print("Loading movies metadata...")
            self.movies_df = pd.read_csv('movies_metadata.csv', low_memory=False)
            print("Loading ratings...")
            self.ratings_df = pd.read_csv('ratings_small.csv')
            
            print("Data loaded successfully!")
            print(f"Movies: {len(self.movies_df)}")
            print(f"Ratings: {len(self.ratings_df)}")
            
        except FileNotFoundError as e:
            print(f"Error loading data: {e}")
            print("Please ensure movies_metadata.csv and ratings_small.csv are in the current directory")
            return False
        return True
    
    def preprocess_data(self):
        """Clean and preprocess the data with filtering for performance"""
        print("Preprocessing data...")
        
        # Clean movies data
        self.movies_df = self.movies_df.drop_duplicates(subset=['id'])
        
        # Convert id to numeric, drop invalid entries
        self.movies_df['id'] = pd.to_numeric(self.movies_df['id'], errors='coerce')
        self.movies_df = self.movies_df.dropna(subset=['id'])
        self.movies_df['id'] = self.movies_df['id'].astype(int)
        
        # Fill missing values
        self.movies_df['overview'] = self.movies_df['overview'].fillna('')
        self.movies_df['genres'] = self.movies_df['genres'].fillna('[]')
        self.movies_df['title'] = self.movies_df['title'].fillna('Unknown')
        
        # Convert numeric columns
        numeric_columns = ['vote_average', 'vote_count', 'popularity', 'runtime']
        for col in numeric_columns:
            if col in self.movies_df.columns:
                self.movies_df[col] = pd.to_numeric(self.movies_df[col], errors='coerce')
                self.movies_df[col] = self.movies_df[col].fillna(0)
        
        # PERFORMANCE OPTIMIZATION: Filter movies with sufficient ratings
        # REMOVE THESE LINES FOR FULL 45K MOVIES DATASET (requires 2-3GB RAM):
        movie_rating_counts = self.ratings_df['movieId'].value_counts()
        popular_movies = movie_rating_counts[movie_rating_counts >= 20].index
        self.movies_df = self.movies_df[self.movies_df['id'].isin(popular_movies)]
        
        # Filter ratings for popular movies only
        self.ratings_df = self.ratings_df[self.ratings_df['movieId'].isin(popular_movies)]
        
        # Filter users with sufficient ratings
        user_rating_counts = self.ratings_df['userId'].value_counts()
        active_users = user_rating_counts[user_rating_counts >= 10].index
        self.ratings_df = self.ratings_df[self.ratings_df['userId'].isin(active_users)]
        # END OF LINES TO REMOVE FOR FULL DATASET
        
        # Process genres
        self.movies_df['genres_processed'] = self.movies_df['genres'].apply(self.extract_genre_names)
        
        # Create enhanced content features
        self.movies_df['content_features'] = (
            self.movies_df['overview'] + ' ' +
            (self.movies_df['genres_processed'] + ' ') * 2  # Weight genres more
        )
        
        # Create movie title index for faster lookup
        self.movie_indices = {title.lower(): idx for idx, title in enumerate(self.movies_df['title'])}
        
        print("Data preprocessing completed!")
        print(f"Final movies count: {len(self.movies_df)} (filtered for performance)")
        print(f"Final ratings count: {len(self.ratings_df)} (filtered for performance)")
    
    def extract_genre_names(self, genres_str):
        """Extract genre names from the genres JSON string"""
        try:
            genres = ast.literal_eval(genres_str)
            return ' '.join([genre['name'] for genre in genres if 'name' in genre])
        except:
            return ''
    
    def build_content_based_model(self):
        """Build optimized content-based recommendation model"""
        print("Building content-based model...")
        
        # Create TF-IDF matrix with reduced features for performance
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=1500,  # Reduced from 5000 for performance (change to 5000 for full dataset)
            stop_words='english',
            lowercase=True,
            ngram_range=(1, 2)
        )
        
        # Store TF-IDF matrix instead of full similarity matrix
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.movies_df['content_features'])
        
        print("Content-based model built successfully!")
    
    def build_collaborative_filtering_model(self):
        """Build optimized collaborative filtering model"""
        print("Building collaborative filtering model...")
        
        # Create user-item matrix
        self.user_item_matrix = self.ratings_df.pivot_table(
            index='userId', 
            columns='movieId', 
            values='rating'
        ).fillna(0)
        
        # Use SVD with reduced components for performance
        self.collaborative_model = TruncatedSVD(n_components=25, random_state=42)  # Reduced from 50 (change to 50 for full dataset)
        self.collaborative_model.fit(self.user_item_matrix)
        
        print("Collaborative filtering model built successfully!")
    
    def evaluate_models(self):
        """Evaluate the recommendation models"""
        print("Evaluating collaborative filtering model...")
        
        # Split ratings data for evaluation
        train_ratings, test_ratings = train_test_split(
            self.ratings_df, test_size=0.2, random_state=42
        )
        
        # Create training matrix
        train_matrix = train_ratings.pivot_table(
            index='userId', columns='movieId', values='rating'
        ).fillna(0)
        
        # Train SVD on training data
        svd_eval = TruncatedSVD(n_components=50, random_state=42)
        svd_eval.fit(train_matrix)
        
        # Reconstruct the matrix
        reconstructed = svd_eval.inverse_transform(svd_eval.transform(train_matrix))
        
        # Create test matrix with same structure
        test_matrix = test_ratings.pivot_table(
            index='userId', columns='movieId', values='rating'
        ).fillna(0)
        
        # Align test matrix with training matrix structure
        test_aligned = test_matrix.reindex(
            index=train_matrix.index, 
            columns=train_matrix.columns, 
            fill_value=0
        )
        
        # Calculate RMSE for non-zero ratings in test set
        mask = test_aligned > 0
        if mask.sum().sum() > 0:
            true_ratings = test_aligned.values[mask]
            pred_ratings = reconstructed[mask]
            
            rmse = np.sqrt(mean_squared_error(true_ratings, pred_ratings))
            mae = mean_absolute_error(true_ratings, pred_ratings)
            
            print(f"Collaborative Filtering - RMSE: {rmse:.4f}, MAE: {mae:.4f}")
            return {'rmse': rmse, 'mae': mae}
        
        print("No test data available for evaluation")
        return {'rmse': 0, 'mae': 0}
    
    def get_content_recommendations(self, movie_title, n_recommendations=10):
        """Enhanced content-based recommendations with multi-factor scoring"""
        movie_idx = self._find_movie_index(movie_title)
        if movie_idx is None:
            return []
        
        source_movie = self.movies_df.iloc[movie_idx]
        
        # Content similarity
        movie_vector = self.tfidf_matrix[movie_idx]
        content_sim = cosine_similarity(movie_vector, self.tfidf_matrix).flatten()
        
        # Multi-factor scoring
        scores = []
        source_genres = set(self.extract_genre_names(source_movie['genres']).split())
        source_year = self._extract_year(source_movie.get('release_date'))
        
        for idx, sim in enumerate(content_sim):
            if idx == movie_idx:  # Skip self
                continue
                
            candidate = self.movies_df.iloc[idx]
            
            # Genre overlap bonus
            candidate_genres = set(self.extract_genre_names(candidate['genres']).split())
            genre_overlap = len(source_genres & candidate_genres) / max(len(source_genres | candidate_genres), 1)
            
            # Year proximity bonus
            candidate_year = self._extract_year(candidate.get('release_date'))
            year_bonus = self._year_similarity(source_year, candidate_year)
            
            # Popularity bonus (normalized vote_count)
            pop_bonus = min(candidate.get('vote_count', 0) / 1000, 1.0) * 0.1
            
            # Combined score
            final_score = sim * 0.6 + genre_overlap * 0.25 + year_bonus * 0.1 + pop_bonus
            scores.append((idx, final_score, sim, genre_overlap))
        
        # Sort by combined score
        scores.sort(key=lambda x: x[1], reverse=True)
        
        recommendations = []
        for idx, final_score, content_sim, genre_overlap in scores[:n_recommendations]:
            movie = self.movies_df.iloc[idx]
            recommendations.append({
                'title': movie['title'],
                'genres': self.extract_genre_names(movie['genres']),
                'overview': movie['overview'][:200] + '...' if len(movie['overview']) > 200 else movie['overview'],
                'vote_average': movie.get('vote_average', 0),
                'similarity': round(final_score, 3),
                'content_match': round(content_sim, 3),
                'genre_match': round(genre_overlap, 3),
                'year': str(movie.get('release_date', ''))[:4] if pd.notna(movie.get('release_date')) else 'N/A'
            })
        
        return recommendations
    
    def _extract_year(self, date_str):
        """Extract year from date string"""
        try:
            return int(str(date_str)[:4]) if pd.notna(date_str) else 2000
        except:
            return 2000
    
    def _year_similarity(self, year1, year2):
        """Calculate year proximity bonus"""
        diff = abs(year1 - year2)
        if diff <= 2: return 1.0
        elif diff <= 5: return 0.8
        elif diff <= 10: return 0.5
        else: return 0.2
    
    def _find_movie_index(self, movie_title):
        """Find movie index with fuzzy matching"""
        movie_title_lower = movie_title.lower()
        
        # Exact match first
        if movie_title_lower in self.movie_indices:
            return self.movie_indices[movie_title_lower]
        
        # Fuzzy matching
        best_match = None
        best_ratio = 0.6  # Minimum similarity threshold
        
        for title, idx in self.movie_indices.items():
            ratio = SequenceMatcher(None, movie_title_lower, title).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_match = idx
        
        return best_match
    
    def get_collaborative_recommendations(self, user_id, n_recommendations=10):
        """Get collaborative filtering recommendations"""
        if user_id not in self.user_item_matrix.index:
            return []
        
        # Get user's ratings
        user_ratings = self.user_item_matrix.loc[user_id]
        
        # Transform user ratings using SVD
        user_vector = user_ratings.values.reshape(1, -1)
        user_factors = self.collaborative_model.transform(user_vector)
        
        # Reconstruct ratings for all movies
        reconstructed_ratings = self.collaborative_model.inverse_transform(user_factors)[0]
        
        # Get movies user hasn't rated
        unrated_mask = user_ratings == 0
        unrated_movies = user_ratings[unrated_mask].index
        
        # Get predicted ratings for unrated movies
        movie_scores = []
        for i, movie_id in enumerate(self.user_item_matrix.columns):
            if movie_id in unrated_movies:
                movie_scores.append((movie_id, reconstructed_ratings[i]))
        
        # Sort by predicted rating
        movie_scores = sorted(movie_scores, key=lambda x: x[1], reverse=True)
        top_movie_ids = [movie_id for movie_id, score in movie_scores[:n_recommendations]]
        
        # Get movie details
        recommendations = []
        for movie_id in top_movie_ids:
            movie_info = self.movies_df[self.movies_df['id'] == movie_id]
            if not movie_info.empty:
                movie = movie_info.iloc[0]
                recommendations.append({
                    'title': movie['title'],
                    'genres': self.extract_genre_names(movie['genres']),
                    'overview': movie['overview'][:200] + '...' if len(movie['overview']) > 200 else movie['overview'],
                    'vote_average': movie.get('vote_average', 0),
                    'year': str(movie.get('release_date', ''))[:4] if pd.notna(movie.get('release_date')) else 'N/A'
                })
        
        return recommendations
    
    def get_popular_movies(self, n_movies=10):
        """Get popular movies based on weighted rating"""
        # Calculate weighted rating (IMDB formula)
        C = self.movies_df['vote_average'].mean()  # Mean vote across all movies
        m = self.movies_df['vote_count'].quantile(0.9)  # Minimum votes required
        
        # Filter movies that have more votes than the 90th percentile
        qualified_movies = self.movies_df[self.movies_df['vote_count'] >= m].copy()
        
        def weighted_rating(x, m=m, C=C):
            v = x['vote_count']  # Number of votes
            R = x['vote_average']  # Average rating
            return (v/(v+m) * R) + (m/(m+v) * C)
        
        qualified_movies['score'] = qualified_movies.apply(weighted_rating, axis=1)
        qualified_movies = qualified_movies.sort_values('score', ascending=False)
        
        popular_movies = []
        for _, movie in qualified_movies.head(n_movies).iterrows():
            popular_movies.append({
                'title': movie['title'],
                'genres': self.extract_genre_names(movie['genres']),
                'overview': movie['overview'][:200] + '...' if len(movie['overview']) > 200 else movie['overview'],
                'vote_average': movie['vote_average'],
                'vote_count': movie['vote_count'],
                'score': movie['score'],
                'year': str(movie.get('release_date', ''))[:4] if pd.notna(movie.get('release_date')) else 'N/A'
            })
        
        return popular_movies
    
    def search_movies(self, query, n_results=10):
        """Enhanced movie search with fuzzy matching"""
        query_lower = query.lower()
        matches = []
        
        # Find matches with similarity scores
        for title, idx in self.movie_indices.items():
            if query_lower in title or title in query_lower:
                ratio = SequenceMatcher(None, query_lower, title).ratio()
                matches.append((idx, ratio))
        
        # Sort by similarity and get top results
        matches.sort(key=lambda x: x[1], reverse=True)
        top_matches = matches[:n_results]
        
        results = []
        for idx, similarity in top_matches:
            movie = self.movies_df.iloc[idx]
            results.append({
                'title': movie['title'],
                'genres': self.extract_genre_names(movie['genres']),
                'overview': movie['overview'][:200] + '...' if len(movie['overview']) > 200 else movie['overview'],
                'vote_average': movie.get('vote_average', 0),
                'similarity': similarity,
                'year': str(movie.get('release_date', ''))[:4] if pd.notna(movie.get('release_date')) else 'N/A'
            })
        
        return results
    
    def get_random_user_id(self):
        """Get a random user ID from the ratings dataset"""
        return np.random.choice(self.user_item_matrix.index)
    
    def save_model(self, filename='movie_recommender_model.pkl'):
        """Save the optimized trained model"""
        model_data = {
            'movies_df': self.movies_df,
            'ratings_df': self.ratings_df,
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'tfidf_matrix': self.tfidf_matrix,
            'collaborative_model': self.collaborative_model,
            'user_item_matrix': self.user_item_matrix,
            'movie_indices': self.movie_indices
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Optimized model saved to {filename}")
    
    def load_model(self, filename='movie_recommender_model.pkl'):
        """Load a trained model with backward compatibility"""
        try:
            with open(filename, 'rb') as f:
                model_data = pickle.load(f)
            
            self.movies_df = model_data['movies_df']
            self.ratings_df = model_data['ratings_df']
            self.tfidf_vectorizer = model_data['tfidf_vectorizer']
            self.collaborative_model = model_data['collaborative_model']
            self.user_item_matrix = model_data['user_item_matrix']
            
            # Handle new optimized format
            if 'tfidf_matrix' in model_data:
                self.tfidf_matrix = model_data['tfidf_matrix']
                self.movie_indices = model_data.get('movie_indices', {})
            else:
                # Backward compatibility - rebuild from old format
                self.tfidf_matrix = self.tfidf_vectorizer.transform(self.movies_df['content_features'])
                self.movie_indices = {title.lower(): idx for idx, title in enumerate(self.movies_df['title'])}
            
            print(f"Model loaded from {filename}")
            return True
        except FileNotFoundError:
            print(f"Model file {filename} not found")
            return False

def train_model():
    """Train and save the recommendation model"""
    print("=== Training Movie Recommendation System ===")
    
    # Initialize the recommendation system
    recommender = MovieRecommendationSystem()
    
    # Load and preprocess data
    if not recommender.load_data():
        print("Failed to load data. Please ensure CSV files are available.")
        return None
    
    recommender.preprocess_data()
    
    # Build models
    recommender.build_content_based_model()
    recommender.build_collaborative_filtering_model()
    
    # Evaluate models
    metrics = recommender.evaluate_models()
    
    # Save the model
    recommender.save_model()
    
    return recommender

def demo_recommendations():
    """Demonstrate the recommendation system"""
    print("\n=== Movie Recommendation System Demo ===")
    
    # Load the model
    recommender = MovieRecommendationSystem()
    if not recommender.load_model():
        print("No trained model found. Training new model...")
        recommender = train_model()
        if recommender is None:
            return
    
    print(f"\nDataset Statistics:")
    print(f"- Total Movies: {len(recommender.movies_df):,}")
    print(f"- Total Ratings: {len(recommender.ratings_df):,}")
    print(f"- Total Users: {len(recommender.user_item_matrix):,}")
    
    # Get popular movies
    print("\n" + "="*50)
    print("TOP 10 POPULAR MOVIES")
    print("="*50)
    popular = recommender.get_popular_movies(10)
    for i, movie in enumerate(popular, 1):
        print(f"{i:2d}. {movie['title']} ({movie['year']})")
        print(f"    Rating: {movie['vote_average']:.1f}/10 | Genres: {movie['genres']}")
        print(f"    {movie['overview']}")
        print()
    
    # Content-based recommendations
    print("="*50)
    print("CONTENT-BASED RECOMMENDATIONS")
    print("="*50)
    sample_movies = ['Toy Story', 'The Matrix', 'Titanic', 'Forrest Gump']
    
    for movie_title in sample_movies:
        print(f"\nMovies similar to '{movie_title}':")
        content_recs = recommender.get_content_recommendations(movie_title, 5)
        if content_recs:
            for i, movie in enumerate(content_recs, 1):
                print(f"  {i}. {movie['title']} ({movie['year']}) - {movie['vote_average']:.1f}/10")
        else:
            print(f"  No recommendations found for '{movie_title}'")
    
    # Collaborative filtering recommendations
    print("\n" + "="*50)
    print("COLLABORATIVE FILTERING RECOMMENDATIONS")
    print("="*50)
    
    # Get a few random user IDs
    for _ in range(3):
        user_id = recommender.get_random_user_id()
        print(f"\nRecommendations for User {user_id}:")
        collab_recs = recommender.get_collaborative_recommendations(user_id, 5)
        if collab_recs:
            for i, movie in enumerate(collab_recs, 1):
                print(f"  {i}. {movie['title']} ({movie['year']}) - {movie['vote_average']:.1f}/10")
        else:
            print(f"  No recommendations found for User {user_id}")

if __name__ == "__main__":
    # Check if model exists, if not train it
    recommender = MovieRecommendationSystem()
    if not recommender.load_model():
        print("No existing model found. Training new model...")
        train_model()
    
    # Run demo
    demo_recommendations()