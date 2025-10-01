from flask import Flask, render_template, request, jsonify
import os
import sys
import pandas as pd
import numpy as np
import json

# Import our recommendation system
try:
    from movieTrain import MovieRecommendationSystem
except ImportError:
    print("Please ensure movieTrain.py is in the same directory")
    sys.exit(1)

app = Flask(__name__)

# Global variable to store the recommender system
recommender = None

def initialize_recommender():
    """Initialize the movie recommendation system"""
    global recommender
    recommender = MovieRecommendationSystem()
    
    # Try to load existing model
    if not recommender.load_model():
        print("No existing model found. Please run the training script first.")
        print("Run: python movieTrain.py")
        return False
    return True

@app.route('/')
def home():
    """Home page"""
    return render_template('index.html')

@app.route('/api/popular')
def get_popular_movies():
    """API endpoint to get popular movies"""
    try:
        n_movies = request.args.get('count', 10, type=int)
        n_movies = min(max(n_movies, 1), 50)  # Limit between 1 and 50
        
        popular_movies = recommender.get_popular_movies(n_movies)
        return jsonify({'success': True, 'movies': popular_movies})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/content_recommend', methods=['POST'])
def content_recommend():
    """API endpoint for content-based recommendations"""
    try:
        data = request.get_json()
        movie_title = data.get('movie_title', '').strip()
        n_recommendations = data.get('count', 10)
        n_recommendations = min(max(n_recommendations, 1), 20)  # Limit between 1 and 20
        
        if not movie_title:
            return jsonify({'success': False, 'error': 'Movie title is required'})
        
        recommendations = recommender.get_content_recommendations(movie_title, n_recommendations)
        
        if not recommendations:
            # Try to find similar movie titles
            search_results = recommender.search_movies(movie_title, 5)
            if search_results:
                return jsonify({
                    'success': False, 
                    'error': f'Movie "{movie_title}" not found. Did you mean one of these?',
                    'suggestions': [movie['title'] for movie in search_results]
                })
            else:
                return jsonify({'success': False, 'error': f'Movie "{movie_title}" not found'})
        
        return jsonify({'success': True, 'recommendations': recommendations})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/collaborative_recommend', methods=['POST'])
def collaborative_recommend():
    """API endpoint for collaborative filtering recommendations"""
    try:
        data = request.get_json()
        user_id = data.get('user_id')
        n_recommendations = data.get('count', 10)
        n_recommendations = min(max(n_recommendations, 1), 20)  # Limit between 1 and 20
        
        # If no user_id provided, get a random one
        if user_id is None or user_id == '':
            user_id = recommender.get_random_user_id()
        else:
            user_id = int(user_id)
        
        recommendations = recommender.get_collaborative_recommendations(user_id, n_recommendations)
        
        if not recommendations:
            return jsonify({
                'success': False, 
                'error': f'No recommendations found for User {user_id}. Try a different user ID or leave blank for random user.'
            })
        
        return jsonify({
            'success': True, 
            'recommendations': recommendations,
            'user_id': user_id
        })
    except ValueError:
        return jsonify({'success': False, 'error': 'Invalid user ID. Please enter a number or leave blank for random user.'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/search_movies')
def search_movies():
    """API endpoint to search for movies"""
    try:
        query = request.args.get('q', '').strip()
        n_results = request.args.get('count', 10, type=int)
        n_results = min(max(n_results, 1), 20)  # Limit between 1 and 20
        
        if not query:
            return jsonify({'success': False, 'error': 'Search query is required'})
        
        movies = recommender.search_movies(query, n_results)
        
        if not movies:
            return jsonify({'success': False, 'error': f'No movies found matching "{query}"'})
        
        return jsonify({'success': True, 'movies': movies})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/stats')
def get_stats():
    """API endpoint to get dataset statistics"""
    try:
        stats = {
            'total_movies': len(recommender.movies_df),
            'total_ratings': len(recommender.ratings_df),
            'total_users': len(recommender.user_item_matrix),
            'avg_rating': float(recommender.ratings_df['rating'].mean()),
            'total_genres': len(set(
                genre.strip()
                for genres_str in recommender.movies_df['genres_processed'].fillna('')
                for genre in genres_str.split()
                if genre.strip()
            ))
        }
        return jsonify({'success': True, 'stats': stats})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/random_user')
def get_random_user():
    """API endpoint to get a random user ID"""
    try:
        user_id = recommender.get_random_user_id()
        return jsonify({'success': True, 'user_id': int(user_id)})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    # Initialize the recommender system
    if initialize_recommender():
        print("Recommendation system initialized successfully!")
        print("\nDataset Statistics:")
        print(f"- Movies: {len(recommender.movies_df):,}")
        print(f"- Ratings: {len(recommender.ratings_df):,}")
        print(f"- Users: {len(recommender.user_item_matrix):,}")
        print(f"\nStarting Flask server at http://localhost:5000")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to initialize recommendation system.")
        print("Please run 'python movieTrain.py' first to train the model.")