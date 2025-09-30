import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
from surprise import Reader, Dataset, SVD
from surprise.model_selection import train_test_split

# --- 1. DATA LOADING AND PREPARATION ---
print("Loading and preparing data...")
try:
    movies_df = pd.read_csv('movies.csv')
    ratings_df = pd.read_csv('ratings.csv')
except FileNotFoundError:
    print("\nError: 'movies.csv' or 'ratings.csv' not found.")
    print("Please download the MovieLens 'small' dataset and place them in the same directory.")
    exit()

# Merge the two dataframes for easier access to movie titles
movie_data = pd.merge(ratings_df, movies_df, on='movieId')

# --- 2. CONTENT-BASED FILTERING ---
print("Building content-based filtering model...")

# Use TF-IDF on the 'genres' column
# Replace '|' with a space so it's treated as a single string of words
movies_df['genres'] = movies_df['genres'].str.replace('|', ' ', regex=True)

# Create a TF-IDF Vectorizer Object. Remove all english stop words
tfidf = TfidfVectorizer(stop_words='english')

# Construct the required TF-IDF matrix by fitting and transforming the data
tfidf_matrix = tfidf.fit_transform(movies_df['genres'])

# Compute the cosine similarity matrix
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Create a mapping from movie titles to dataframe indices
indices = pd.Series(movies_df.index, index=movies_df['title']).drop_duplicates()

def get_content_based_recommendations(title, similarity_matrix=cosine_sim):
    """
    Generates movie recommendations based on content (genres).
    """
    if title not in indices:
        return f"Error: Movie '{title}' not found in the dataset."
    
    # Get the index of the movie that matches the title
    idx = indices[title]

    # Get the pairwise similarity scores of all movies with that movie
    sim_scores = list(enumerate(similarity_matrix[idx]))

    # Sort the movies based on the similarity scores
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Get the scores of the 10 most similar movies
    sim_scores = sim_scores[1:11]

    # Get the movie indices
    movie_indices = [i[0] for i in sim_scores]

    # Return the top 10 most similar movies
    return movies_df['title'].iloc[movie_indices].tolist()

# --- 3. COLLABORATIVE FILTERING ---
print("Building collaborative filtering model...")
# The Reader object is needed to parse the file or dataframe
reader = Reader(rating_scale=(0.5, 5.0))

# Load the data from the pandas dataframe
data = Dataset.load_from_df(ratings_df[['userId', 'movieId', 'rating']], reader)

# Split the data into training and testing sets
trainset, testset = train_test_split(data, test_size=0.25)

# Use the SVD algorithm (a popular choice for collaborative filtering)
algo = SVD()

# Train the algorithm on the trainset
algo.fit(trainset)

def get_collaborative_filtering_recommendations(user_id, n=10):
    """
    Generates movie recommendations for a given user based on ratings.
    """
    # Get a list of all movie ids
    all_movie_ids = ratings_df['movieId'].unique()
    
    # Get a list of movie ids the user has already rated
    rated_movie_ids = ratings_df[ratings_df['userId'] == user_id]['movieId'].unique()
    
    # Get a list of movie ids the user has NOT rated
    unrated_movie_ids = [movie_id for movie_id in all_movie_ids if movie_id not in rated_movie_ids]
    
    # Predict ratings for all unrated movies
    predictions = [algo.predict(user_id, movie_id) for movie_id in unrated_movie_ids]
    
    # Sort the predictions by estimated rating
    predictions.sort(key=lambda x: x.est, reverse=True)
    
    # Get the top N recommended movie ids
    top_n_movie_ids = [pred.iid for pred in predictions[:n]]
    
    # Get the corresponding movie titles
    recommended_movie_titles = movies_df[movies_df['movieId'].isin(top_n_movie_ids)]['title'].tolist()
    
    return recommended_movie_titles

# --- 4. DATA VISUALIZATION ---
def visualize_data(df=movie_data, save_path=None, **kwargs):
    """
    Creates and optionally saves visualizations of the movie data.
    Customizations for dimensions, colors, and text are passed via kwargs.
    """
    print("\nGenerating visualizations...")
    
    # Customization options with defaults
    fig_dims = kwargs.get('dimensions', (18, 6))
    bar_color = kwargs.get('color', 'cornflowerblue')
    title_overlay = kwargs.get('text_overlay', 'Movie Data Insights')
    
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=fig_dims)

    # Plot 1: Top 10 Highest Rated Movies (with at least 50 ratings)
    movie_ratings = df.groupby('title')['rating'].agg(['count', 'mean']).reset_index()
    popular_movies = movie_ratings[movie_ratings['count'] >= 50]
    top_10 = popular_movies.sort_values(by='mean', ascending=False).head(10)
    
    ax1.barh(top_10['title'], top_10['mean'], color=bar_color)
    ax1.set_title('Top 10 Highest Rated Movies (min. 50 ratings)')
    ax1.set_xlabel('Average Rating')
    ax1.invert_yaxis() # To show the best movie on top

    # Plot 2: Distribution of Ratings
    df['rating'].value_counts().sort_index().plot(kind='bar', ax=ax2, color=bar_color)
    ax2.set_title('Distribution of Movie Ratings')
    ax2.set_xlabel('Rating')
    ax2.set_ylabel('Number of Ratings')
    ax2.tick_params(axis='x', rotation=0)

    # Add a main title/overlay for the whole figure
    fig.suptitle(title_overlay, fontsize=16, weight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96]) # Adjust layout to make room for suptitle

    # Save the figure if a path is provided
    if save_path:
        try:
            plt.savefig(save_path, bbox_inches='tight')
            print(f"Graph saved successfully to '{save_path}'")
        except Exception as e:
            print(f"Error saving graph: {e}")

    # Display the plots
    plt.show()

# --- 5. INTERACTIVE USER INTERFACE (CLI) ---
def main():
    """
    Main function to run the interactive command-line interface.
    """
    print("\n--- Movie Recommendation System ---")
    while True:
        print("\nMenu:")
        print("1. Get Content-Based Recommendations (by movie title)")
        print("2. Get Collaborative Filtering Recommendations (by user ID)")
        print("3. Visualize Movie Data")
        print("4. Exit")
        
        choice = input("Enter your choice (1-4): ")

        if choice == '1':
            movie_title = input("Enter a movie title: ")
            recommendations = get_content_based_recommendations(movie_title)
            if isinstance(recommendations, list):
                print("\nTop 10 recommendations based on genres:")
                for i, movie in enumerate(recommendations, 1):
                    print(f"{i}. {movie}")
            else:
                print(recommendations)

        elif choice == '2':
            try:
                user_id = int(input("Enter a user ID (e.g., 1 to 610): "))
                if user_id not in ratings_df['userId'].unique():
                     print("Error: User ID not found.")
                     continue
                recommendations = get_collaborative_filtering_recommendations(user_id)
                print(f"\nTop 10 recommendations for User {user_id} based on ratings:")
                for i, movie in enumerate(recommendations, 1):
                    print(f"{i}. {movie}")
            except ValueError:
                print("Invalid input. Please enter a number for the user ID.")

        elif choice == '3':
            custom_options = {}
            print("\nCustomize Visualization (press Enter to use defaults):")
            
            # Image Dimensions
            dims = input("Enter image dimensions (e.g., 18,6): ")
            if dims:
                try:
                    custom_options['dimensions'] = tuple(map(int, dims.split(',')))
                except ValueError:
                    print("Invalid format. Using default dimensions.")
            
            # Colors
            color = input("Enter a chart color (e.g., 'skyblue', '#FF5733'): ")
            if color:
                custom_options['color'] = color

            # Text Overlay
            text = input("Enter a main title/text overlay: ")
            if text:
                custom_options['text_overlay'] = text

            # Save option
            save = input("Do you want to save the graph? (y/n): ").lower()
            save_location = None
            if save == 'y':
                file_name = input("Enter filename (e.g., 'my_chart.png' or 'report.pdf'): ")
                save_location = file_name
            
            visualize_data(**custom_options, save_path=save_location)

        elif choice == '4':
            print("Exiting. Thank you!")
            break
        else:
            print("Invalid choice. Please enter a number between 1 and 4.")

if __name__ == '__main__':
    main()