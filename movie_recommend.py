import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from mlflow.tracking import MlflowClient
import warnings
import time

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')
class CustomRecommenderModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        """Loads artifacts (fitted models and data) saved with the model."""
        
        # Load the fitted scikit-learn Pipeline (containing TFIDF, SVD, KNN)
        # Note: 'pipeline.pkl' and 'movies.csv' paths are relative to the artifact directory.
        self.pipeline = cloudpickle.load(open(context.artifacts["pipeline_path"], "rb"))
        self.movie_df = pd.read_csv(context.artifacts["movie_data_path"])
        
        # Re-apply necessary preprocessing steps for the DataFrame used for inference
        self.movie_df['title'] = self.movie_df['title'].fillna('')
        self.movie_df['clean_title'] = self.movie_df['title'].str.replace(r'\s*\(\d{4}\)', '', regex=True).str.strip()
        self.movie_df['combined_features'] = (self.movie_df['clean_title'] + ' ' + self.movie_df['genres']).str.lower()
        self.movie_df = self.movie_df.reset_index()
         # Pre-transform the entire movie data into its final feature space for fast lookup
        self.vectorizer = self.pipeline.named_steps['tfidf']
        self.knn_model = self.pipeline.named_steps['knn']

        X_tfidf = self.vectorizer.transform(self.movie_df['combined_features'])
        
        if 'svd' in self.pipeline.named_steps:
            self.X_final = self.pipeline.named_steps['svd'].transform(X_tfidf)
        else:
            self.X_final = X_tfidf


               


    def predict(self, context, model_input):
       if model_input.empty or 'movie_name_input' not in model_input.columns:
            return ["Error: Invalid input structure. Missing 'movie_name_input' column."]

        movie_name = model_input['movie_name_input'].iloc[0]
        # Safely extract n_recs, default to 5
        n_recs = int(model_input['n_recommendations_input'].iloc[0]) if 'n_recommendations_input' in model_input.columns else 5

        # 1. Find the index of the reference movie
        idx_list = self.movie_df[self.movie_df['clean_title'].str.lower() == movie_name.lower()].index
        
        if len(idx_list) == 0:
            return [f"Error: Movie '{movie_name}' not found in the dataset."]
        
        idx = idx_list[0] 
        # 2. Extract the feature vector for the target movie and find neighbors
        target_vector = self.X_final[idx].reshape(1, -1)
        distances, indices = self.knn_model.kneighbors(target_vector, n_neighbors=n_recs + 1)
        
        # 3. Get recommended movie titles (skip the first one - the movie itself)
        recommended_indices = indices.flatten()[1:]
        recommended_movies = self.movie_df.iloc[recommended_indices]['title'].tolist()
        
        return recommended_movies


# ======================================
# 1. Data Loading and Preprocessing
# ======================================
movies_csv_path = 'movies.csv'
# Using the uploaded file directly
try:
    movies = pd.read_csv(movies_csv_path)
except FileNotFoundError:
    print(f"Error: {movies_csv_path} not found. Please ensure it is in the correct path.")
    exit()

# Clean and combine features for content-based analysis
movies['title'] = movies['title'].fillna('')
movies['genres'] = movies['genres'].fillna('')
# Extract clean title (removing year in parentheses)
movies['clean_title'] = movies['title'].str.replace(r'\s*\(\d{4}\)', '', regex=True).str.strip()
movies['combined_features'] = (movies['clean_title'] + ' ' + movies['genres']).str.lower()
movies = movies.reset_index()




# ======================================
# 2. MLflow Setup and Model Definition
# ======================================
mlflow.set_experiment("Movie Recommendation - Content Based")

# Only keep the Champion Candidate for simplicity
models_to_evaluate = [
    (
        "TFIDF + SVD (100 Comp.) - Champion Candidate",
        {"tfidf__ngram_range": (1, 2), "tfidf__min_df": 2, "svd__n_components": 100, "knn__n_neighbors": 5},
        [
            ('tfidf', TfidfVectorizer(stop_words='english')),
            ('svd', TruncatedSVD(random_state=42)),
            ('knn', NearestNeighbors(metric='cosine'))
        ],
        100,
        "Toy Story (1995)"
    )
]



# ======================================
# 3. Train Models & Log to MLflow
# ======================================
print("Starting MLflow runs to evaluate recommendation models...")

for model_name, params, steps, n_components, reference_movie in models_to_evaluate:
    with mlflow.start_run(run_name=model_name) as run:
        run_id = run.info.run_id
        start_time = time.time()
        
        # 3.1 Build and Fit the Pipeline (Manual fit/transform for mixed steps)
        pipeline = Pipeline(steps)
        
        # Manually apply transformations to handle the sparse matrix output of TFIDF
        X_fit = pipeline.named_steps['tfidf'].fit_transform(movies['combined_features'])
        
        pipeline.named_steps['svd'].fit(X_fit)
        X_final = pipeline.named_steps['svd'].transform(X_fit)
        pipeline.named_steps['knn'].fit(X_final)
        
        # 3.2 Save artifacts needed by the Custom PyFunc locally
        local_pipeline_path = "pipeline.pkl"
        local_movie_data_path = "movies.csv" # Use the original CSV name for simplicity
        
        with open(local_pipeline_path, 'wb') as f:
            cloudpickle.dump(pipeline, f)

            # Log the metrics and params
        mlflow.log_params(params)
        mlflow.log_metric('train_time_seconds', time.time() - start_time)
        
        # 3.3 Log the Custom PyFunc Model
        model_name_sanitized = model_name.replace(" ", "-").replace("-Champion-Candidate", "")
        
        mlflow.pyfunc.log_model(
            python_model=CustomRecommenderModel(),
            artifact_path="recommender_model",
            registered_model_name=model_name_sanitized,
            artifacts={
                "pipeline_path": local_pipeline_path, # Log the fitted pipeline
                "movie_data_path": movies_csv_path    # Log the original data file
            }
        )

        
        # 3.2 MLflow Logging (Parameters and Metrics)
        mlflow.log_params({
            'model_type': pipeline.steps[-1][0],
            'feature_extraction': 'TFIDF',
            'dimensionality_reduction': 'TruncatedSVD' if n_components is not None else 'None',
            'n_components': n_components if n_components is not None else 'N/A',
            'knn_metric': params.get("knn__metric", 'cosine'),
            'n_neighbors_max': params.get("knn__n_neighbors", 5),
            'reference_movie': reference_movie
        })

        # 3.4 Clean up local artifacts (they are now stored in MLflow artifacts)
    os.remove(local_pipeline_path)

        print(f"✅ Custom PyFunc model registered as '{model_name_sanitized}'")

# ==============================

       
# ======================================
# 4. Model Selection (Promotion Simulation) and Top 5 Recommendation
# ======================================

client = MlflowClient()
model_name_sanitized = "TFIDF-+-SVD-(100-Comp.)" 

try:
    # Get the latest version and promote it to Production
    latest_version_info = client.get_latest_versions(model_name_sanitized, ["None"])[0]
    champion_version = latest_version_info.version

    client.transition_model_version_stage(
        name=model_name_sanitized,
        version=champion_version,
        stage="Production"
    )
    print(f"✅ Model {model_name_sanitized} v{champion_version} is now the **Production Champion**.")

except Exception as e:
    print(f"\n❌ ERROR in Model Promotion or Loading: {e}")
    print("Please ensure the MLflow Tracking Server is running before executing this script.")


# Generate Top 5 Recommendations
reference_movie = "Toy Story"
reco_title, recommended_movies = get_recommendations(reference_movie, loaded_pipeline, movies, n=5)

print(f"\n{reco_title}")
for i, title in enumerate(recommended_movies):
    print(f"   {i+1}. {title}")







