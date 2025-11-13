import joblib
import pandas as pd
import numpy as np
import sys

def load_model_and_data(model_path='historical_model.joblib', data_path='full_feature_dataset.csv'):
    """
    Loads the saved model and the full feature dataset.
    """
    print(f"Loading model from {model_path}...")
    try:
        saved_data = joblib.load(model_path)
    except FileNotFoundError:
        print(f"Error: Model file '{model_path}' not found.")
        print("Please run the main training script first.")
        sys.exit()

    print(f"Loading feature database from {data_path}...")
    try:
        df_full_data = pd.read_csv(data_path, parse_dates=['date'])
    except FileNotFoundError:
        print(f"Error: Data file '{data_path}' not found.")
        print("Please run the main training script and ensure it saves the CSV.")
        sys.exit()
    
    model = saved_data['model']
    feature_names = saved_data['feature_names']
    
    return model, df_full_data, feature_names

def get_upcoming_matches(df_full_data, model):
    """
    Finds the matches the model was not trained on (the last season).
    These will serve as our "upcoming matches" for simulation.
    """
    # Find the first match ID that the model *was* trained on
    # (We know the model was trained up to the split, so we find the last year)
    
    # Re-calculate the year for splitting, just as we did in training
    temp_df = df_full_data[df_full_data['home_team_win'].notna()] # Exclude NaNs
    temp_df['year'] = temp_df['date'].dt.year
    latest_season_year = temp_df['year'].max()
    
    if pd.isna(latest_season_year):
        print("Error: Could not determine latest season year from data.")
        return pd.DataFrame() # Return empty DataFrame
    
    # The "upcoming" matches are all matches from that latest season
    upcoming_matches = df_full_data[
        (df_full_data['date'].dt.year == latest_season_year)
    ].sort_values(by='date')
    
    print(f"\nFound {len(upcoming_matches)} 'upcoming' matches from the {int(latest_season_year)} season.")
    return upcoming_matches

def predict_matches(model, matches_to_predict, feature_names):
    """
    Predicts the outcome of a list of upcoming matches.
    """
    if matches_to_predict.empty:
        print("No matches to predict.")
        return

    print("\n--- Making Predictions ---")
    
    # These are the columns our model needs
    X_predict = matches_to_predict[feature_names]
    
    # Check for NaNs (e.g., first few games of the season)
    if X_predict.isnull().values.any():
        print("Warning: Some matches have missing features (e.g., no prior form).")
        print("Dropping these matches from prediction...")
        # Get index of rows *without* NaNs
        valid_rows = X_predict.dropna().index
        X_predict = X_predict.loc[valid_rows]
        matches_to_predict = matches_to_predict.loc[valid_rows]
        
    if X_predict.empty:
        print("No matches with valid features to predict.")
        return

    # Make predictions
    predictions = model.predict(X_predict)
    probabilities = model.predict_proba(X_predict)
    
    # Add results to our DataFrame for easy reading
    matches_to_predict['predicted_winner'] = ["Home" if p == 1 else "Away" for p in predictions]
    matches_to_predict['home_win_prob'] = probabilities[:, 1] * 100
    
    # Display results
    columns_to_show = [
        'date', 
        'team1', 
        'team2', 
        'home_win_prob',
        'predicted_winner',
        'winner' # The actual winner, for comparison
    ]
    
    # Map 'winner' to Home/Away for easier comparison
    matches_to_predict['actual_winner'] = np.where(
        matches_to_predict['winner'] == matches_to_predict['team1'], 'Home', 'Away'
    )
    # Handle ties/no results
    matches_to_predict['actual_winner'] = np.where(
        matches_to_predict['winner'].isna(), 'No Result', matches_to_predict['actual_winner']
    )
    
    columns_to_show = [
        'date', 'team1', 'team2', 'home_win_prob', 'predicted_winner', 'actual_winner'
    ]
    
    print(matches_to_predict[columns_to_show].to_string(index=False, float_format="%.1f%%"))


def main():
    # 1. Load the trained model and the feature "database"
    model, df_full_data, feature_names = load_model_and_data()
    
    # 2. Identify the "upcoming matches" (the season we held out)
    upcoming_matches = get_upcoming_matches(df_full_data, model)
    
    # 3. Calculate features and make predictions
    predict_matches(model, upcoming_matches, feature_names)

if __name__ == "__main__":
    main()