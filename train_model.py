import os
import json
import sys
import pandas as pd
import numpy as np
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report

from lightgbm import LGBMClassifier

# ----------------------------------------------------------------------
# 1. DATA LOADING FUNCTIONS
# ----------------------------------------------------------------------

def load_raw_data(folder_path):
    """
    Loads all JSON match files from a directory into a list of dictionaries.
    """
    print(f"Loading data from: {folder_path}")
    all_matches_data = []

    try:
        filenames = os.listdir(folder_path)
    except FileNotFoundError:
        print(f"Error: Folder not found at '{folder_path}'")
        sys.exit()
    
    for filename in filenames:
        if filename.endswith('.json'):
            file_path = os.path.join(folder_path, filename)
            with open(file_path, 'r') as f:
                try:
                    match_data = json.load(f)
                    all_matches_data.append(match_data)
                except json.JSONDecodeError:
                    print(f"Error: Could not decode JSON from {filename}")

    print(f"Successfully loaded {len(all_matches_data)} matches.")
    return all_matches_data

def create_match_dataframe(all_matches_data):
    """
    Creates the initial df_matches DataFrame from the 'info' block
    of the raw data.
    """
    print("Creating initial match DataFrame...")
    match_info_list = [match['info'] for match in all_matches_data]
    df_matches = pd.DataFrame(match_info_list)
    
    # Flatten nested columns
    df_matches['winner'] = df_matches['outcome'].apply(lambda x: x.get('winner'))
    df_matches['team1'] = df_matches['teams'].apply(lambda x: x[0])
    df_matches['team2'] = df_matches['teams'].apply(lambda x: x[1])
    
    print("Initial match DataFrame created.")
    return df_matches

# ----------------------------------------------------------------------
# 2. FEATURE ENGINEERING FUNCTIONS
# ----------------------------------------------------------------------

def _find_home_team(row):
    """Helper function to determine home/away team."""
    city = str(row['city']) 
    team1 = row['team1']
    team2 = row['team2']
    
    if city == 'nan':
        return 'Neutral', 'Neutral'
    if city in team1:
        return team1, team2
    elif city in team2:
        return team2, team1
    else:
        return 'Neutral', 'Neutral'

def engineer_team_features(df_matches):
    """
    Engineers all team-level features:
    - Home/Away status and target variable (home_team_win)
    - Toss features
    - Team form (rolling 5-game win %)
    - Head-to-head (H2H) win %
    """
    print("Engineering team-level features...")
    df = df_matches.copy()

    # --- Home/Away & Target Variable ---
    df[['home_team', 'away_team']] = df.apply(_find_home_team, axis=1, result_type='expand')
    condition_home_win = (df['home_team'] == df['winner'])
    condition_neutral = (df['home_team'] == 'Neutral')
    df['home_team_win'] = np.select([condition_home_win, condition_neutral], [1, np.nan], default=0)

    # --- Toss Features ---
    toss_df = df['toss'].apply(pd.Series)
    df['toss_winner'] = toss_df['winner']
    df['toss_decision'] = toss_df['decision']
    df['toss_decision_bat'] = (df['toss_decision'] == 'bat').astype(int)
    conditions = [
        (df['toss_winner'] == df['home_team']),
        (df['home_team'] == 'Neutral')
    ]
    df['home_team_won_toss'] = np.select(conditions, [1, np.nan], default=0)

    # --- Team Form ---
    df['date'] = pd.to_datetime(df['dates'].apply(lambda x: x[0]))
    df = df.sort_values(by='date').reset_index(drop=True)
    df['match_id'] = df.index

    team1_df = df[['match_id', 'date', 'team1', 'winner']].rename(columns={'team1': 'team'})
    team2_df = df[['match_id', 'date', 'team2', 'winner']].rename(columns={'team2': 'team'})
    all_games_df = pd.concat([team1_df, team2_df]).sort_values(by='date')
    
    all_games_df['win'] = (all_games_df['team'] == all_games_df['winner']).astype(int)
    all_games_df['form'] = all_games_df.groupby('team')['win'].transform(
        lambda x: x.rolling(window=5, min_periods=1).mean().shift(1)
    )

    team1_form = all_games_df[['match_id', 'team', 'form']].rename(columns={'form': 'team1_form', 'team': 'team1'})
    team2_form = all_games_df[['match_id', 'team', 'form']].rename(columns={'form': 'team2_form', 'team': 'team2'})
    
    df = df.merge(team1_form, on=['match_id', 'team1'], how='left')
    df = df.merge(team2_form, on=['match_id', 'team2'], how='left')
    df['form_differential'] = df['team1_form'] - df['team2_form']

    # --- H2H Features ---
    df['matchup'] = df.apply(lambda row: frozenset([row['team1'], row['team2']]), axis=1)
    df['team1_won'] = (df['winner'] == df['team1']).astype(int)
    df['team2_won'] = (df['winner'] == df['team2']).astype(int)
    
    df['team1_h2h_wins_prior'] = df.groupby('matchup')['team1_won'].transform(lambda x: x.cumsum().shift(1))
    df['team2_h2h_wins_prior'] = df.groupby('matchup')['team2_won'].transform(lambda x: x.cumsum().shift(1))
    df['h2h_total_games_prior'] = df['team1_h2h_wins_prior'] + df['team2_h2h_wins_prior']
    
    df['h2h_win_pct'] = (df['team1_h2h_wins_prior'] / df['h2h_total_games_prior']).fillna(0.5)

    print("Team features engineering complete.")
    return df

def parse_ball_by_ball(all_matches_data):
    """
    Parses the raw list of match data into a clean, ball-by-ball DataFrame.
    """
    print("Parsing ball-by-ball data...")
    all_deliveries = []
    
    for match_num, match in enumerate(all_matches_data):
        match_date = match['info']['dates'][0]
        match_venue = match['info']['venue']
        
        for inning_num_index, inning_data in enumerate(match['innings']):
            inning_num = inning_num_index + 1 
            batting_team = inning_data['team']
            
            if 'overs' not in inning_data: continue 

            for over in inning_data['overs']:
                for ball in over['deliveries']:
                    if 'batter' not in ball or 'runs' not in ball: continue 

                    delivery_dict = {
                        'match_num': match_num, 
                        'date': match_date,
                        'venue': match_venue,
                        'inning': inning_num,
                        'batting_team': batting_team,
                        'ball': ball.get('delivery'), 
                        'batter': ball['batter'], 
                        'bowler': ball['bowler'],
                        'non_striker': ball['non_striker'],
                        'runs_batter': ball['runs'].get('batter', 0), 
                        'runs_extras': ball['runs'].get('extras', 0),
                        'runs_total': ball['runs'].get('total', 0),
                    }
                    if 'wicket' in ball:
                        delivery_dict['wicket'] = True
                        delivery_dict['player_dismissed'] = ball['wicket'].get('player_out')
                        delivery_dict['wicket_kind'] = ball['wicket'].get('kind')
                    else:
                        delivery_dict['wicket'] = False
                        delivery_dict['player_dismissed'] = None
                        delivery_dict['wicket_kind'] = None
                        
                    all_deliveries.append(delivery_dict)

    print(f"Parsed {len(all_deliveries)} individual deliveries.")
    df_bxb = pd.DataFrame(all_deliveries)

    if df_bxb.empty:
        print("Error: No deliveries parsed. Exiting.")
        sys.exit()
    
    df_bxb['date'] = pd.to_datetime(df_bxb['date'])
    df_bxb = df_bxb.sort_values(by='date', ascending=True)
    return df_bxb

def enrich_bxb_dataframe(df_bxb, df_matches):
    """
    Enriches the ball-by-ball DataFrame (df_bxb) by merging in the
    correct 'match_id' from df_matches. This is a crucial step
    before any BxB-based feature engineering.
    """
    print("Enriching ball-by-ball data with match_id...")
    
    # 1. Get the columns needed for linking from df_matches
    matches_selector = df_matches[['match_id', 'date', 'venue', 'team1', 'team2']]
    
    # 2. Merge 1: Link where batting_team was team1
    merged_1 = pd.merge(df_bxb, matches_selector, left_on=['date', 'venue', 'batting_team'], right_on=['date', 'venue', 'team1'], how='left')
    
    # 3. Merge 2: Link where batting_team was team2
    merged_2 = pd.merge(df_bxb, matches_selector, left_on=['date', 'venue', 'batting_team'], right_on=['date', 'venue', 'team2'], how='left')
    
    # 4. Combine the 'match_id' from both merges
    df_bxb['match_id'] = merged_1['match_id'].fillna(merged_2['match_id'])
    
    # 5. Add 'team1' and 'team2' (needed for bowling_team)
    df_bxb = pd.merge(df_bxb, matches_selector[['match_id', 'team1', 'team2']], on='match_id', how='left')
    
    # 6. Determine the bowling_team for every ball
    df_bxb['bowling_team'] = np.where(df_bxb['batting_team'] == df_bxb['team1'], df_bxb['team2'], df_bxb['team1'])
    
    # 7. Create a helper column for 'is_bowler_wicket'
    df_bxb['is_bowler_wicket'] = ((df_bxb['wicket'] == True) & (~df_bxb['wicket_kind'].isin(['run out', 'retired hurt', 'obstructing the field', 'retired out']))).astype(int)
    
    # 8. Drop rows that couldn't be matched (e.g., from abandoned games)
    df_bxb = df_bxb.dropna(subset=['match_id'])
    
    print("Ball-by-ball data enrichment complete.")
    return df_bxb

def engineer_player_features(df_bxb, df_matches, all_matches_data):
    """
    Aggregates ball-by-ball data to create rolling player form features
    and merges them back into the main df_matches DataFrame.
    
    UPDATED: Now calculates form based on PLAYER and VENUE.
    """
    print("Engineering player-level features...")
    
    # --- 1. Enrich BxB data (Unchanged) ---
    # (This section is now in its own function, 'enrich_bxb_dataframe')
    print("  (Assuming BxB data is already enriched...)")

    # --- 2. Create Player Summaries (Batting) ---
    print("  Creating batting summaries...")
    df_bat_summary = df_bxb.groupby(['match_id', 'batting_team', 'batter']).agg(
        runs_scored=('runs_batter', 'sum'),
        balls_faced=('ball', 'count')
    ).reset_index()
    
    dismissals = df_bxb[df_bxb['player_dismissed'].notna()][['match_id', 'player_dismissed']].rename(columns={'player_dismissed': 'batter'})
    dismissals['dismissed'] = 1
    df_bat_summary = pd.merge(df_bat_summary, dismissals, on=['match_id', 'batter'], how='left')
    df_bat_summary['dismissed'] = df_bat_summary['dismissed'].fillna(0)
    
    df_bat_summary['strike_rate'] = np.where(df_bat_summary['balls_faced'] == 0, 0, (df_bat_summary['runs_scored'] / df_bat_summary['balls_faced']) * 100)
    df_bat_summary = df_bat_summary.sort_values(by='match_id')

    # We need the 'venue' in our summary tables to group by it
    df_bat_summary = pd.merge(df_bat_summary, df_matches[['match_id', 'venue']], on='match_id', how='left')

    # --- 3. Create Player Summaries (Bowling) ---
    print("  Creating bowling summaries...")
    df_bowl_summary = df_bxb.groupby(['match_id', 'bowling_team', 'bowler']).agg(
        runs_conceded=('runs_total', 'sum'),
        balls_bowled=('ball', 'count'),
        wickets_taken=('is_bowler_wicket', 'sum')
    ).reset_index()
    
    df_bowl_summary['economy'] = np.where(df_bowl_summary['balls_bowled'] == 0, 0, (df_bowl_summary['runs_conceded'] / df_bowl_summary['balls_bowled']) * 6)
    df_bowl_summary = df_bowl_summary.sort_values(by='match_id')

    df_bowl_summary = pd.merge(df_bowl_summary, df_matches[['match_id', 'venue']], on='match_id', how='left')

    # --- 4. Calculate Rolling Player Form (EWMA at Venue) ---
    print("  Calculating rolling player form (Player + Venue)...")
    span_size = 5 
    min_periods = 1 # Use min_periods=1 so a player's first game at a venue provides *some* data
    
    df_bat_summary['form_rolling_runs'] = df_bat_summary.groupby(['batter', 'venue'])['runs_scored'].transform(
        lambda x: x.ewm(span=span_size, min_periods=min_periods).mean().shift(1)
    )
    df_bat_summary['form_rolling_sr'] = df_bat_summary.groupby(['batter', 'venue'])['strike_rate'].transform(
        lambda x: x.ewm(span=span_size, min_periods=min_periods).mean().shift(1)
    )
    
    df_bowl_summary['form_rolling_economy'] = df_bowl_summary.groupby(['bowler', 'venue'])['economy'].transform(
        lambda x: x.ewm(span=span_size, min_periods=min_periods).mean().shift(1)
    )
    df_bowl_summary['form_rolling_wickets'] = df_bowl_summary.groupby(['bowler', 'venue'])['wickets_taken'].transform(
        lambda x: x.ewm(span=span_size, min_periods=min_periods).mean().shift(1)
    )

    # --- 5. Extract Playing XI and Merge (Unchanged) ---
    print("  Extracting Playing XI...")
    playing_xi_list = []
    for match_data in all_matches_data:
        team_names = match_data['info']['teams']
        team1_name, team2_name = team_names[0], team_names[1]
        playing_xi_list.append({
            'date': pd.to_datetime(match_data['info']['dates'][0]),
            'venue': match_data['info']['venue'],
            'team1_name_raw': team1_name,
            'team2_name_raw': team2_name,
            'team1_players': match_data['info']['players'][team1_name],
            'team2_players': match_data['info']['players'][team2_name]
        })
    df_playing_xi = pd.DataFrame(playing_xi_list)
    
    df_matches = pd.merge(
        df_matches, df_playing_xi,
        left_on=['date', 'venue', 'team1', 'team2'],
        right_on=['date', 'venue', 'team1_name_raw', 'team2_name_raw'],
        how='left'
    )

    # --- 6. Aggregate Player Form to Matches (Unchanged) ---
    print("  Aggregating player form into match DataFrame...")
    df_bat_summary_filled = df_bat_summary.fillna(0)
    df_bowl_summary_filled = df_bowl_summary.fillna(0)

    new_cols = ['team1_bat_runs_form', 'team1_bat_sr_form', 'team1_bowl_wkts_form', 'team1_bowl_econ_form',
                'team2_bat_runs_form', 'team2_bat_sr_form', 'team2_bowl_wkts_form', 'team2_bowl_econ_form']
    for col in new_cols:
        df_matches[col] = 0.0

    for index, row in df_matches.iterrows():
        match_id, team1_xi, team2_xi = row['match_id'], row.get('team1_players'), row.get('team2_players')
        if not isinstance(team1_xi, list) or not isinstance(team2_xi, list): continue 

        bat_form_this_match = df_bat_summary_filled[df_bat_summary_filled['match_id'] == match_id]
        bowl_form_this_match = df_bowl_summary_filled[df_bowl_summary_filled['match_id'] == match_id]

        t1_bat_form = bat_form_this_match[bat_form_this_match['batter'].isin(team1_xi)]
        t1_bowl_form = bowl_form_this_match[bowl_form_this_match['bowler'].isin(team1_xi)]
        t2_bat_form = bat_form_this_match[bat_form_this_match['batter'].isin(team2_xi)]
        t2_bowl_form = bowl_form_this_match[bowl_form_this_match['bowler'].isin(team2_xi)]

        df_matches.at[index, 'team1_bat_runs_form'] = t1_bat_form['form_rolling_runs'].sum()
        df_matches.at[index, 'team1_bat_sr_form'] = t1_bat_form['form_rolling_sr'].sum()
        df_matches.at[index, 'team1_bowl_wkts_form'] = t1_bowl_form['form_rolling_wickets'].sum()
        df_matches.at[index, 'team1_bowl_econ_form'] = t1_bowl_form['form_rolling_economy'].sum()
        
        df_matches.at[index, 'team2_bat_runs_form'] = t2_bat_form['form_rolling_runs'].sum()
        df_matches.at[index, 'team2_bat_sr_form'] = t2_bat_form['form_rolling_sr'].sum()
        df_matches.at[index, 'team2_bowl_wkts_form'] = t2_bowl_form['form_rolling_wickets'].sum()
        df_matches.at[index, 'team2_bowl_econ_form'] = t2_bowl_form['form_rolling_economy'].sum()

    print("Player features engineering complete.")
    return df_matches

def engineer_venue_features(df_bxb, df_matches):
    """
    Engineers venue-specific features based on historical match data.
    
    Calculates rolling averages for runs, wickets, and runs-per-wicket
    for each venue to provide context on ground-playability.
    """
    print("Engineering venue-specific features...")
    
    # 1. Summarize runs and wickets for EVERY match from BxB data
    match_summary = df_bxb.groupby('match_id').agg(
        total_runs=('runs_total', 'sum'),
        total_wickets=('is_bowler_wicket', 'sum')
    ).reset_index()
    
    # 2. Merge with df_matches to get 'venue' and 'date'
    # We must use the sorted df_matches that has the 'match_id'
    df_venue_data = df_matches[['match_id', 'venue']].merge(
        match_summary, 
        on='match_id', 
        how='left'
    )
    
    # 3. Calculate rolling averages per venue
    # We use a 10-match rolling window to get a stable venue average
    # We use min_periods=2 to avoid using a single outlier game
    window_size = 10
    min_periods = 2
    
    # Sort by match_id to ensure chronological rolling
    df_venue_data = df_venue_data.sort_values(by='match_id')
    
    # Group by venue and apply rolling functions
    df_venue_data['venue_avg_runs_prior'] = df_venue_data.groupby('venue')['total_runs'].transform(
        lambda x: x.rolling(window_size, min_periods).mean().shift(1)
    )
    df_venue_data['venue_avg_wickets_prior'] = df_venue_data.groupby('venue')['total_wickets'].transform(
        lambda x: x.rolling(window_size, min_periods).mean().shift(1)
    )
    
    # 4. Calculate runs per wicket (a key "playability" metric)
    df_venue_data['venue_runs_per_wicket_prior'] = (
        df_venue_data['venue_avg_runs_prior'] / df_venue_data['venue_avg_wickets_prior']
    )
    
    # Handle infinities or NaNs from 0/0 divides, fill with 0
    df_venue_data['venue_runs_per_wicket_prior'].replace([np.inf, -np.inf, np.nan], 0, inplace=True)

    # 5. Merge these new features back into our main df_matches
    df_matches = df_matches.merge(
        df_venue_data[['match_id', 'venue_avg_runs_prior', 'venue_avg_wickets_prior', 'venue_runs_per_wicket_prior']],
        on='match_id',
        how='left'
    )
    
    print("Venue features engineering complete.")
    return df_matches

def prepare_final_dataset(df_matches, use_player_features=True):
    """
    Creates the final differential features and splits the data into
    chronological train/test sets.
    
    NEW: This function now holds out the *entire last season* as the test set.
    """
    print("Preparing final dataset for modeling...")
    df = df_matches.copy()
    
    if use_player_features:
        
        feature_columns = [
            'home_team_won_toss',  
            'toss_decision_bat',   
            'h2h_win_pct',
            'bat_runs_form_diff',
            'bat_sr_form_diff',
            'bowl_wkts_form_diff',
            'bowl_econ_form_diff',
            'venue_avg_runs_prior',
            'venue_avg_wickets_prior',
            'venue_runs_per_wicket_prior'
        ]
    else:
        # Use simple team-level features
        feature_columns = [
            'home_team_won_toss',
            'toss_decision_bat',
            'form_differential',
            'h2h_win_pct'
        ]

    target_column = 'home_team_win'
    
    # --- START OF MODIFICATION ---
    
    # We MUST include 'date' in df_model to split by season
    # We will drop it from X later.
    df_model = df[feature_columns + [target_column, 'date']]
    df_model = df_model.dropna()
    
    print(f"Final dataset has {len(df_model)} usable matches.")
    
    # --- Split the Data (Chronological by Season) ---
    df_model['year'] = df_model['date'].dt.year
    latest_season_year = df_model['year'].max()
    
    if pd.isna(latest_season_year):
        print("Error: Could not determine latest season year. Check data.")
        sys.exit()
        
    print(f"Holding out latest season ({int(latest_season_year)}) for testing.")
    
    train_data = df_model[df_model['year'] < latest_season_year]
    test_data = df_model[df_model['year'] == latest_season_year]

    if train_data.empty or test_data.empty:
        print("Error: Not enough data to split into train/test seasons.")
        print(f"Train samples: {len(train_data)}, Test samples: {len(test_data)}")
        sys.exit()

    X_train = train_data[feature_columns]
    y_train = train_data[target_column]
    X_test = test_data[feature_columns]
    y_test = test_data[target_column]
    
    # --- END OF MODIFICATION ---
    
    print(f"Data split: {len(X_train)} train samples, {len(X_test)} test samples.")
    # We return X_train as the 'X' df to get the column list for saving
    return X_train, y_train, X_test, y_test, X_train

# ----------------------------------------------------------------------
# 3. MODEL TRAINING & EVALUATION FUNCTIONS
# ----------------------------------------------------------------------

def train_logistic_regression(X_train, y_train):
    """
    Trains a simple Logistic Regression model.
    """
    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    print("Logistic Regression training complete.")
    return model

def tune_random_forest(X_train, y_train):
    """
    Tunes a Random Forest model using RandomizedSearchCV.
    """
    print("--- Starting Hyperparameter Tuning for Random Forest... ---")
    param_dist = {
        'n_estimators': [100, 200, 300, 500],
        'max_depth': [None, 10, 20, 30],
        'min_samples_leaf': [2, 4, 10, 15],
        'max_features': ['sqrt', 1.0]
    }
    
    base_model = RandomForestClassifier(random_state=42, n_jobs=-1)
    tuned_search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_dist,
        n_iter=25,
        cv=5,
        verbose=1, # Reduced verbosity
        random_state=42,
        n_jobs=-1
    )
    tuned_search.fit(X_train, y_train)
    
    print("Tuning complete!")
    print(f"Best parameters found: {tuned_search.best_params_}")
    return tuned_search.best_estimator_

def tune_lgbm(X_train, y_train):
    """
    Tunes a LightGBM (LGBM) model using RandomizedSearchCV.
    """
    print("--- Starting Hyperparameter Tuning for LightGBM... ---")
    
    # Define the parameter grid for LightGBM
    param_dist = {
        'n_estimators': [100, 200, 300, 500],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'num_leaves': [20, 31, 40, 50], # Default is 31
        'max_depth': [-1, 10, 20, 30], # -1 means no limit
        'min_child_samples': [10, 20, 30, 40], # Helps control overfitting
    }
    
    # Create the base LGBM model
    base_model = LGBMClassifier(random_state=42, n_jobs=-1, verbosity=1)
    
    # Set up the randomized search
    tuned_search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_dist,
        n_iter=25,
        cv=5,
        verbose=1,
        random_state=42,
        n_jobs=-1
    )
    
    # Fit the model
    tuned_search.fit(X_train, y_train)
    
    print("Tuning complete!")
    print(f"Best parameters found: {tuned_search.best_params_}")
    
    # Return the best model it found
    return tuned_search.best_estimator_

def evaluate_model(model, X_test, y_test, X):
    """
    Evaluates a trained model, printing accuracy, classification report,
    and feature importance.
    """
    print(f"\n--- Evaluating Model: {model.__class__.__name__} ---")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Overall Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Home Loss', 'Home Win'], zero_division=0))
    
    # Print Feature Importance
    if hasattr(model, 'coef_'):
        # Logistic Regression
        importance_df = pd.DataFrame(data=model.coef_[0], index=X.columns, columns=['Importance'])
    elif hasattr(model, 'feature_importances_'):
        # Random Forest / Tree-based models
        importance_df = pd.DataFrame(data=model.feature_importances_, index=X.columns, columns=['Importance'])
    else:
        print("Model type does not have standard .coef_ or .feature_importances_")
        return

    importance_df['Abs_Importance'] = importance_df['Importance'].abs()
    print("\nFeature Importance:")
    print(importance_df.sort_values(by='Abs_Importance', ascending=False).drop(columns='Abs_Importance'))

def save_model(model, X_train, filename):
    """
    Saves the trained model and its feature list to a joblib file.
    """
    model_to_save = {
        'model': model,
        'feature_names': X_train.columns.tolist()
    }
    joblib.dump(model_to_save, filename)
    print(f"\n--- Model saved successfully as '{filename}' ---")

# ----------------------------------------------------------------------
# 4. MAIN EXECUTION
# ----------------------------------------------------------------------

def main():
    """
    Main function to run the entire data pipeline.
    """
    # --- 1. Load Data ---
    raw_data = load_raw_data(folder_path='ipl_json')
    if not raw_data:
        return

    df_matches = create_match_dataframe(raw_data)

    # --- 2. Feature Engineering ---
    df_matches = engineer_team_features(df_matches)
    df_bxb = parse_ball_by_ball(raw_data)
    df_bxb = enrich_bxb_dataframe(df_bxb, df_matches)

    df_matches = engineer_venue_features(df_bxb, df_matches)
    df_matches = engineer_player_features(df_bxb, df_matches, raw_data)

    print("Creating differential features...")
    df_matches['bat_runs_form_diff'] = df_matches['team1_bat_runs_form'] - df_matches['team2_bat_runs_form']
    df_matches['bat_sr_form_diff'] = df_matches['team1_bat_sr_form'] - df_matches['team2_bat_sr_form']
    df_matches['bowl_wkts_form_diff'] = df_matches['team1_bowl_wkts_form'] - df_matches['team2_bowl_wkts_form']
    df_matches['bowl_econ_form_diff'] = df_matches['team2_bowl_econ_form'] - df_matches['team1_bowl_econ_form']

    # --- 3. Final Prep & Split ---
    # This will now create a train set (all-but-last-season)
    # and a test set (last-season)
    X_train, y_train, X_test, y_test, X_cols_df = prepare_final_dataset(
        df_matches, 
        use_player_features=True
    )

    # --- 4. Train & Evaluate Models ---
    
    # Train and tune the advanced model
    #best_rf_model = tune_random_forest(X_train, y_train)
    best_model = tune_lgbm(X_train, y_train)

    # Evaluate the tuned model on the *entire held-out season*
    evaluate_model(best_model, X_test, y_test, X_cols_df)
    
    # --- 5. Save the Final Model ---
    # Save this model as our "historical" model
    save_model(best_model, X_cols_df, 'historical_model.joblib')

    df_matches.to_csv('full_feature_dataset.csv', index=False)
    print("Full feature dataset saved to 'full_feature_dataset.csv'")


if __name__ == "__main__":
    main()