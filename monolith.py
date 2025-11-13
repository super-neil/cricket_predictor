import os
import json

# Define the path to your data folder
folder_path = 'ipl_json'

# This list will hold the data for every match
all_matches_data = []

print(f"Loading data from: {folder_path}")

try:
    # Get a list of all files in the folder
    filenames = os.listdir(folder_path)

    # Loop through each file
    for filename in filenames:
        # Make sure we're only reading JSON files
        if filename.endswith('.json'):
            # Create the full file path
            file_path = os.path.join(folder_path, filename)
            
            # Open and read the file
            with open(file_path, 'r') as f:
                try:
                    # Load the JSON data and append it to our list
                    match_data = json.load(f)
                    all_matches_data.append(match_data)
                except json.JSONDecodeError:
                    print(f"Error: Could not decode JSON from {filename}")

    print(f"Successfully loaded {len(all_matches_data)} matches.")

    # --- Now you can work with the data ---
    
    # Example: Inspect the data from the first match
    if all_matches_data:
        first_match = all_matches_data[0]
        
        # The 'info' key has match-level details
        print("\n--- Example Match Info ---")
        print(f"Match between: {first_match['info']['teams']}")
        print(f"Venue: {first_match['info']['venue']}")
        
        # Check for the winner (sometimes it's in 'outcome', sometimes 'result')
        if 'winner' in first_match['info']['outcome']:
            print(f"Winner: {first_match['info']['outcome']['winner']}")
        elif 'result' in first_match['info']['outcome']:
             print(f"Result: {first_match['info']['outcome']['result']}")

        # The 'innings' key has the ball-by-ball data
        print(f"Innings data available for {len(first_match['innings'])} innings.")

except FileNotFoundError:
    print(f"Error: Folder not found at '{folder_path}'")
    print("Please make sure your 'ipl_json' folder is in the same directory as your script.")
except Exception as e:
    print(f"An error occurred: {e}")

import pandas as pd
# Assuming 'all_matches_data' is your list from the previous step

# 1. Extract the 'info' part from each match
# This is a list of dictionaries, perfect for creating a DataFrame
match_info_list = [match['info'] for match in all_matches_data]

# 2. Create the DataFrame
df_matches = pd.DataFrame(match_info_list)

# 3. Inspect your new DataFrame
print("--- DataFrame created successfully! ---")
print("\nFirst 5 rows:")
print(df_matches.head())

print("\n\nDataFrame Info (columns and data types):")
df_matches.info()

# --- Example: Flatten the 'outcome' column ---

# This creates a new 'winner' column by looking inside the 'outcome' dictionary
# .get('winner') is a safe way to get the value; it returns 'None' if 'winner' doesn't exist
df_matches['winner'] = df_matches['outcome'].apply(lambda x: x.get('winner'))

# Now check the head again, you should see a new 'winner' column!
print("\n--- DataFrame with new 'winner' column ---")
print(df_matches[['teams', 'venue', 'toss', 'winner']].head())

# Assuming 'df_matches' is your DataFrame from the previous step

# 1. Extract 'team1' and 'team2' from the 'teams' list
# We use .apply() and a lambda function to get the 0th and 1st item from the list
df_matches['team1'] = df_matches['teams'].apply(lambda x: x[0])
df_matches['team2'] = df_matches['teams'].apply(lambda x: x[1])

# 2. Define a function to identify the home and away teams
def find_home_team(row):
    # Get the city, converting NaN (missing) values to an empty string
    city = str(row['city']) 
    team1 = row['team1']
    team2 = row['team2']
    
    # Handle NaN/missing cities (e.g., matches in the UAE)
    if city == 'nan':
        return 'Neutral', 'Neutral'
    
    # Check if the city name is in one of the team names
    if city in team1:
        return team1, team2  # team1 is home, team2 is away
    elif city in team2:
        return team2, team1  # team2 is home, team1 is away
    else:
        # It's a neutral venue (e.g., a final in a different city)
        return 'Neutral', 'Neutral'

# 3. Apply the function to create new 'home_team' and 'away_team' columns
# axis=1 tells pandas to apply the function to each row
# result_type='expand' splits the function's (home, away) output into two columns
df_matches[['home_team', 'away_team']] = df_matches.apply(find_home_team, axis=1, result_type='expand')


# 4. Inspect the new columns
print("--- DataFrame with Home/Away teams ---")

# Let's look at a few examples, including neutral games
columns_to_show = ['city', 'team1', 'team2', 'home_team', 'away_team']

print("\nExample: Home/Away games:")
# Show rows where a home team was identified
print(df_matches[df_matches['home_team'] != 'Neutral'][columns_to_show].head())

print("\nExample: Neutral venue games:")
# Show rows where it was a neutral game
print(df_matches[df_matches['home_team'] == 'Neutral'][columns_to_show].head())

import numpy as np

# 1. Define the conditions
condition_home_win = (df_matches['home_team'] == df_matches['winner'])
condition_neutral = (df_matches['home_team'] == 'Neutral')

# 2. Use np.select to apply conditions
# - If condition_home_win is true, set to 1.
# - Else, if condition_neutral is true, set to np.nan.
# - Otherwise (default), set to 0 (home team lost).
df_matches['home_team_win'] = np.select(
    [condition_home_win, condition_neutral],  # Conditions
    [1, np.nan],                              # Outcomes
    default=0                                 # Default outcome
)

# 3. Inspect the results
print("--- DataFrame with 'home_team_win' target variable ---")
columns_to_show = ['home_team', 'away_team', 'winner', 'home_team_win']

print("\nExample: Home wins")
print(df_matches[df_matches['home_team_win'] == 1][columns_to_show].head())

print("\nExample: Home losses")
print(df_matches[df_matches['home_team_win'] == 0][columns_to_show].head())

print("\nExample: Neutral games (NaN)")
print(df_matches[df_matches['home_team_win'].isna()][columns_to_show].head())

import numpy as np

# 1. Extract 'toss_winner' and 'toss_decision'
# The 'toss' column is a dictionary, so we use .apply(pd.Series) 
# to split it into new columns.
toss_df = df_matches['toss'].apply(pd.Series)
df_matches['toss_winner'] = toss_df['winner']
df_matches['toss_decision'] = toss_df['decision']

# 2. Create 'home_team_won_toss' feature
# This will be 1 if home team won, 0 if away team won, and NaN for neutral games
conditions = [
    (df_matches['toss_winner'] == df_matches['home_team']),  # Home team won toss
    (df_matches['home_team'] == 'Neutral')                 # Neutral game
]
choices = [1, np.nan]  # 1 for home win, NaN for neutral
df_matches['home_team_won_toss'] = np.select(conditions, choices, default=0)

# 3. Inspect the new columns
print("--- DataFrame with new toss features ---")
columns_to_show = [
    'home_team', 
    'away_team', 
    'toss_winner', 
    'toss_decision', 
    'home_team_won_toss'
]

print(df_matches[columns_to_show].head())

import pandas as pd

# --- Step 1: Ensure matches are in chronological order ---

# Extract the first date (as a string) from the 'dates' list
df_matches['date'] = df_matches['dates'].apply(lambda x: x[0])

# Convert the 'date' column to datetime objects
df_matches['date'] = pd.to_datetime(df_matches['date'])

# Sort the entire DataFrame by date (oldest to newest)
df_matches = df_matches.sort_values(by='date', ascending=True)

# Create a unique match_id to track each game
df_matches = df_matches.reset_index(drop=True)
df_matches['match_id'] = df_matches.index

# --- Step 2: Create a DataFrame listing every game for every team ---

# We need to "unpivot" the data so we have one row per team, per match
team1_df = df_matches[['match_id', 'date', 'team1', 'winner']]
team1_df = team1_df.rename(columns={'team1': 'team'})

team2_df = df_matches[['match_id', 'date', 'team2', 'winner']]
team2_df = team2_df.rename(columns={'team2': 'team'})

# Combine them into one big DataFrame
all_games_df = pd.concat([team1_df, team2_df])
all_games_df = all_games_df.sort_values(by='date')

# --- Step 3: Calculate wins and rolling form ---

# Create a 'win' column (1 if the team won, 0 if they lost)
all_games_df['win'] = (all_games_df['team'] == all_games_df['winner']).astype(int)

# Calculate the rolling 5-game win percentage (form) for each team
# .shift(1) is CRUCIAL: it calculates form based on games *before* the current one
all_games_df['form'] = all_games_df.groupby('team')['win'].transform(
    lambda x: x.rolling(window=5, min_periods=1).mean().shift(1)
)

# --- Step 4: Map the form data back to our original DataFrame ---

# First, get the 'form' for team1
team1_form = all_games_df[
    all_games_df['team'].isin(df_matches['team1'])
][['match_id', 'team', 'form']]

df_matches = df_matches.merge(
    team1_form, 
    left_on=['match_id', 'team1'], 
    right_on=['match_id', 'team'], 
    how='left'
)
df_matches = df_matches.rename(columns={'form': 'team1_form'})
df_matches = df_matches.drop(columns='team') # Clean up extra column

# Second, get the 'form' for team2
team2_form = all_games_df[
    all_games_df['team'].isin(df_matches['team2'])
][['match_id', 'team', 'form']]

df_matches = df_matches.merge(
    team2_form, 
    left_on=['match_id', 'team2'], 
    right_on=['match_id', 'team'], 
    how='left'
)
df_matches = df_matches.rename(columns={'form': 'team2_form'})
df_matches = df_matches.drop(columns='team') # Clean up extra column


# --- Step 5: Inspect the results ---
print("--- DataFrame with Team Form (Last 5 Games) ---")
columns_to_show = [
    'date', 
    'team1', 
    'team1_form', 
    'team2', 
    'team2_form', 
    'winner'
]

# .tail() is more interesting here, as .head() will just show NaNs
print(df_matches[columns_to_show].tail())

print("\nExample: Check a specific team's form calculation")
# Let's look at one team's first few games to see form build up
team_name = all_games_df['team'].iloc[0] # Get the first team
print(all_games_df[all_games_df['team'] == team_name][['date', 'team', 'win', 'form']].head(10))

# --- Step 1: Create a canonical 'matchup' ID ---
# This ensures that (Team A vs Team B) is the same as (Team B vs Team A)
# We use 'frozenset' because it's hashable and can be used in groupby
df_matches['matchup'] = df_matches.apply(
    lambda row: frozenset([row['team1'], row['team2']]), 
    axis=1
)

# --- Step 2: Identify wins for team1 and team2 ---
# We need to know who won relative to the 'team1' and 'team2' columns
df_matches['team1_won'] = (df_matches['winner'] == df_matches['team1']).astype(int)
df_matches['team2_won'] = (df_matches['winner'] == df_matches['team2']).astype(int)

# --- Step 3: Calculate prior H2H wins for each team ---
# We'll group by the 'matchup' and calculate the cumulative sum of wins
# .shift(1) is critical to prevent data leakage (it gets wins *before* this match)

# Use .transform() to apply the calculation within each group and align it
# with the original df_matches index
df_matches['team1_h2h_wins_prior'] = df_matches.groupby('matchup')['team1_won'].transform(
    lambda x: x.cumsum().shift(1)
)
df_matches['team2_h2h_wins_prior'] = df_matches.groupby('matchup')['team2_won'].transform(
    lambda x: x.cumsum().shift(1)
)

# --- Step 4: Calculate H2H win percentages ---
df_matches['h2h_total_games_prior'] = (
    df_matches['team1_h2h_wins_prior'] + df_matches['team2_h2h_wins_prior']
)

# Calculate win percentage for team 1
df_matches['team1_h2h_win_pct'] = (
    df_matches['team1_h2h_wins_prior'] / df_matches['h2h_total_games_prior']
)

# --- Step 5: Clean up and inspect ---

# The first time two teams play, the H2H record is 0/0, which results in NaN.
# We'll fill these NaNs with 0.5, assuming no history means a 50/50 chance.
df_matches['team1_h2h_win_pct'] = df_matches['team1_h2h_win_pct'].fillna(0.5)

# Fill the prior wins/games NaNs with 0 (for first-time matchups)
# --- THIS IS THE CORRECTED LINE ---
df_matches['team1_h2h_wins_prior'] = df_matches['team1_h2h_wins_prior'].fillna(0)
# ----------------------------------
df_matches['team2_h2h_wins_prior'] = df_matches['team2_h2h_wins_prior'].fillna(0)
df_matches['h2h_total_games_prior'] = df_matches['h2h_total_games_prior'].fillna(0)


# --- Step 6: Inspect the results ---
print("--- DataFrame with H2H Features ---")
columns_to_show = [
    'date', 
    'team1', 
    'team2', 
    'h2h_total_games_prior',
    'team1_h2h_wins_prior',
    'team1_h2h_win_pct',
    'winner'
]

# Let's find a specific matchup to see it in action
example_matchup = df_matches['matchup'].iloc[0] # Get the first matchup
print(f"Example H2H for: {example_matchup}\n")
print(df_matches[df_matches['matchup'] == example_matchup][columns_to_show].head(10))


# --- Step 6: Inspect the results ---
print("--- DataFrame with H2H Features ---")
columns_to_show = [
    'date', 
    'team1', 
    'team2', 
    'h2h_total_games_prior',
    'team1_h2h_wins_prior',
    'team1_h2h_win_pct',
    'winner'
]

# Let's find a specific matchup to see it in action
example_matchup = df_matches['matchup'].iloc[0] # Get the first matchup
print(f"Example H2H for: {example_matchup}\n")
print(df_matches[df_matches['matchup'] == example_matchup][columns_to_show].head(10))

# Convert 'toss_decision' to '1' for 'bat' and '0' for 'field'
df_matches['toss_decision_bat'] = (df_matches['toss_decision'] == 'bat').astype(int)

print("--- 'toss_decision' encoded ---")
print(df_matches[['toss_decision', 'toss_decision_bat']].head())

# Create a feature for form difference
df_matches['form_differential'] = df_matches['team1_form'] - df_matches['team2_form']

# Our 'team1_h2h_win_pct' is already a good differential feature.
# A value of 1.0 means team1 always wins; 0.0 means team2 always wins; 0.5 is even.
# We'll rename it for clarity.
df_matches['h2h_win_pct'] = df_matches['team1_h2h_win_pct']

print("\n--- Differential features created ---")
print(df_matches[['team1_form', 'team2_form', 'form_differential', 'h2h_win_pct']].tail())

# Define the features (X) and the target (y) we want to use
feature_columns = [
    'home_team_won_toss',  # 1, 0
    'toss_decision_bat',   # 1, 0
    'form_differential',   # e.g., 0.2 (team1 in better form)
    'h2h_win_pct'          # e.g., 0.75 (team1 wins 75% of H2H)
]
target_column = 'home_team_win' # 1, 0

# Create the final modeling DataFrame
df_model = df_matches[feature_columns + [target_column]]

# Drop rows with any NaN values
# This cleanly removes:
# 1. Neutral games (NaN in 'home_team_win' and 'home_team_won_toss')
# 2. Early-season games (NaN in 'form_differential')
df_model = df_model.dropna()

print(f"\n--- Data cleaned for modeling ---")
print(f"Original matches: {len(df_matches)}")
print(f"Rows ready for modeling: {len(df_model)}")

print("\nFinal clean data (Head):")
print(df_model.head())

# We're building a model to predict 'home_team_win'
y = df_model[target_column]
X = df_model[feature_columns]

# Set a split point (e.g., 80% for training, 20% for testing)
split_percentage = 0.8
split_index = int(len(X) * split_percentage)

# Split the data chronologically
X_train = X.iloc[:split_index]
y_train = y.iloc[:split_index]

X_test = X.iloc[split_index:]
y_test = y.iloc[split_index:]

print(f"\n--- Data split for training and testing ---")
print(f"Total samples: {len(X)}")
print(f"Training samples (X_train): {len(X_train)}")
print(f"Testing samples (X_test):  {len(X_test)}")

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd

# --- Step 1: Initialize and Train the Model ---
# (Assuming X_train, y_train, X_test, y_test exist from the previous step)

# Initialize the model
model = LogisticRegression()

# Train the model on our historical training data
model.fit(X_train, y_train)

print("--- Model trained successfully! ---")


# --- Step 2: Make Predictions on the Test Set ---

# Use the trained model to predict the outcomes for the test set (the "future" data)
y_pred = model.predict(X_test)

# To see the probabilities (e.g., 60% chance of home win), you can use:
y_pred_probs = model.predict_proba(X_test)


# --- Step 3: Evaluate the Model's Performance ---

# Calculate the overall accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"\n--- Model Evaluation ---")
print(f"Overall Accuracy: {accuracy * 100:.2f}%")

# Print a detailed classification report
print("\nClassification Report:")
# target_names=['Home Loss', 'Home Win'] makes the report easier to read
print(classification_report(y_test, y_pred, target_names=['Home Loss', 'Home Win']))


# --- Step 4: Understand *Which* Features Matter ---

print("\n--- Feature Importance (Model Coefficients) ---")
# 'model.coef_[0]' holds the "importance" score for each feature
feature_importance = pd.DataFrame(
    data=model.coef_[0],
    index=X.columns,  # Assumes 'X' is the DataFrame used for X_train
    columns=['Importance']
)
# Sort by absolute value to see the biggest drivers
feature_importance['Abs_Importance'] = feature_importance['Importance'].abs()
print(feature_importance.sort_values(by='Abs_Importance', ascending=False))

### Now working on player data

import pandas as pd
import sys

# (Assuming 'all_matches_data' is your raw list of JSON objects)
all_deliveries = []

print("Parsing ball-by-ball data...")

for match_num, match in enumerate(all_matches_data):
    
    match_date = match['info']['dates'][0]
    match_venue = match['info']['venue']
    
    for inning_num_index, inning_data in enumerate(match['innings']):
        
        inning_num = inning_num_index + 1 
        batting_team = inning_data['team']
        
        if 'overs' not in inning_data:
            continue 

        for over in inning_data['overs']:
            over_num = over['over']
            
            for ball in over['deliveries']:
                
                # --- START OF FIX ---
                # Changed 'batsman' to 'batter'
                if 'batter' not in ball or 'runs' not in ball:
                    continue 
                # --- END OF FIX ---

                # Create a dictionary for this single ball
                delivery_dict = {
                    'match_num': match_num, 
                    'date': match_date,
                    'venue': match_venue,
                    'inning': inning_num,
                    'batting_team': batting_team,
                    'over': over_num,
                    'ball': ball.get('delivery'), 
                    # --- START OF FIX ---
                    'batter': ball['batter'], # Changed from 'batsman'
                    # --- END OF FIX ---
                    'bowler': ball['bowler'],
                    'non_striker': ball['non_striker'],
                    'runs_batter': ball['runs'].get('batter', 0), # Changed from 'runs_batsman'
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
print("Creating ball-by-ball DataFrame...")

# --- Step 2: Create the Master Ball-by-Ball DataFrame ---
df_bxb = pd.DataFrame(all_deliveries)

if df_bxb.empty:
    print("\n--- ERROR ---")
    print("No deliveries were parsed from the data.")
    print("This could mean the 'ipl_json' folder is empty, or the")
    print("JSON structure has changed significantly.")
    print("Exiting script.")
    sys.exit() 
else:
    df_bxb['date'] = pd.to_datetime(df_bxb['date'])
    df_bxb = df_bxb.sort_values(by='date', ascending=True)

    print("\n--- Ball-by-Ball (df_bxb) DataFrame ---")
    print(df_bxb.head())

    print("\nColumns in df_bxb:")
    df_bxb.info()

import pandas as pd
import numpy as np

# (Assuming 'df_bxb' and 'df_matches' are already loaded)

# --- 1. Enrich Ball-by-Ball Data ---
# We need to get the correct, sorted 'match_id' into df_bxb.

print("Enriching ball-by-ball data...")

# Create helper DataFrame from df_matches
matches_selector = df_matches[['match_id', 'date', 'venue', 'team1', 'team2']]

# Merge 1: Link where batting_team was team1
merged_1 = pd.merge(
    df_bxb,
    matches_selector,
    left_on=['date', 'venue', 'batting_team'],
    right_on=['date', 'venue', 'team1'],
    how='left'
)

# Merge 2: Link where batting_team was team2
merged_2 = pd.merge(
    df_bxb,
    matches_selector,
    left_on=['date', 'venue', 'batting_team'],
    right_on=['date', 'venue', 'team2'],
    how='left'
)

# --- START OF FIX ---
# Combine the 'match_id' from both merges.
# The column name is just 'match_id', not 'match_id_x' or 'match_id_y'.
df_bxb['match_id'] = merged_1['match_id'].fillna(merged_2['match_id'])
# --- END OF FIX ---

# Now, add 'team1', 'team2', and 'bowling_team' to df_bxb
df_bxb = pd.merge(
    df_bxb,
    matches_selector[['match_id', 'team1', 'team2']],
    on='match_id',
    how='left'
)

# Determine the bowling_team for every ball
df_bxb['bowling_team'] = np.where(
    df_bxb['batting_team'] == df_bxb['team1'], 
    df_bxb['team2'], 
    df_bxb['team1']
)

# Create a helper column for 'is_bowler_wicket' (excludes run outs, etc.)
df_bxb['is_bowler_wicket'] = (
    (df_bxb['wicket'] == True) &
    (~df_bxb['wicket_kind'].isin(['run out', 'retired hurt', 'obstructing the field', 'retired out']))
).astype(int)

# Drop rows that couldn't be matched (e.g., from abandoned games)
df_bxb = df_bxb.dropna(subset=['match_id'])

# --- 2. Create Batting Summary ---
print("Creating batting summary...")

# Group by match, team, and batter and aggregate
df_bat_summary = df_bxb.groupby(
    ['match_id', 'batting_team', 'batter'] # Corrected to 'batter'
).agg(
    runs_scored=('runs_batter', 'sum'), # Corrected to 'runs_batter'
    balls_faced=('ball', 'count') 
).reset_index()

# Add 'dismissed' status
dismissals = df_bxb[df_bxb['player_dismissed'].notna()][['match_id', 'player_dismissed']]
dismissals['dismissed'] = 1
dismissals = dismissals.rename(columns={'player_dismissed': 'batter'}) # Corrected to 'batter'

# Merge dismissed status into the summary
df_bat_summary = pd.merge(
    df_bat_summary,
    dismissals,
    on=['match_id', 'batter'], # Corrected to 'batter'
    how='left'
)
df_bat_summary['dismissed'] = df_bat_summary['dismissed'].fillna(0)

print("\n--- Batting Summary (df_bat_summary) ---")
print(df_bat_summary.head())

# --- 3. Create Bowling Summary ---
print("\nCreating bowling summary...")

# Group by match, team, and bowler and aggregate
df_bowl_summary = df_bxb.groupby(
    ['match_id', 'bowling_team', 'bowler']
).agg(
    runs_conceded=('runs_total', 'sum'),
    balls_bowled=('ball', 'count'),      
    wickets_taken=('is_bowler_wicket', 'sum')
).reset_index()

print("\n--- Bowling Summary (df_bowl_summary) ---")
print(df_bowl_summary.head())

import numpy as np

# (Assuming 'df_bat_summary' is your DataFrame)

# --- Step 1: Calculate per-match stats (Strike Rate) ---
# Use np.where to avoid dividing by zero if balls_faced is 0
df_bat_summary['strike_rate'] = np.where(
    df_bat_summary['balls_faced'] == 0, 0,
    (df_bat_summary['runs_scored'] / df_bat_summary['balls_faced']) * 100
)

# --- Step 2: Ensure chronological order ---
df_bat_summary = df_bat_summary.sort_values(by='match_id')

# --- Step 3: Calculate rolling form (last 5 games) ---

# .shift(1) is critical to prevent data leakage (it gets form *before* the current match)
window_size = 5
min_periods = 1

# --- START OF FIX ---
# Calculate rolling average runs
df_bat_summary['form_rolling_runs'] = df_bat_summary.groupby('batter')['runs_scored'].transform(
    lambda x: x.rolling(window=window_size, min_periods=min_periods).mean().shift(1)
)

# Calculate rolling average strike rate
df_bat_summary['form_rolling_sr'] = df_bat_summary.groupby('batter')['strike_rate'].transform(
    lambda x: x.rolling(window=window_size, min_periods=min_periods).mean().shift(1)
)
# --- END OF FIX ---

# --- Step 4: Inspect the results ---
print("--- Batting Summary with Rolling Form ---")
# Let's look at one player's history to see the rolling form build up
example_batter = df_bat_summary['batter'].iloc[0] # Changed to 'batter'
print(f"Example for: {example_batter}\n")
print(
    df_bat_summary[df_bat_summary['batter'] == example_batter][ # Changed to 'batter'
        ['match_id', 'runs_scored', 'strike_rate', 'form_rolling_runs', 'form_rolling_sr']
    ].head(10)
)

# (Assuming 'df_bowl_summary' is your DataFrame)

# --- Step 1: Calculate per-match stats (Economy) ---
# Economy = (runs_conceded / balls_bowled) * 6
df_bowl_summary['economy'] = np.where(
    df_bowl_summary['balls_bowled'] == 0, 0,
    (df_bowl_summary['runs_conceded'] / df_bowl_summary['balls_bowled']) * 6
)

# --- Step 2: Ensure chronological order ---
df_bowl_summary = df_bowl_summary.sort_values(by='match_id')

# --- Step 3: Calculate rolling form (last 5 games) ---
# We'll calculate rolling average economy and rolling average wickets

# Calculate rolling average economy
df_bowl_summary['form_rolling_economy'] = df_bowl_summary.groupby('bowler')['economy'].transform(
    lambda x: x.rolling(window=window_size, min_periods=min_periods).mean().shift(1)
)

# Calculate rolling average wickets
df_bowl_summary['form_rolling_wickets'] = df_bowl_summary.groupby('bowler')['wickets_taken'].transform(
    lambda x: x.rolling(window=window_size, min_periods=min_periods).mean().shift(1)
)

# --- Step 4: Inspect the results ---
print("\n--- Bowling Summary with Rolling Form ---")
# Let's look at one player's history
example_bowler = df_bowl_summary['bowler'].iloc[0]
print(f"Example for: {example_bowler}\n")
print(
    df_bowl_summary[df_bowl_summary['bowler'] == example_bowler][
        ['match_id', 'wickets_taken', 'economy', 'form_rolling_wickets', 'form_rolling_economy']
    ].head(10)
)

# (Assuming 'all_matches_data' is your raw list of JSONs)
# (Assuming 'df_matches' has your 'match_id' and 'team1', 'team2' columns)

print("Extracting Playing XI from raw data...")

# We'll store the XIs in a list of dictionaries
playing_xi_list = []

for match_num, match_data in enumerate(all_matches_data):
    # Use 'match_num' as a temporary key to link back to 'df_bxb's key
    # But a more robust way is to use date and venue
    
    # Get the teams as they are listed in the 'info' section
    team_names = match_data['info']['teams']
    team1_name = team_names[0]
    team2_name = team_names[1]

    # Get the player lists
    team1_players = match_data['info']['players'][team1_name]
    team2_players = match_data['info']['players'][team2_name]
    
    # Add to our list
    playing_xi_list.append({
        'date': pd.to_datetime(match_data['info']['dates'][0]),
        'venue': match_data['info']['venue'],
        'team1_name_raw': team1_name, # Use these to match
        'team2_name_raw': team2_name, # Use these to match
        'team1_players': team1_players,
        'team2_players': team2_players
    })

# Convert to a DataFrame
df_playing_xi = pd.DataFrame(playing_xi_list)

# Now, let's merge this with 'df_matches' to get the correct 'match_id'
# We must merge on date, venue, and the team names
df_matches = pd.merge(
    df_matches,
    df_playing_xi,
    left_on=['date', 'venue', 'team1', 'team2'],
    right_on=['date', 'venue', 'team1_name_raw', 'team2_name_raw'],
    how='left'
)

# We now have 'team1_players' and 'team2_players' (as lists) in 'df_matches'
print("Playing XI successfully merged into 'df_matches'.")
print(df_matches[['match_id', 'team1', 'team1_players']].head())

# (Assuming 'df_bat_summary' and 'df_bowl_summary' are ready)

# Fill NaNs in our player form data with 0
df_bat_summary_filled = df_bat_summary.fillna(0)
df_bowl_summary_filled = df_bowl_summary.fillna(0)

# (Assuming 'df_bat_summary_filled' and 'df_bowl_summary_filled' are ready)

print("\nAggregating player form scores for each match...")

# Create new columns in df_matches, initialized to 0
df_matches['team1_bat_runs_form'] = 0.0
df_matches['team1_bat_sr_form'] = 0.0
df_matches['team1_bowl_wkts_form'] = 0.0
df_matches['team1_bowl_econ_form'] = 0.0

df_matches['team2_bat_runs_form'] = 0.0
df_matches['team2_bat_sr_form'] = 0.0
df_matches['team2_bowl_wkts_form'] = 0.0
df_matches['team2_bowl_econ_form'] = 0.0

# --- We will use .iterrows() for clarity ---

for index, row in df_matches.iterrows():
    match_id = row['match_id']
    team1_xi = row.get('team1_players') # Use .get() for safety
    team2_xi = row.get('team2_players') # Use .get() for safety

    # Skip if player data is missing for this row
    if not isinstance(team1_xi, list) or not isinstance(team2_xi, list):
        continue 
    
    # --- Get form data for this specific match ---
    # We must filter by 'match_id' to get the form *before* this match
    
    # Batting
    bat_form_this_match = df_bat_summary_filled[
        df_bat_summary_filled['match_id'] == match_id
    ]
    # Bowling
    bowl_form_this_match = df_bowl_summary_filled[
        df_bowl_summary_filled['match_id'] == match_id
    ]

    # --- Aggregate for Team 1 ---
    # --- START OF FIX ---
    t1_bat_form = bat_form_this_match[bat_form_this_match['batter'].isin(team1_xi)] # Changed to 'batter'
    # --- END OF FIX ---
    t1_bowl_form = bowl_form_this_match[bowl_form_this_match['bowler'].isin(team1_xi)]

    df_matches.at[index, 'team1_bat_runs_form'] = t1_bat_form['form_rolling_runs'].sum()
    df_matches.at[index, 'team1_bat_sr_form'] = t1_bat_form['form_rolling_sr'].sum()
    df_matches.at[index, 'team1_bowl_wkts_form'] = t1_bowl_form['form_rolling_wickets'].sum()
    df_matches.at[index, 'team1_bowl_econ_form'] = t1_bowl_form['form_rolling_economy'].sum()

    # --- Aggregate for Team 2 ---
    # --- START OF FIX ---
    t2_bat_form = bat_form_this_match[bat_form_this_match['batter'].isin(team2_xi)] # Changed to 'batter'
    # --- END OF FIX ---
    t2_bowl_form = bowl_form_this_match[bowl_form_this_match['bowler'].isin(team2_xi)]
    
    df_matches.at[index, 'team2_bat_runs_form'] = t2_bat_form['form_rolling_runs'].sum()
    df_matches.at[index, 'team2_bat_sr_form'] = t2_bat_form['form_rolling_sr'].sum()
    df_matches.at[index, 'team2_bowl_wkts_form'] = t2_bowl_form['form_rolling_wickets'].sum()
    df_matches.at[index, 'team2_bowl_econ_form'] = t2_bowl_form['form_rolling_economy'].sum()

print("Aggregation complete!")

# --- Inspect the new features ---
new_feature_cols = [
    'match_id',
    'team1',
    'team1_bat_runs_form',
    'team1_bowl_wkts_form',
    'team2',
    'team2_bat_runs_form',
    'team2_bowl_wkts_form',
]
print("\n--- Final DataFrame with Aggregated Player Form ---")
# .tail() is more interesting, as .head() will be mostly 0s from first season
print(df_matches[new_feature_cols].tail(10))

# Create new differential features for batting and bowling form
df_matches['bat_runs_form_diff'] = df_matches['team1_bat_runs_form'] - df_matches['team2_bat_runs_form']
df_matches['bat_sr_form_diff'] = df_matches['team1_bat_sr_form'] - df_matches['team2_bat_sr_form']
df_matches['bowl_wkts_form_diff'] = df_matches['team1_bowl_wkts_form'] - df_matches['team2_bowl_wkts_form']

# For economy, a LOWER number is better. 
# So we'll subtract T1 from T2. A positive number will mean T1 has the better (lower) economy.
df_matches['bowl_econ_form_diff'] = df_matches['team2_bowl_econ_form'] - df_matches['team1_bowl_econ_form']

print("--- New player-level differential features created ---")

from sklearn.model_selection import train_test_split
import numpy as np

# Define ALL the features (X) and the target (y) we want to use
feature_columns = [
    # Old features
    'home_team_won_toss',  
    'toss_decision_bat',   
    'h2h_win_pct',
    
    # New player-level features
    'bat_runs_form_diff',
    'bat_sr_form_diff',
    'bowl_wkts_form_diff',
    'bowl_econ_form_diff'
]
target_column = 'home_team_win'

# Create the final modeling DataFrame
df_model_v2 = df_matches[feature_columns + [target_column]]

# Drop rows with any NaN values
# This drops:
# 1. Neutral games (NaN in 'home_team_win', 'home_team_won_toss')
# 2. Early-season games where form (team or player) hasn't been established
df_model_v2 = df_model_v2.dropna()

print(f"\n--- Data cleaned for modeling ---")
print(f"Original matches: {len(df_matches)}")
print(f"Rows ready for modeling: {len(df_model_v2)}")

# --- Split the Data (Chronological) ---

y = df_model_v2[target_column]
X = df_model_v2[feature_columns]

# Set a split point (e.g., 80% for training, 20% for testing)
split_percentage = 0.8
split_index = int(len(X) * split_percentage)

# Split the data chronologically
X_train = X.iloc[:split_index]
y_train = y.iloc[:split_index]

X_test = X.iloc[split_index:]
y_test = y.iloc[split_index:]

print(f"\n--- Data split for training and testing ---")
print(f"Training samples (X_train): {len(X_train)}")
print(f"Testing samples (X_test):  {len(X_test)}")

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd

# --- Step 1: Initialize and Train the Model ---
model_v2 = LogisticRegression(max_iter=1000) # Increased max_iter for safety
model_v2.fit(X_train, y_train)

print("\n--- Model V2 (Player Features) trained successfully! ---")

# --- Step 2: Make Predictions on the Test Set ---
y_pred_v2 = model_v2.predict(X_test)

# --- Step 3: Evaluate the Model's Performance ---
accuracy_v2 = accuracy_score(y_test, y_pred_v2)

print(f"\n--- Model V2 Evaluation ---")
print(f"Overall Accuracy: {accuracy_v2 * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_v2, target_names=['Home Loss', 'Home Win']))

# --- Step 4: Understand *Which* Features Matter ---
print("\n--- Feature Importance (Model V2 Coefficients) ---")
feature_importance_v2 = pd.DataFrame(
    data=model_v2.coef_[0],
    index=X.columns,
    columns=['Importance']
)
feature_importance_v2['Abs_Importance'] = feature_importance_v2['Importance'].abs()
print(feature_importance_v2.sort_values(by='Abs_Importance', ascending=False))

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd

# --- Step 1: Initialize and Train the Model ---
# (Assuming X_train, y_train, X_test, y_test exist from the previous step)

# Initialize the model. We can add a few common parameters:
# n_estimators = number of "trees" in the forest
# min_samples_leaf = helps prevent overfitting
# random_state = ensures you get the same result every time you run it
model_rf = RandomForestClassifier(
    n_estimators=100, 
    min_samples_leaf=10, 
    random_state=42,
    n_jobs=-1  # Use all available CPU cores
)

# Train the model
print("--- Training Random Forest model... ---")
model_rf.fit(X_train, y_train)
print("Model trained successfully!")

# --- Step 2: Make Predictions on the Test Set ---
y_pred_rf = model_rf.predict(X_test)

# --- Step 3: Evaluate the Model's Performance ---
accuracy_rf = accuracy_score(y_test, y_pred_rf)

print(f"\n--- Random Forest Model Evaluation ---")
print(f"Overall Accuracy: {accuracy_rf * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf, target_names=['Home Loss', 'Home Win']))

# --- Step 4: Understand *Which* Features Matter ---
print("\n--- Feature Importance (Random Forest) ---")
# Random Forest has a built-in '.feature_importances_' attribute
feature_importance_rf = pd.DataFrame(
    data=model_rf.feature_importances_,
    index=X.columns, # Assumes 'X' is the DataFrame used for X_train
    columns=['Importance']
)
print(feature_importance_rf.sort_values(by='Importance', ascending=False))

from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd
import numpy as np

# (Assuming X_train, y_train, X_test, y_test exist from the previous step)

# --- Step 1: Define the Parameter Grid to Search ---
# We'll create a "grid" of settings to try.

param_dist = {
    # Number of trees in the forest
    'n_estimators': [100, 200, 300, 500, 700],
    
    # The maximum depth of each tree (helps prevent overfitting)
    'max_depth': [None, 10, 20, 30],
    
    # The minimum number of samples required to be at a leaf node
    'min_samples_leaf': [1, 2, 4, 10, 15],
    
    # The number of features to consider when looking for the best split
    'max_features': ['sqrt', 1.0] # 'sqrt' = sqrt(n_features), 1.0 = all features
}

# --- Step 2: Set up the Randomized Search ---

# Create a new, base Random Forest model
# We set random_state=42 for reproducibility
base_model = RandomForestClassifier(random_state=42, n_jobs=-1)

# n_iter = number of different combinations to try
# cv = number of cross-validation folds
# verbose=2 = gives you updates as it's running
# random_state=42 = ensures you get the same "random" combinations
tuned_search = RandomizedSearchCV(
    estimator=base_model,
    param_distributions=param_dist,
    n_iter=25,  # Try 25 different combinations
    cv=5,       # Use 5-fold cross-validation
    verbose=2,
    random_state=42,
    n_jobs=-1   # Use all available CPU cores
)

# --- Step 3: Run the Search ---
print("--- Starting Hyperparameter Tuning (this may take a few minutes)... ---")
tuned_search.fit(X_train, y_train)
print("Tuning complete!")

# --- Step 4: Get the Best Model and Evaluate ---

# Show the best settings it found
print(f"\nBest parameters found: {tuned_search.best_params_}")

# Get the single best model from the search
best_rf_model = tuned_search.best_estimator_

# Make predictions on the test set
y_pred_tuned_rf = best_rf_model.predict(X_test)

# Evaluate the new, tuned model
accuracy_tuned_rf = accuracy_score(y_test, y_pred_tuned_rf)

print(f"\n--- Tuned Random Forest Model Evaluation ---")
print(f"Overall Accuracy: {accuracy_tuned_rf * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_tuned_rf, target_names=['Home Loss', 'Home Win']))

# --- Step 5: Check Feature Importance (again) ---
print("\n--- Feature Importance (Tuned Model) ---")
feature_importance_tuned_rf = pd.DataFrame(
    data=best_rf_model.feature_importances_,
    index=X.columns,
    columns=['Importance']
)
print(feature_importance_tuned_rf.sort_values(by='Importance', ascending=False))

import joblib

# (Assuming 'best_rf_model' is your trained, tuned model)
# (Assuming 'X' is your features DataFrame, we need it for the column list)

# Define a filename
model_filename = 'cricket_win_predictor.joblib'
feature_list = X.columns.tolist() # Get the list of feature names

# Save the model and the feature list in a dictionary
# This is the best practice: it ensures you always know the feature order
model_to_save = {
    'model': best_rf_model,
    'feature_names': feature_list
}

# Dump the model to the file
joblib.dump(model_to_save, model_filename)

print(f"--- Model saved successfully as '{model_filename}' ---")
print(f"Model trained on these features (order is important): {feature_list}")