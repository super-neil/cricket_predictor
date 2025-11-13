import joblib
import pandas as pd

# --- 1. Load the saved model and feature names ---
model_filename = 'cricket_win_predictor.joblib'
saved_data = joblib.load(model_filename)

# Extract the model and the feature names
loaded_model = saved_data['model']
feature_names = saved_data['feature_names']

print("--- Model loaded successfully ---")
print(f"Model expects features in this order: {feature_names}")

# --- 2. Prepare new data for a single match ---
# You must create a DataFrame with the *exact* same column names and order.
# Let's invent a new match:
# - Home team lost the toss (0)
# - Toss winner chose to field (0)
# - H2H is 50/50 (0.5)
# - Home team has better batting form (e.g., +20 runs, +10 SR)
# - Home team has worse bowling form (e.g., -1 wicket, -0.5 econ)

new_match_data = {
    'home_team_won_toss': [0],
    'toss_decision_bat': [0],
    'h2h_win_pct': [0.5],
    'bat_runs_form_diff': [20.0],
    'bat_sr_form_diff': [10.5],
    'bowl_wkts_form_diff': [-1.0],
    'bowl_econ_form_diff': [-0.5] # Home team econ is 0.5 worse
}

# Create a DataFrame, ensuring the column order matches
new_match_df = pd.DataFrame(new_match_data)
new_match_df = new_match_df[feature_names] # This enforces the correct order

print("\n--- New match data (as DataFrame) ---")
print(new_match_df)

# --- 3. Make a Prediction ---
prediction = loaded_model.predict(new_match_df)
probabilities = loaded_model.predict_proba(new_match_df)

# --- 4. Show the result ---
predicted_outcome = "Home Team Win" if prediction[0] == 1 else "Home Team Loss"
win_probability_percent = probabilities[0][1] * 100 # Probability of '1' (Home Win)

print(f"\n--- Prediction ---")
print(f"Predicted Outcome: {predicted_outcome}")
print(f"Confidence (Home Win Probability): {win_probability_percent:.2f}%")