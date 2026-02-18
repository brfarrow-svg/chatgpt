from __future__ import annotations

import pandas as pd
import streamlit as st

from mlb_predictor import MLBOutcomePredictor, available_ballparks

st.set_page_config(page_title="MLB Matchup Outcome Predictor", page_icon="⚾", layout="centered")
st.title("⚾ MLB Batter vs Pitcher Outcome Predictor")
st.caption(
    "Uses Statcast data (via pybaseball / Baseball Savant), player historical tendencies, and park factors to estimate outcome probabilities."
)

with st.form("matchup_form"):
    batter_name = st.text_input("Batter full name", placeholder="e.g., Shohei Ohtani")
    pitcher_name = st.text_input("Pitcher full name", placeholder="e.g., Gerrit Cole")
    ballpark = st.selectbox("Ballpark", options=list(available_ballparks()))
    lookback = st.slider("Historical lookback window (days)", min_value=120, max_value=1095, value=730, step=30)
    submitted = st.form_submit_button("Predict outcomes")

if submitted:
    if not batter_name.strip() or not pitcher_name.strip():
        st.error("Please enter both batter and pitcher names.")
    else:
        with st.spinner("Loading Statcast data and training model..."):
            try:
                predictor = MLBOutcomePredictor()
                batter_id = predictor.resolve_player_id(batter_name)
                pitcher_id = predictor.resolve_player_id(pitcher_name)
                training_df = predictor.load_player_data(batter_id=batter_id, pitcher_id=pitcher_id, lookback_days=lookback)
                training_df = predictor.add_aggregated_features(
                    df=training_df,
                    batter_id=batter_id,
                    pitcher_id=pitcher_id,
                    ballpark=ballpark,
                )
                predictor.train(training_df)
                result = predictor.predict_matchup(
                    training_df=training_df,
                    batter_id=batter_id,
                    pitcher_id=pitcher_id,
                    ballpark=ballpark,
                )
            except Exception as exc:
                st.exception(exc)
            else:
                probs_df = pd.DataFrame(
                    {
                        "Outcome": [
                            "Home Run",
                            "Single",
                            "Double",
                            "Triple",
                            "Strikeout",
                            "Walk",
                        ],
                        "Probability": [
                            result.probabilities["home_run"],
                            result.probabilities["single"],
                            result.probabilities["double"],
                            result.probabilities["triple"],
                            result.probabilities["strikeout"],
                            result.probabilities["walk"],
                        ],
                    }
                )

                st.subheader("Predicted probabilities")
                st.bar_chart(probs_df.set_index("Outcome"))
                st.dataframe(probs_df.style.format({"Probability": "{:.2%}"}), use_container_width=True)

                st.subheader("How these predictions were produced")
                st.markdown(f"Training rows used: **{result.training_rows:,}**")
                for point in result.explanation_points:
                    st.markdown(f"- {point}")

                st.info(
                    "Modeling note: This is a matchup-oriented estimate using recent data, not a betting model. "
                    "Very small sample sizes or rapidly changing player skill can reduce reliability."
                )
