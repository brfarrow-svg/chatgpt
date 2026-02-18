# MLB Matchup Outcome Predictor

This Streamlit app asks for:

- an MLB batter
- an MLB pitcher
- a ballpark

It then predicts the probability of:

- home run
- single
- double
- triple
- strikeout
- walk

## Modeling approach

The app uses Statcast event-level data from Baseball Savant via `pybaseball`.

1. Resolve player IDs for batter and pitcher.
2. Pull recent Statcast plate appearances for both players over a configurable lookback window.
3. Keep only relevant outcomes (`single`, `double`, `triple`, `home_run`, `strikeout`, `walk`).
4. Engineer features from:
   - pitch/PA context (velocity, location, count, expected metrics)
   - batter historical rates for each target event
   - pitcher historical rates for each target event
   - park-factor adjustments (FanGraphs-style factors from `park_factors.csv`)
   - handedness and game context categories
5. Train a `HistGradientBoostingClassifier` (multiclass) and generate class probabilities for a representative matchup profile.
6. Normalize probabilities across the six requested outcomes.

## Why this is robust

- Gradient-boosted trees are strong nonlinear learners that handle mixed feature interactions well.
- The model combines player-level tendencies with pitch-level context instead of relying on a single split metric.
- Categorical one-hot encoding + numeric scaling/imputation are handled through a reproducible `sklearn` pipeline.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL and enter player names + ballpark.

## Notes

- Prediction quality depends on available sample size in the selected lookback window.
- This is an analytics estimate, not financial/betting advice.
