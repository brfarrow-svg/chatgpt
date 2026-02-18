from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from pybaseball import playerid_lookup, statcast_batter, statcast_pitcher
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_EVENTS = {
    "single": "single",
    "double": "double",
    "triple": "triple",
    "home_run": "home_run",
    "strikeout": "strikeout",
    "walk": "walk",
}

REQUIRED_PROB_ORDER = ["home_run", "single", "double", "triple", "strikeout", "walk"]

NUMERIC_FEATURES = [
    "launch_speed",
    "launch_angle",
    "release_speed",
    "spin_rate_deprecated",
    "plate_x",
    "plate_z",
    "sz_top",
    "sz_bot",
    "balls",
    "strikes",
    "estimated_ba_using_speedangle",
    "estimated_woba_using_speedangle",
    "delta_run_exp",
    "batter_event_rate_single",
    "batter_event_rate_double",
    "batter_event_rate_triple",
    "batter_event_rate_home_run",
    "batter_event_rate_strikeout",
    "batter_event_rate_walk",
    "pitcher_event_rate_single",
    "pitcher_event_rate_double",
    "pitcher_event_rate_triple",
    "pitcher_event_rate_home_run",
    "pitcher_event_rate_strikeout",
    "pitcher_event_rate_walk",
    "hr_factor",
    "single_factor",
    "double_factor",
    "triple_factor",
    "so_factor",
    "bb_factor",
]

CATEGORICAL_FEATURES = ["stand", "p_throws", "home_team", "away_team", "inning_topbot"]


@dataclass
class PredictionResult:
    probabilities: Dict[str, float]
    training_rows: int
    explanation_points: List[str]


class MLBOutcomePredictor:
    def __init__(self, park_factor_path: str = "park_factors.csv"):
        self.park_factors = pd.read_csv(park_factor_path)
        self.pipeline: Pipeline | None = None
        self.class_names: List[str] = []

    @staticmethod
    def resolve_player_id(full_name: str) -> int:
        parts = full_name.strip().split()
        if len(parts) < 2:
            raise ValueError("Please provide first and last name (e.g., Aaron Judge).")
        first, last = parts[0], " ".join(parts[1:])
        matches = playerid_lookup(last=last, first=first)
        if matches.empty:
            raise ValueError(f"No MLB player match found for '{full_name}'.")
        row = matches.sort_values(by="mlb_played_last", ascending=False).iloc[0]
        return int(row["key_mlbam"])

    @staticmethod
    def _window_dates(lookback_days: int) -> Tuple[str, str]:
        end_date = date.today() - timedelta(days=1)
        start_date = end_date - timedelta(days=lookback_days)
        return start_date.isoformat(), end_date.isoformat()

    def load_player_data(self, batter_id: int, pitcher_id: int, lookback_days: int = 730) -> pd.DataFrame:
        start_date, end_date = self._window_dates(lookback_days)
        batter_df = statcast_batter(start_dt=start_date, end_dt=end_date, player_id=batter_id)
        pitcher_df = statcast_pitcher(start_dt=start_date, end_dt=end_date, player_id=pitcher_id)

        cols = set(batter_df.columns).intersection(set(pitcher_df.columns))
        df = pd.concat([batter_df[list(cols)], pitcher_df[list(cols)]], ignore_index=True)
        if df.empty:
            raise ValueError("No Statcast records found in the selected lookback window.")

        df = df[df["events"].isin(TARGET_EVENTS.keys())].copy()
        if df.empty:
            raise ValueError("No qualifying plate appearances for the target outcomes were found.")

        df["target"] = df["events"].map(TARGET_EVENTS)
        return df

    @staticmethod
    def _event_rates_for_player(df: pd.DataFrame, player_col: str) -> pd.DataFrame:
        rates = (
            df.groupby([player_col, "target"]).size().unstack(fill_value=0).reindex(columns=REQUIRED_PROB_ORDER, fill_value=0)
        )
        totals = rates.sum(axis=1).replace(0, 1)
        rates = rates.div(totals, axis=0)
        return rates

    def add_aggregated_features(self, df: pd.DataFrame, batter_id: int, pitcher_id: int, ballpark: str) -> pd.DataFrame:
        batter_rates = self._event_rates_for_player(df, "batter")
        pitcher_rates = self._event_rates_for_player(df, "pitcher")

        for event_name in REQUIRED_PROB_ORDER:
            col_name = f"batter_event_rate_{event_name}"
            df[col_name] = df["batter"].map(batter_rates[event_name]).fillna(0)

            p_col_name = f"pitcher_event_rate_{event_name}"
            df[p_col_name] = df["pitcher"].map(pitcher_rates[event_name]).fillna(0)

        park_row = self.park_factors[self.park_factors["ballpark"].str.lower() == ballpark.lower()]
        if park_row.empty:
            park_row = pd.DataFrame(
                [
                    {
                        "hr_factor": 1.0,
                        "single_factor": 1.0,
                        "double_factor": 1.0,
                        "triple_factor": 1.0,
                        "so_factor": 1.0,
                        "bb_factor": 1.0,
                    }
                ]
            )

        for col in ["hr_factor", "single_factor", "double_factor", "triple_factor", "so_factor", "bb_factor"]:
            df[col] = float(park_row.iloc[0][col])

        df["is_selected_batter"] = (df["batter"] == batter_id).astype(int)
        df["is_selected_pitcher"] = (df["pitcher"] == pitcher_id).astype(int)

        return df

    def _build_pipeline(self) -> Pipeline:
        preprocessing = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    NUMERIC_FEATURES,
                ),
                (
                    "cat",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    CATEGORICAL_FEATURES,
                ),
            ]
        )

        model = HistGradientBoostingClassifier(
            learning_rate=0.06,
            max_depth=6,
            max_iter=350,
            min_samples_leaf=20,
            random_state=42,
        )

        return Pipeline(steps=[("preprocess", preprocessing), ("model", model)])

    def train(self, training_df: pd.DataFrame) -> None:
        usable_df = training_df.dropna(subset=["target"]).copy()
        X = usable_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
        y = usable_df["target"]

        self.pipeline = self._build_pipeline()
        self.pipeline.fit(X, y)
        self.class_names = list(self.pipeline.named_steps["model"].classes_)

    def predict_matchup(
        self,
        training_df: pd.DataFrame,
        batter_id: int,
        pitcher_id: int,
        ballpark: str,
    ) -> PredictionResult:
        if self.pipeline is None:
            raise RuntimeError("Model has not been trained.")

        batter_rows = training_df[training_df["batter"] == batter_id]
        pitcher_rows = training_df[training_df["pitcher"] == pitcher_id]
        source_rows = pd.concat([batter_rows, pitcher_rows], ignore_index=True)
        if source_rows.empty:
            source_rows = training_df

        prototype = source_rows.median(numeric_only=True).to_dict()
        example = {}

        for col in NUMERIC_FEATURES:
            example[col] = prototype.get(col, np.nan)

        for col in CATEGORICAL_FEATURES:
            mode_vals = source_rows[col].dropna()
            example[col] = mode_vals.mode().iloc[0] if not mode_vals.empty else "unknown"

        rates_batter = self._event_rates_for_player(training_df, "batter")
        rates_pitcher = self._event_rates_for_player(training_df, "pitcher")

        for event_name in REQUIRED_PROB_ORDER:
            example[f"batter_event_rate_{event_name}"] = float(
                rates_batter[event_name].get(batter_id, training_df["target"].eq(event_name).mean())
            )
            example[f"pitcher_event_rate_{event_name}"] = float(
                rates_pitcher[event_name].get(pitcher_id, training_df["target"].eq(event_name).mean())
            )

        park_row = self.park_factors[self.park_factors["ballpark"].str.lower() == ballpark.lower()]
        if park_row.empty:
            park_values = {
                "hr_factor": 1.0,
                "single_factor": 1.0,
                "double_factor": 1.0,
                "triple_factor": 1.0,
                "so_factor": 1.0,
                "bb_factor": 1.0,
            }
        else:
            park_values = park_row.iloc[0][
                ["hr_factor", "single_factor", "double_factor", "triple_factor", "so_factor", "bb_factor"]
            ].to_dict()

        example.update(park_values)

        example_df = pd.DataFrame([example])
        proba = self.pipeline.predict_proba(example_df)[0]
        proba_map = {k: float(v) for k, v in zip(self.class_names, proba)}

        output = {event: round(proba_map.get(event, 0.0), 4) for event in REQUIRED_PROB_ORDER}
        normalizer = sum(output.values()) or 1
        output = {k: v / normalizer for k, v in output.items()}

        explanation = [
            "A HistGradientBoostingClassifier was trained on recent Statcast plate appearances from the selected batter and pitcher.",
            "The feature set mixes pitch-level context (velocity, location, count), batter and pitcher outcome rates, handedness, and ballpark factors.",
            "Predictions are generated for a representative matchup row built from medians/modes of recent plate appearances.",
            "Probabilities are normalized across only the requested outcomes (HR, 1B, 2B, 3B, K, BB).",
        ]

        return PredictionResult(probabilities=output, training_rows=len(training_df), explanation_points=explanation)


def available_ballparks(park_factor_path: str = "park_factors.csv") -> Iterable[str]:
    parks = pd.read_csv(park_factor_path)["ballpark"].dropna().sort_values().tolist()
    return parks
