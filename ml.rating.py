# ml_rating.py
from __future__ import annotations

from typing import Dict, Optional
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report


# -------------------------------------------------------------------
# Encoding maps
# -------------------------------------------------------------------

REGION_MAP: Dict[str, int] = {
    "Central": 0,
    "Lake Geneva": 1,
    "Alpine": 2,
    "Ticino": 3,
    "East": 4,
}

TYPE_MAP: Dict[str, int] = {
    "Sightseeing": 0,
    "Museum": 1,
    "Hiking": 2,
    "Skiing": 3,
    "Adventure": 4,
    "Nature": 5,
    "Relaxation": 6,
    "Food": 7,
    "Nightlife": 8,
    "Shopping": 9,
    "Wellness": 10,
}

SEASON_MAP: Dict[str, int] = {
    "Spring": 0,
    "Summer": 1,
    "Autumn": 2,
    "Winter": 3,
}


# -------------------------------------------------------------------
# Small helpers
# -------------------------------------------------------------------

def mean_season(seasons) -> float:
    """
    Convert a list of seasons into one numeric value between 0 and 1.
    Example: ["Summer", "Autumn"] -> average of their encoded values.
    """
    if isinstance(seasons, str):
        # If a CSV stores seasons as string, e.g. "Summer,Autumn"
        seasons = [s.strip() for s in seasons.split(",")]

    vals = [SEASON_MAP.get(s, 1) for s in seasons if s in SEASON_MAP]
    return np.mean(vals) / 3.0 if vals else 0.5


def encode_activity_features(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Encode activity columns into numeric features for supervised ML.
    """
    enc = df.copy()

    enc["region_enc"] = enc["region"].map(REGION_MAP).fillna(0) / 4.0
    enc["type_enc"] = enc["type"].map(TYPE_MAP).fillna(0) / 10.0
    enc["cost_enc"] = enc["estimated_cost"].fillna(0) / 400.0
    enc["dur_enc"] = enc["duration_hours"].fillna(2) / 8.0
    enc["season_enc"] = enc["best_season"].apply(mean_season)

    feature_cols = [
        "region_enc",
        "type_enc",
        "cost_enc",
        "dur_enc",
        "season_enc",
    ]

    X = enc[feature_cols].to_numpy(dtype=float)
    return enc, X


# -------------------------------------------------------------------
# Prepare training data
# -------------------------------------------------------------------

def prepare_training_data(
    activities_df: pd.DataFrame,
    feedback_df: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Merge activities with user feedback.
    Expected feedback columns:
        - activity_name
        - stars

    Returns:
        merged_df, X, y
    """
    if activities_df.empty or feedback_df.empty:
        return pd.DataFrame(), np.array([]), np.array([])

    required_feedback_cols = {"activity_name", "stars"}
    if not required_feedback_cols.issubset(feedback_df.columns):
        raise ValueError("feedback_df must contain columns: activity_name, stars")

    merged = feedback_df.merge(
        activities_df,
        left_on="activity_name",
        right_on="name",
        how="inner",
    )

    # Keep only valid ratings from 1 to 5
    merged = merged[merged["stars"].isin([1, 2, 3, 4, 5])].copy()

    if merged.empty:
        return pd.DataFrame(), np.array([]), np.array([])

    merged["stars"] = merged["stars"].astype(int)

    enc, X = encode_activity_features(merged)
    y = enc["stars"].to_numpy(dtype=int)

    return enc, X, y


# -------------------------------------------------------------------
# Train model
# -------------------------------------------------------------------

def train_rating_model(
    activities_df: pd.DataFrame,
    feedback_df: pd.DataFrame,
    n_neighbors: int = 5,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Optional[dict]:
    """
    Train a simple supervised classifier that predicts 1-5 stars.

    Returns a dict with:
        - model
        - scaler
        - accuracy
        - report
        - n_samples

    Returns None if there is not enough data.
    """
    merged, X, y = prepare_training_data(activities_df, feedback_df)

    if len(y) < 5:
        # Too little data for a meaningful supervised model
        return None

    # Split data into train and test
    # Stratify only if possible
    unique_classes, class_counts = np.unique(y, return_counts=True)
    can_stratify = np.all(class_counts >= 2)

    if can_stratify:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state
        )

    # Scale features
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # KNN classifier
    model = KNeighborsClassifier(
        n_neighbors=min(n_neighbors, len(X_train_scaled)),
        weights="distance"
    )
    model.fit(X_train_scaled, y_train)

    # Evaluation
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)

    report = classification_report(
        y_test,
        y_pred,
        labels=[1, 2, 3, 4, 5],
        zero_division=0
    )

    return {
        "model": model,
        "scaler": scaler,
        "accuracy": accuracy,
        "report": report,
        "n_samples": len(y),
    }


# -------------------------------------------------------------------
# Predict ratings
# -------------------------------------------------------------------

def predict_activity_ratings(
    model_bundle: dict,
    activities_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add predicted_stars to each activity.
    """
    if activities_df.empty:
        return activities_df.copy()

    enc, X = encode_activity_features(activities_df)

    scaler = model_bundle["scaler"]
    model = model_bundle["model"]

    X_scaled = scaler.transform(X)
    predicted_stars = model.predict(X_scaled)

    result = activities_df.copy()
    result["predicted_stars"] = predicted_stars.astype(int)

    # Optional confidence score if available
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_scaled)
        result["prediction_confidence"] = probabilities.max(axis=1)

    return result


# -------------------------------------------------------------------
# Main integration helper
# -------------------------------------------------------------------

def add_ml_predictions_to_suggestions(
    suggestions_df: pd.DataFrame,
    activities_df: pd.DataFrame,
    feedback_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Train the rating model on all feedback data and add predicted stars
    to the already recommended suggestions.
    """
    if suggestions_df.empty:
        return suggestions_df.copy()

    model_bundle = train_rating_model(activities_df, feedback_df)

    # If not enough feedback yet, just return suggestions unchanged
    if model_bundle is None:
        result = suggestions_df.copy()
        result["predicted_stars"] = 3
        return result

    result = predict_activity_ratings(model_bundle, suggestions_df)

    # Sort: higher predicted stars first, then smaller distance first if available
    if "similarity_distance" in result.columns:
        result = result.sort_values(
            by=["predicted_stars", "similarity_distance"],
            ascending=[False, True]
        )
    else:
        result = result.sort_values(
            by="predicted_stars",
            ascending=False
        )

    return result.reset_index(drop=True)
