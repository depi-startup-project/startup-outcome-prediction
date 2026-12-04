"""
Phase 6 Scoring Module — Startup Outcome Prediction (`Operating_Status`).

Loads the frozen calibrated Phase 4 pipeline (`models/best_model_operating_status.joblib`)
and the Phase 5 operational thresholds (`reports/phase5_evaluation_results.json`) to score
single startups or batches using exact Phase 3 T0 feature columns.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED, MODELS, ROOT

REPORTS_DIR = ROOT / "reports"
CLASSES = ["Operating", "Acquired", "Closed"]


class StartupScorer:
    """Inference wrapper around the frozen Phase 4 calibrated pipeline."""

    def __init__(
        self,
        model_path: Path | None = None,
        phase4_path: Path | None = None,
        phase5_path: Path | None = None,
    ) -> None:
        self.model_path = model_path or (MODELS / "best_model_operating_status.joblib")
        self.phase4_path = phase4_path or (REPORTS_DIR / "phase4_results.json")
        self.phase5_path = phase5_path or (REPORTS_DIR / "phase5_evaluation_results.json")

        self.model = joblib.load(self.model_path)
        with open(self.phase4_path, "r", encoding="utf-8") as f:
            self.p4_meta = json.load(f)

        self.feature_cols: list[str] = self.p4_meta["feature_cols"]
        self.num_cols: list[str] = self.p4_meta["num_cols"]
        self.cat_cols: list[str] = self.p4_meta["cat_cols"]
        self.classes: list[str] = self.p4_meta.get("classes", CLASSES)

        # Load Phase 5 operational thresholds if available, else safe defaults
        if self.phase5_path.exists():
            with open(self.phase5_path, "r", encoding="utf-8") as f:
                p5 = json.load(f)
            thr = p5.get("recommended_thresholds", {})
            self.reject_thresh = float(thr.get("reject_p_closed_gte", 0.16))
            self.fast_track_thresh = float(thr.get("fast_track_p_acquired_gte", 0.22))
        else:
            self.reject_thresh = 0.16
            self.fast_track_thresh = 0.22

    def _prepare_frame(self, data: dict[str, Any] | pd.DataFrame) -> pd.DataFrame:
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        else:
            df = data.copy()

        # Ensure all 64 Phase 3 columns exist (missing ones become NaN -> handled by pipeline imputer)
        for col in self.feature_cols:
            if col not in df.columns:
                df[col] = np.nan

        df = df[self.feature_cols].copy()
        for col in self.num_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in self.cat_cols:
            df[col] = df[col].astype("object")
        return df

    def decide_tier(self, p_acquired: float, p_closed: float) -> str:
        if p_closed >= self.reject_thresh:
            return "Reject / Deprioritize"
        if p_acquired >= self.fast_track_thresh:
            return "Fast-Track"
        return "Standard Review"

    def score_startup(self, row: dict[str, Any]) -> dict[str, Any]:
        """Score a single startup dictionary and return calibrated probabilities & triage tier."""
        X = self._prepare_frame(row)
        probs = self.model.predict_proba(X)[0]
        prob_map = {cls: float(probs[i]) for i, cls in enumerate(self.classes)}
        pred_cls = self.classes[int(np.argmax(probs))]
        decision = self.decide_tier(prob_map["Acquired"], prob_map["Closed"])

        return {
            "probabilities": prob_map,
            "predicted_class": pred_cls,
            "decision": decision,
            "thresholds_used": {
                "reject_p_closed_gte": self.reject_thresh,
                "fast_track_p_acquired_gte": self.fast_track_thresh,
            },
            "model_info": {
                "base_model": self.p4_meta.get("winner_base_model"),
                "calibration": self.p4_meta.get("calibration_method"),
                "train_years": self.p4_meta.get("train_years"),
            },
        }

    def score_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score a DataFrame of startups and return probabilities + triage decisions."""
        X = self._prepare_frame(df)
        probs = self.model.predict_proba(X)
        out = pd.DataFrame(index=df.index)
        if "id" in df.columns:
            out["id"] = df["id"].values
        for i, cls in enumerate(self.classes):
            out[f"P_{cls}"] = probs[:, i]
        out["Predicted_Class"] = [self.classes[int(i)] for i in np.argmax(probs, axis=1)]
        out["Decision"] = [
            self.decide_tier(float(probs[r, 1]), float(probs[r, 2]))
            for r in range(len(probs))
        ]
        return out


def get_feature_defaults() -> dict[str, Any]:
    """Compute realistic baseline defaults (median/mode) from the Phase 3 processed table."""
    parquet_path = DATA_PROCESSED / "startup_features_t0.parquet"
    if not parquet_path.exists():
        return {}
    df = pd.read_parquet(parquet_path)
    meta = {"id", "first_round_at", "Operating_Status"}
    defaults: dict[str, Any] = {}
    for col in df.columns:
        if col in meta:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            val = df[col].median()
            defaults[col] = float(val) if pd.notna(val) else 0.0
        else:
            mode = df[col].dropna().mode()
            defaults[col] = str(mode.iloc[0]) if len(mode) else "other"
    return defaults


def score_startup(row: dict[str, Any]) -> dict[str, Any]:
    """Convenience top-level function for one-off scoring."""
    return StartupScorer().score_startup(row)
