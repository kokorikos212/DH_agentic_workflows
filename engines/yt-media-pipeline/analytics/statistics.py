"""Statistical utilities: Bayesian engagement modeling and poll merging.

The BayesianUpdater is ported from the legacy Poisson sequential updater over
like counts; PollMerger materializes the polls↔elections merge from
`merge_polls_elections.ipynb` using the mappings in data/party_mappings.py.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from data.party_mappings import CANONICAL_PARTIES, ELECTION_PARTY_MAP, POLL_PARTY_MAP


class BayesianUpdater:
    """Poisson-model Bayesian updater for sequential engagement observations.

    The prior parameter (lambda) is the running mean of observed like counts;
    updating extends the observation pool and recomputes the mean.
    """

    def __init__(self, like_counts: list[float]):
        if not like_counts:
            raise ValueError("Like counts list cannot be empty.")
        self.observations = list(like_counts)
        self.prior_lambda = float(np.mean(like_counts))

    def update(self, new_likes: list[float]) -> float:
        """Absorb new observations and return the updated lambda."""
        if not new_likes:
            raise ValueError("New likes list cannot be empty.")
        self.observations.extend(new_likes)
        self.prior_lambda = float(np.mean(self.observations))
        return self.prior_lambda

    def get_posterior_distribution(self):
        """Return the posterior Poisson distribution (scipy.stats)."""
        from scipy.stats import poisson  # lazy import

        return poisson(mu=self.prior_lambda)

    def posterior_mean(self) -> float:
        """Current posterior mean (lambda)."""
        return self.prior_lambda

    def bayes_engagement_score(self) -> float:
        """Posterior engagement mean — the value exported to reports."""
        return self.posterior_mean()

    def __repr__(self) -> str:
        return (f"BayesianUpdater(lambda={self.prior_lambda:.2f}, "
                f"n_observations={len(self.observations)})")


def engagement_from_vids(db_handler, channel: Optional[int] = None) -> BayesianUpdater:
    """Build a BayesianUpdater from the Vids.likeCount column.

    Values of -1 (the engine's 'not available' convention) and NaN are
    dropped before fitting.
    """
    like_df = db_handler.execute_query("SELECT likeCount FROM Vids")
    likes = pd.to_numeric(like_df["likeCount"], errors="coerce")
    likes = likes[(likes.notna()) & (likes >= 0)]
    if likes.empty:
        raise ValueError("No usable like counts found in Vids table.")
    return BayesianUpdater(likes.astype(float).tolist())


def zscore_outliers(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """Boolean mask of z-score outliers (|z| > threshold)."""
    from scipy.stats import zscore  # lazy import

    numeric = pd.to_numeric(series, errors="coerce")
    return abs(zscore(numeric, nan_policy="omit")) > threshold


def iqr_outliers(series: pd.Series, k: float = 1.5) -> pd.Series:
    """Boolean mask of IQR outliers (outside Q1 - k*IQR .. Q3 + k*IQR)."""
    numeric = pd.to_numeric(series, errors="coerce")
    q1, q3 = numeric.quantile(0.25), numeric.quantile(0.75)
    iqr = q3 - q1
    return (numeric < q1 - k * iqr) | (numeric > q3 + k * iqr)


class PollMerger:
    """Normalizes and merges Greek polls and election results datasets."""

    def __init__(self, polls_path: str | Path, elections_path: str | Path):
        self.logger = logging.getLogger(__name__)
        self.polls = pd.read_csv(polls_path)
        self.elections = pd.read_csv(elections_path)

    def normalize_polls(self) -> pd.DataFrame:
        """Map party names to canonical forms and keep only known parties."""
        polls = self.polls.copy()
        if "Party" not in polls.columns:
            raise ValueError("Polls dataset missing 'Party' column.")
        polls["Party"] = polls["Party"].replace(POLL_PARTY_MAP)
        return polls[polls["Party"].isin(CANONICAL_PARTIES)].reset_index(drop=True)

    def normalize_elections(self) -> pd.DataFrame:
        """Map election party names to the same canonical vocabulary."""
        elections = self.elections.copy()
        name_col = "Party Name" if "Party Name" in elections.columns else "Party"
        elections[name_col] = elections[name_col].str.strip()
        elections[name_col] = elections[name_col].replace(ELECTION_PARTY_MAP)
        return elections[elections[name_col].isin(CANONICAL_PARTIES)].reset_index(
            drop=True
        )

    def merge(self) -> pd.DataFrame:
        """Merge normalized polls and elections on the canonical party name.

        Election dates are expanded to the full election year (Jan 1 – Dec 31)
        so poll fieldwork windows overlap them.
        """
        polls = self.normalize_polls()
        elections = self.normalize_elections()

        if "Fieldwork Start" not in polls.columns or "Fieldwork End" not in polls.columns:
            self.logger.warning("Polls dataset lacks fieldwork date columns; "
                                "merging on party name only.")
            return polls.merge(
                elections, left_on="Party", right_on="Party Name", how="inner"
            )

        polls["Fieldwork Start"] = pd.to_datetime(
            polls["Fieldwork Start"], errors="coerce")
        polls["Fieldwork End"] = pd.to_datetime(
            polls["Fieldwork End"], errors="coerce")

        year_col = "Year" if "Year" in elections.columns else "Date"
        elections[year_col] = pd.to_datetime(
            elections[year_col].astype(str) + "-01", errors="coerce")
        elections["election_start"] = elections[year_col].map(
            lambda dt: pd.Timestamp(dt.year, 1, 1))
        elections["election_end"] = elections[year_col].map(
            lambda dt: pd.Timestamp(dt.year, 12, 31))

        # Merge on party, keep rows whose fieldwork window overlaps the
        # election year.
        merged = polls.merge(
            elections, left_on="Party", right_on="Party Name", how="inner"
        )
        merged = merged[
            (merged["Fieldwork Start"] <= merged["election_end"])
            & (merged["Fieldwork End"] >= merged["election_start"])
        ]
        merged = merged.drop(columns=["Party Name"], errors="ignore")
        self.logger.info("Merged %d poll rows with election data.", len(merged))
        return merged.reset_index(drop=True)
