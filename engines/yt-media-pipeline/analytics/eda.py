"""EDA reports and visualization.

Merges the two report suites from the legacy codebases:
  - subclass_report.py (missing values counting -1 AND NaN, correlation,
    regression), and
  - class_reports.py (descriptive stats, value counts, outlier detection
    via IQR/z-score, time-series resampling, top-N, playlist distribution,
    channel activity, completeness).
Plus the DataVisualizer from class_data_visualizer.py.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")  # headless-friendly (CLI / Docker)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402

from analytics.statistics import iqr_outliers, zscore_outliers  # noqa: E402

sns.set_theme(style="darkgrid", palette="muted")

logger = logging.getLogger(__name__)


class Reports:
    """Report generation over a DataFrame (one table of the political schema)."""

    def __init__(self, table: pd.DataFrame, related_channel_id: Optional[int] = None):
        self.related_channel_id = related_channel_id
        if related_channel_id is not None and "related_channel_id" in table.columns:
            self.table = table[table["related_channel_id"] == related_channel_id]
        else:
            self.table = table

    # ------------------------------------------------------------------ #
    # Ported from subclass_report.py
    # ------------------------------------------------------------------ #

    def missing_values_report(self, plots: bool = False,
                              save_path: Optional[str] = None) -> dict:
        """Missing-value stats; both NaN and -1 count as missing (engine
        convention for unavailable comments/likes)."""
        missing_values_count = self.table.isnull().sum() + (self.table == -1).sum()
        total_cells = int(np.prod(self.table.shape))
        total_missing = int(missing_values_count.sum())
        percent_missing = (total_missing / total_cells * 100) if total_cells else 0.0
        column_missing_percent = (
            missing_values_count / self.table.shape[0] * 100
            if self.table.shape[0] else missing_values_count * 0
        )

        report = {
            "missing_values_per_column": missing_values_count,
            "total_missing_values": total_missing,
            "percent_missing_data": percent_missing,
            "percent_missing_per_column": column_missing_percent,
        }

        if plots:
            plt.figure(figsize=(10, 6))
            sns.heatmap(self.table.isnull(), cbar=False,
                        cmap="coolwarm", yticklabels=False)
            plt.title("Missing Data Heatmap")
            plt.tight_layout()
            self._save_or_show(save_path)
        return report

    def correlation_report(self, column1: str, column2: str,
                           plots: bool = False,
                           save_path: Optional[str] = None) -> dict:
        """Pearson correlation between two columns."""
        if column1 not in self.table.columns or column2 not in self.table.columns:
            return {"error": f"Columns {column1} or {column2} do not exist."}
        if self.table[column1].dropna().empty or self.table[column2].dropna().empty:
            return {"error": f"Columns {column1} or {column2} are empty."}

        correlation = self.table[[column1, column2]].corr().loc[column1, column2]
        report = {"correlation": correlation}

        if plots:
            sns.barplot(x=[f"{column1} vs {column2}"], y=[correlation])
            plt.ylabel("Correlation Coefficient")
            plt.title("Pearson Correlation")
            plt.grid(True)
            self._save_or_show(save_path)
        return report

    def regression_report(self, x_column: str, y_column: str,
                          plots: bool = False,
                          save_path: Optional[str] = None) -> dict:
        """Linear regression (R-squared and residuals)."""
        if x_column not in self.table.columns or y_column not in self.table.columns:
            return {"error": f"Columns {x_column} or {y_column} do not exist."}

        clean = self.table[[x_column, y_column]].apply(
            pd.to_numeric, errors="coerce").dropna()
        if clean.empty:
            return {"error": f"Columns {x_column} or {y_column} are empty."}

        X = clean[[x_column]]
        y = clean[y_column]

        model = LinearRegression()
        model.fit(X, y)
        r_squared = model.score(X, y)
        predictions = model.predict(X)
        residuals = y - predictions

        report = {"r_squared": r_squared, "residuals": residuals}
        if plots:
            sns.histplot(residuals, kde=True)
            plt.xlabel("Residuals")
            plt.ylabel("Frequency")
            plt.title("Residual Analysis")
            plt.grid()
            self._save_or_show(save_path)
        return report

    # ------------------------------------------------------------------ #
    # Ported from class_reports.py
    # ------------------------------------------------------------------ #

    def descriptive_statistics_report(self,
                                      save_path: Optional[str] = None) -> pd.DataFrame:
        stats = self.table.describe()
        if save_path:
            stats.to_excel(save_path)
        return stats

    def value_counts_report(self, column: str,
                            save_path: Optional[str] = None) -> pd.Series:
        if column not in self.table.columns:
            raise ValueError(f"Column '{column}' does not exist in the dataset.")
        value_counts = self.table[column].value_counts()
        if save_path:
            value_counts.to_excel(save_path)
        return value_counts

    def outlier_detection_report(self, column: str, method: str = "IQR",
                                 threshold: float = 1.5,
                                 save_path: Optional[str] = None) -> pd.DataFrame:
        """Outliers via IQR or Z-score; returns the outlier rows."""
        if column not in self.table.columns:
            raise ValueError(f"Column '{column}' does not exist in the dataset.")
        numeric = pd.to_numeric(self.table[column], errors="coerce")

        if method == "IQR":
            mask = iqr_outliers(numeric, k=threshold)
        elif method in ("Z-score", "zscore", "Z"):
            mask = zscore_outliers(numeric, threshold=threshold)
        else:
            raise ValueError("Invalid method. Choose either 'IQR' or 'Z-score'.")

        outliers = self.table[mask.fillna(False)]
        if save_path:
            outliers.to_excel(save_path)
        return outliers

    def time_series_report(self, time_column: str, value_column: str,
                           resample_freq: str = "M",
                           save_path: Optional[str] = None) -> pd.DataFrame:
        """Resampled time series of a value column."""
        table = self.table.copy()
        table[time_column] = pd.to_datetime(table[time_column], errors="coerce")
        table[value_column] = pd.to_numeric(table[value_column], errors="coerce")
        time_series = (
            table.set_index(time_column)
            .resample(resample_freq)
            .agg({value_column: "sum"})
        )

        time_series.plot(figsize=(10, 6))
        plt.title(f"{value_column} over Time")
        plt.xlabel("Date")
        plt.ylabel(value_column)
        plt.grid(True)
        plt.tight_layout()
        self._save_or_show(save_path)
        return time_series

    def top_n_videos_report(self, n: int = 10, sort_by: str = "viewCount",
                            save_path: Optional[str] = None) -> pd.DataFrame:
        top_n = self.table.sort_values(by=sort_by, ascending=False).head(n)
        if save_path:
            top_n.to_excel(save_path)
        return top_n

    def video_playlist_distribution(self,
                                    save_path: Optional[str] = None) -> pd.DataFrame:
        """Videos-per-playlist distribution (per channel)."""
        distribution = (
            self.table.groupby(["playlist_youtube_id", "related_channel_id"])
            .size().reset_index(name="video_count")
        )
        sns.countplot(x="playlist_youtube_id", data=distribution,
                      hue="related_channel_id")
        plt.title("Video Distribution Across Playlists and Channels")
        plt.xlabel("Playlist")
        plt.ylabel("Video Count")
        plt.xticks(rotation=90)
        plt.grid(True)
        plt.tight_layout()
        self._save_or_show(save_path)
        return distribution

    def channel_activity_report(self,
                                save_path: Optional[str] = None) -> pd.DataFrame:
        """Aggregated views/likes/comments per channel."""
        activity = self.table.groupby("related_channel_id")[
            ["viewCount", "likeCount", "commentCount"]
        ].sum()
        activity.plot(kind="bar", figsize=(10, 6))
        plt.title("Channel Activity Comparison")
        plt.xlabel("Channel ID")
        plt.ylabel("Activity Count")
        plt.xticks(rotation=45)
        plt.tight_layout()
        self._save_or_show(save_path)
        return activity

    def completeness_report(self,
                            save_path: Optional[str] = None) -> pd.Series:
        """Percentage of missing data per column."""
        completeness = self.table.isnull().mean() * 100
        if save_path:
            completeness.to_excel(save_path)
        return completeness

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _save_or_show(save_path: Optional[str]) -> None:
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, bbox_inches="tight")
            logger.info("Plot saved to %s", save_path)
        plt.close()


class DataVisualizer:
    """Simple series plotting helpers (ported from class_data_visualizer.py)."""

    def plot_series_scatter_with_mean(self, series: pd.Series, title="Scatter Plot",
                                      xlabel="Index", ylabel="Value", color="blue",
                                      marker="o", mean_color="red",
                                      save_path: Optional[str] = None) -> None:
        if not isinstance(series, pd.Series):
            raise ValueError("Input must be a pandas Series.")
        plt.figure(figsize=(10, 6))
        plt.scatter(series.index, series.values, color=color, marker=marker,
                    label="Data Points")
        mean_value = series.mean()
        plt.axhline(mean_value, color=mean_color, linestyle="--", linewidth=2,
                    label=f"Mean ({mean_value:.2f})")
        plt.title(title, fontsize=14)
        plt.xlabel(xlabel, fontsize=12)
        plt.ylabel(ylabel, fontsize=12)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()
        Reports._save_or_show(save_path)

    def plot_series_bar(self, series: pd.Series, title="Bar Plot", xlabel="Index",
                        ylabel="Value", color="blue", rotation=0,
                        save_path: Optional[str] = None) -> None:
        if not isinstance(series, pd.Series):
            raise ValueError("Input must be a pandas Series.")
        plt.figure(figsize=(10, 6))
        series.plot(kind="bar", color=color, width=0.8)
        plt.title(title, fontsize=14)
        plt.xlabel(xlabel, fontsize=12)
        plt.ylabel(ylabel, fontsize=12)
        plt.xticks(rotation=rotation, fontsize=10)
        plt.grid(axis="y", linestyle="--", alpha=0.6)
        plt.tight_layout()
        Reports._save_or_show(save_path)

    def plot_series_line(self, series: pd.Series, title="Line Plot", xlabel="Index",
                         ylabel="Value", color="blue", linestyle="-", marker=None,
                         save_path: Optional[str] = None) -> None:
        if not isinstance(series, pd.Series):
            raise ValueError("Input must be a pandas Series.")
        plt.figure(figsize=(10, 6))
        plt.plot(series.index, series.values, color=color, linestyle=linestyle,
                 marker=marker, label="Data")
        plt.title(title, fontsize=14)
        plt.xlabel(xlabel, fontsize=12)
        plt.ylabel(ylabel, fontsize=12)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()
        plt.tight_layout()
        Reports._save_or_show(save_path)

    def plot_distribution(self, series: pd.Series, bins=10, kde=True,
                          title="Distribution of Likes", xlabel="Likes",
                          ylabel="Density", color="blue",
                          save_path: Optional[str] = None) -> None:
        if not isinstance(series, pd.Series):
            raise ValueError("Input must be a pandas Series.")
        plt.figure(figsize=(10, 6))
        sns.histplot(series, bins=bins, kde=kde, color=color,
                     edgecolor="black", alpha=0.7)
        plt.title(title, fontsize=14)
        plt.xlabel(xlabel, fontsize=12)
        plt.ylabel(ylabel, fontsize=12)
        plt.tight_layout()
        Reports._save_or_show(save_path)


def run_full_eda(db_path: str | Path, out_dir: str | Path) -> dict:
    """Run the standard report suite over a collected database.

    Returns a mapping of report name -> output file path.
    """
    from core.persistence import DatabaseHandler, SqliteBackend

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    handler = DatabaseHandler(SqliteBackend(db_path))
    vids = handler.get_vids()
    reports = Reports(vids)
    visualizer = DataVisualizer()

    outputs: dict = {}

    missing = reports.missing_values_report()
    outputs["missing_values"] = dict(missing["missing_values_per_column"])

    correlation = reports.correlation_report("viewCount", "likeCount")
    if "error" not in correlation:
        outputs["view_like_correlation"] = correlation["correlation"]

    regression = reports.regression_report("viewCount", "likeCount")
    if "error" not in regression:
        outputs["view_like_r_squared"] = regression["r_squared"]

    outputs["descriptive_stats"] = str(
        out_dir / "descriptive_stats.csv")
    reports.descriptive_statistics_report(
        save_path=str(out_dir / "descriptive_stats.xlsx")).to_csv(
        outputs["descriptive_stats"])

    outputs["top10_by_views"] = str(out_dir / "top10_by_views.csv")
    reports.top_n_videos_report(
        n=10, sort_by="viewCount",
        save_path=str(out_dir / "top10_by_views.xlsx")).to_csv(
        outputs["top10_by_views"])

    outputs["outliers_likes"] = str(out_dir / "outliers_likes.csv")
    reports.outlier_detection_report("likeCount", method="IQR").to_csv(
        outputs["outliers_likes"])

    outputs["channel_activity"] = str(out_dir / "channel_activity.csv")
    reports.channel_activity_report(
        save_path=str(out_dir / "channel_activity.png")).to_csv(
        outputs["channel_activity"])

    outputs["completeness"] = str(out_dir / "completeness.csv")
    reports.completeness_report().to_csv(outputs["completeness"])

    if pd.to_numeric(vids["likeCount"], errors="coerce").notna().any():
        outputs["likes_distribution"] = str(out_dir / "likes_distribution.png")
        visualizer.plot_distribution(
            pd.to_numeric(vids["likeCount"], errors="coerce").dropna(),
            title="Distribution of Likes", xlabel="Likes",
            save_path=outputs["likes_distribution"])

    handler.close()
    logger.info("EDA complete; %d outputs written to %s", len(outputs), out_dir)
    return outputs
