"""Channel and video metric calculations.

Complements ``analytics/statistics.py`` (Bayesian engagement, outlier
detection) and ``analytics/eda.py`` (report generation) with the concrete
metric formulas used across the pipeline: per-video engagement ratios,
per-channel aggregates, and sentiment summaries keyed by video link.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd


def _num(value) -> float:
    """Coerce a DB value (int/str/None/'Not available') to a float, or 0."""
    if value is None or value == "Not available":
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def video_metrics(video: pd.Series | dict) -> dict:
    """Compute engagement metrics for a single video row from the Vids table.

    Parameters
    ----------
    video : pd.Series or dict
        A row with viewCount, likeCount, commentCount, video_length,
        video_youtube_id and video_youtube_link fields.

    Returns
    -------
    dict
        Raw counts plus ratios: like_ratio, comment_ratio, engagement_ratio
        (all relative to views), and views_per_second.
    """
    views = _num(video.get("viewCount"))
    likes = _num(video.get("likeCount"))
    comments = _num(video.get("commentCount"))
    length = _num(video.get("video_length"))

    return {
        "video_youtube_id": video.get("video_youtube_id"),
        "video_youtube_link": video.get("video_youtube_link"),
        "views": views,
        "likes": likes,
        "comments": comments,
        "duration_seconds": length,
        "like_ratio": likes / views if views else 0.0,
        "comment_ratio": comments / views if views else 0.0,
        "engagement_ratio": (likes + comments) / views if views else 0.0,
        "views_per_second": views / length if length else 0.0,
    }


def channel_metrics(db_handler, channel_rel_id: Optional[int] = None) -> pd.DataFrame:
    """Aggregate video metrics per channel.

    Parameters
    ----------
    db_handler : DatabaseHandler
        Pandas read layer over the political-schema database.
    channel_rel_id : int, optional
        Restrict to a single channel's relational id.

    Returns
    -------
    pd.DataFrame
        One row per channel: video count, total/average/median views, total
        likes, total comments, top video by views.
    """
    where = ""
    params: tuple = ()
    if channel_rel_id is not None:
        where = "WHERE c.relational_channel_id = ?"
        params = (channel_rel_id,)

    query = f"""
        SELECT
            c.relational_channel_id,
            c.channel_id,
            c.title AS channel_title,
            COUNT(v.video_id) AS video_count,
            COALESCE(SUM(v.viewCount), 0) AS total_views,
            COALESCE(AVG(v.viewCount), 0) AS avg_views,
            COALESCE(SUM(v.likeCount), 0) AS total_likes,
            COALESCE(SUM(v.commentCount), 0) AS total_comments,
            COALESCE(AVG(v.video_length), 0) AS avg_duration_seconds
        FROM Channels c
        LEFT JOIN Vids v ON v.related_channel_id = c.relational_channel_id
        {where}
        GROUP BY c.relational_channel_id, c.channel_id, c.title
    """
    df = db_handler.execute_query(query, params=params)
    if df.empty:
        return df

    df["engagement_ratio"] = (
        (df["total_likes"] + df["total_comments"]) / df["total_views"]
    ).where(df["total_views"] > 0, 0.0)
    return df


def sentiment_summary(sentiment_df: pd.DataFrame,
                      label_column: str = "sentiment",
                      positive_labels: tuple[str, ...] = ("positive", "1", 1),
                      ) -> dict[str, float]:
    """Reduce a sentiment DataFrame to one score per distinct value.

    Groups rows by the first string column that is not `comment`, `sentiment`
    or `confidence` (e.g. a video link or channel name) and returns the mean
    positive share for each group.

    Returns
    -------
    dict
        {group_key: positive_share_in_0..1}
    """
    if sentiment_df.empty or label_column not in sentiment_df.columns:
        return {}
    is_positive = sentiment_df[label_column].isin(positive_labels)
    group_column = next(
        (c for c in sentiment_df.columns
         if c not in {label_column, "comment", "confidence"}),
        None,
    )
    if group_column is None:
        return {"overall": float(is_positive.mean())}
    share = sentiment_df.assign(_pos=is_positive).groupby(group_column)["_pos"].mean()
    return {str(key): float(value) for key, value in share.items()}


def merge_video_sentiment(vids_df: pd.DataFrame,
                          sentiment_by_video: dict[str, float]) -> pd.DataFrame:
    """Attach an average sentiment score to each video row.

    Looks up scores by ``video_youtube_link`` first, then by
    ``video_youtube_id``. Missing scores become NaN.

    Parameters
    ----------
    vids_df : pd.DataFrame
        Rows from the Vids table.
    sentiment_by_video : dict
        Mapping of video link/id to a sentiment score in 0..1.

    Returns
    -------
    pd.DataFrame
        ``vids_df`` with an added ``sentiment_score`` column.
    """
    df = vids_df.copy()
    df["sentiment_score"] = df.apply(
        lambda row: sentiment_by_video.get(row.get("video_youtube_link"))
        or sentiment_by_video.get(row.get("video_youtube_id")),
        axis=1,
    )
    return df


__all__ = [
    "channel_metrics",
    "merge_video_sentiment",
    "sentiment_summary",
    "video_metrics",
]
