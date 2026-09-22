"""Unified YouTube Data API engine.

Merges the requests-based API client (originally from the YouTube-Politics
Engine, hardened in the channel-data-downloader fork) with structured
checkpointing for graceful quota recovery. No import-time side effects and no
hardcoded keys: the API key comes exclusively from configuration.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Optional

import isodate
import requests

from core.utils import get_youtube_video_link


class QuotaExceededError(RuntimeError):
    """Raised when the YouTube Data API reports quota exhaustion (403)."""


class CheckpointManager:
    """Reads/writes the crawl checkpoint file.

    Schema (backward-compatible superset of the legacy checkpoint.json):
        {
          "last_channel_id": str,
          "last_video_id": str,
          "video_ids_list": [str],
          "channel_index": int,
          "reason": "quotaExceeded | error | interrupted",
          "timestamp": ISO-8601
        }
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.logger = logging.getLogger(__name__)

    def load(self) -> Optional[dict]:
        """Load the checkpoint state, or None if absent/corrupt."""
        if not self.path.exists():
            return None
        try:
            with open(self.path, encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            self.logger.warning("Could not read checkpoint %s: %s", self.path, e)
            return None

    def save(self, state: dict) -> None:
        """Persist checkpoint state with a timestamp."""
        state = dict(state)
        state.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        self.logger.info("Checkpoint saved to %s (reason=%s)",
                         self.path, state.get("reason"))

    def update(self, **fields) -> None:
        """Merge fields into the current state and save."""
        state = self.load() or {}
        state.update(fields)
        self.save(state)

    def clear(self) -> None:
        """Delete the checkpoint file."""
        if self.path.exists():
            self.path.unlink()
            self.logger.info("Checkpoint cleared: %s", self.path)


class YouTubeAPIClient:
    """Client for the YouTube Data API v3 (channels, playlists, videos, comments)."""

    def __init__(self, api_key, base_url="https://www.googleapis.com/youtube/v3",
                 db_manager=None, timeout: int = 30,
                 min_request_interval: float = 1.0, max_retries: int = 3):
        """
        Parameters
        ----------
        api_key : str
            The API key for authenticating with the YouTube API.
        base_url : str, optional
            The base URL for the YouTube API (default is the v3 API).
        db_manager : Database, optional
            A Database instance reference.
        timeout : int, optional
            Request timeout in seconds.
        min_request_interval : float, optional
            Minimum seconds between consecutive API requests (quota safety).
        max_retries : int, optional
            Retry attempts for transient failures (429 / 5xx / network).
        """
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout
        self.min_request_interval = min_request_interval
        self.max_retries = max_retries
        self._last_request_at = 0.0
        self.logger = logging.getLogger(__name__)

    def _throttle(self) -> None:
        """Enforce the minimum interval between API requests."""
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < self.min_request_interval:
            time.sleep(self.min_request_interval - elapsed)

    def make_api_call(self, url, logger, action_description, params=None):
        """Make an API call with consistent logging, rate limiting, and retry.

        Retries transient failures (429, 5xx, network errors) with exponential
        backoff. Quota exhaustion (403) is never retried — callers use it to
        trigger checkpointing.

        Returns
        -------
        tuple
            (data_dict, status_code) where status_code is None on success,
            or an HTTP status code on error.
        """
        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            try:
                self._last_request_at = time.monotonic()
                response = requests.get(url, params=params, timeout=self.timeout)
                response.raise_for_status()
                logger.info("Successfully completed API call for: %s",
                            action_description)
                return response.json(), None

            except requests.exceptions.HTTPError as http_err:
                status_code = (http_err.response.status_code
                               if http_err.response is not None else 500)
                if status_code == 403:
                    response_text = (http_err.response.text
                                     if http_err.response is not None else "")
                    if "quotaExceeded" in response_text:
                        logger.warning("Quota exceeded during: %s",
                                       action_description)
                    else:
                        logger.info("HTTP 403 during %s (likely disabled comments).",
                                    action_description)
                    return None, 403
                if status_code in (429, 500, 502, 503) and attempt < self.max_retries:
                    backoff = 2 ** attempt
                    logger.warning(
                        "HTTP %s during %s; retrying in %ds (attempt %d/%d)",
                        status_code, action_description, backoff,
                        attempt, self.max_retries)
                    time.sleep(backoff)
                    continue
                logger.error("HTTP %s during %s: %s",
                             status_code, action_description, http_err)
                return None, status_code

            except requests.exceptions.RequestException as e:
                if attempt < self.max_retries:
                    backoff = 2 ** attempt
                    logger.warning(
                        "Network error during %s: %s; retrying in %ds "
                        "(attempt %d/%d)",
                        action_description, e, backoff,
                        attempt, self.max_retries)
                    time.sleep(backoff)
                    continue
                logger.error("Network error during %s: %s",
                             action_description, e, exc_info=True)
                return None, 500

        return None, 500

    def get_channel_info(self, channel_id):
        """Retrieve basic channel details and statistics.

        Returns a dict with channelId, title, description, published_at,
        video_count, subscribers_count, view_count — or None on error.
        """
        logger = logging.getLogger(__name__)
        url = (f"{self.base_url}/channels?part=snippet,contentDetails,statistics"
               f"&id={channel_id}&key={self.api_key}")
        logger.info("Fetching channel information for channel_id: %s", channel_id)

        data, _ = self.make_api_call(url, logger, "Fetching channel information")
        if data is None:
            logger.warning("API call failed or quota exceeded. Returning None.")
            return None

        if not data.get("items"):
            logger.warning("Channel not found or invalid ID for channel_id: %s",
                           channel_id)
            return None

        channel_info = data["items"][0]
        try:
            title = channel_info["snippet"]["title"]
            description = channel_info["snippet"]["description"]
            published_at = channel_info["snippet"]["publishedAt"]
            statistics = channel_info.get("statistics", {})
            logger.info("Successfully retrieved channel information for %s", title)
            return {
                "channelId": channel_id,
                "title": title,
                "description": description,
                "published_at": published_at,
                "video_count": statistics.get("videoCount", -1),
                "subscribers_count": statistics.get("subscriberCount", -1),
                "view_count": statistics.get("viewCount", -1),
            }
        except KeyError as e:
            logger.error("KeyError: Missing expected field in channel_info: %s",
                         e, exc_info=True)
            return None
        except Exception as e:  # noqa: BLE001 — defensive parsing of API payload
            logger.error("Unexpected error while processing channel information: %s",
                         e, exc_info=True)
            return None

    def get_playlist_video_count(self, playlist_id):
        """Fetch the number of videos in a playlist; 0 on error."""
        logger = logging.getLogger(__name__)
        url = (f"{self.base_url}/playlists?part=contentDetails"
               f"&id={playlist_id}&key={self.api_key}")
        data, _ = self.make_api_call(url, logger, "Fetching playlist video count")
        if data is None or not data.get("items"):
            logger.warning("Failed to retrieve video count for playlist_id: %s",
                           playlist_id)
            return 0
        video_count = data["items"][0]["contentDetails"]["itemCount"]
        logger.info("Video count for playlist %s: %d", playlist_id, video_count)
        return video_count

    def get_video_ids_from_playlist(self, playlist_id):
        """Retrieve all video IDs contained in a YouTube playlist."""
        logger = logging.getLogger(__name__)
        url = f"{self.base_url}/playlistItems"
        video_ids = []
        next_page_token = None

        while True:
            params = {
                "part": "snippet",
                "playlistId": playlist_id,
                "maxResults": 50,
                "key": self.api_key,
            }
            if next_page_token:
                params["pageToken"] = next_page_token

            data, status = self.make_api_call(
                url, logger, "Fetch playlist items", params=params)
            if data is None:
                logger.error("Failed to retrieve playlist items for '%s': status=%s",
                             playlist_id, status)
                break

            for item in data.get("items", []):
                try:
                    video_id = item["snippet"]["resourceId"].get("videoId")
                    if video_id:
                        video_ids.append(video_id)
                except KeyError:
                    logger.warning("Unexpected item structure in playlist response.")

            next_page_token = data.get("nextPageToken")
            if not next_page_token:
                break

        logger.info("Retrieved %d video IDs from playlist '%s'",
                    len(video_ids), playlist_id)
        return video_ids

    def get_all_video_ids_from_channel(self, channel_id):
        """Retrieve all video IDs uploaded to a channel (via the search endpoint).

        Returns
        -------
        tuple
            (video_ids, status) — status is None on success, 403 on quota.
        """
        video_ids = []
        next_page_token = None
        status = None
        self.logger.info("Starting to retrieve video IDs for channel ID: %s",
                         channel_id)

        while True:
            params = {
                "part": "id",
                "channelId": channel_id,
                "maxResults": 50,
                "type": "video",
                "key": self.api_key,
            }
            if next_page_token:
                params["pageToken"] = next_page_token

            data, status = self.make_api_call(
                f"{self.base_url}/search", self.logger,
                "Retrieve video IDs", params=params)

            if data is None:
                if status == 403:
                    return None, 403
                self.logger.warning("Failed to retrieve video IDs page: status=%s",
                                    status)
                break

            for item in data.get("items", []):
                if item["id"]["kind"] == "youtube#video":
                    video_ids.append(item["id"]["videoId"])

            next_page_token = data.get("nextPageToken")
            if not next_page_token:
                break

        return video_ids, status

    def get_channel_videos(self, channel_id, max_videos: int = 0):
        """Retrieve full stats for a channel's videos.

        Wires the legacy 'Get Channel Videos' capability (formerly a GUI
        feature) directly into the engine.

        Parameters
        ----------
        channel_id : str
            The YouTube channel ID.
        max_videos : int, optional
            Cap on the number of videos to fetch (0 = unlimited).

        Returns
        -------
        list of dict
            Video-stats dictionaries; individual failures are skipped.
        """
        video_ids, status = self.get_all_video_ids_from_channel(channel_id)
        if status == 403:
            raise QuotaExceededError(
                f"Quota exceeded while listing videos for channel {channel_id}")
        if not video_ids:
            self.logger.warning("No video IDs found for channel %s", channel_id)
            return []

        if max_videos and max_videos > 0:
            video_ids = video_ids[:max_videos]

        videos = []
        for video_id in video_ids:
            stats = self.get_video_stats(video_id)
            if isinstance(stats, dict) and "error" not in stats:
                videos.append(stats)
            else:
                self.logger.warning("Skipping video %s: %s", video_id, stats)
        return videos

    def extract_channel_data(self, channel_id, playlist_extractor=None):
        """Extract channel details, playlists, and uploaded video IDs."""
        channel_info = self.get_channel_info(channel_id)
        if channel_info is None:
            return None

        playlists = None
        if playlist_extractor:
            playlists = playlist_extractor.get_channel_playlists(channel_id)

        video_ids, _ = self.get_all_video_ids_from_channel(channel_id)

        return {
            "channel_info": channel_info,
            "playlist": playlists,
            "video_ids": video_ids,
        }

    def get_video_stats(self, video_id):
        """Fetch statistics, duration and publish date for a video ID."""
        params = {
            "part": "statistics,snippet,contentDetails",
            "id": video_id,
            "key": self.api_key,
        }
        stats_data, status = self.make_api_call(
            f"{self.base_url}/videos", self.logger,
            "Fetch video stats", params=params)
        if status == 403:
            self.logger.warning("Quota exceeded while fetching video stats for %s",
                                video_id)
            return {"error": "quota_exceeded"}

        if stats_data is None or not stats_data.get("items"):
            self.logger.warning("Video not found or not accessible: %s", video_id)
            return {"error": "Video not found or not accessible."}

        try:
            video_item = stats_data["items"][0]
            duration_iso = video_item["contentDetails"]["duration"]
            duration_seconds = int(isodate.parse_duration(duration_iso).total_seconds())

            return {
                "video_youtube_id": video_id,
                "title": video_item["snippet"]["title"],
                "description": video_item["snippet"]["description"],
                "publish_date": video_item["snippet"]["publishedAt"],
                "duration_seconds": duration_seconds,
                "statistics": video_item["statistics"],
            }
        except (KeyError, ValueError, AttributeError) as e:
            self.logger.error("Error parsing video stats for %s: %s", video_id, e)
            return {"error": f"Failed to parse video data: {e}"}
        except isodate.ISO8601Error as e:
            self.logger.error("Error parsing video duration for %s: %s", video_id, e)
            return {"error": f"Failed to parse duration: {e}"}

    def get_all_video_comments(self, video_id):
        """Fetch all top-level comments for a video, including replies."""
        self.logger.info("Fetching comments for video ID: %s", video_id)
        comments = []
        page_token = None

        while True:
            params = {
                "part": "snippet",
                "videoId": video_id,
                "pageToken": page_token,
                "maxResults": 100,
                "key": self.api_key,
            }
            response, _ = self.make_api_call(
                f"{self.base_url}/commentThreads", self.logger,
                f"Fetching top-level comments for video ID: {video_id}",
                params=params)
            if response is None:
                break

            for item in response.get("items", []):
                comment_data = item["snippet"]["topLevelComment"]["snippet"]
                comment_id = item["snippet"]["topLevelComment"]["id"]
                replies = self.get_comment_replies(comment_id)
                comments.append({
                    "text": comment_data["textDisplay"],
                    "likeCount": comment_data.get("likeCount", 0),
                    "total_replies": len(replies),
                    "replies": replies,
                })

            page_token = response.get("nextPageToken")
            if not page_token:
                break

        return comments

    def get_comment_replies(self, comment_id):
        """Fetch the replies for a specific comment."""
        self.logger.debug("Fetching replies for comment ID: %s", comment_id)
        params = {
            "part": "snippet",
            "parentId": comment_id,
            "maxResults": 100,
            "key": self.api_key,
        }
        response, _ = self.make_api_call(
            f"{self.base_url}/comments", self.logger,
            f"Fetching replies for comment ID: {comment_id}", params=params)
        if response is None:
            return []
        return [
            {"text": reply["snippet"]["textDisplay"]}
            for reply in response.get("items", [])
        ]


class YouTubePlaylist:
    """Playlist metadata and video-ID extraction via the YouTube Data API v3."""

    def __init__(self, api_key, base_url="https://www.googleapis.com/youtube/v3",
                 timeout: int = 30):
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout

    def make_api_call(self, url, logger, action_description, params=None):
        """Consistent API-call wrapper; returns (data, status)."""
        try:
            response = requests.get(url, params=params, timeout=self.timeout)
            response.raise_for_status()
            logger.info("Successfully completed API call for: %s", action_description)
            return response.json(), None

        except requests.exceptions.HTTPError as http_err:
            status_code = (http_err.response.status_code
                           if http_err.response is not None else 500)
            if status_code == 403:
                response_text = (http_err.response.text
                                 if http_err.response is not None else "")
                if "quotaExceeded" in response_text:
                    logger.warning("Quota exceeded during: %s", action_description)
                else:
                    logger.info("HTTP 403 during %s (likely disabled).",
                                action_description)
                return None, 403
            logger.error("HTTP %s during %s: %s",
                         status_code, action_description, http_err)
            return None, status_code

        except requests.exceptions.RequestException as e:
            logger.error("Network error during %s: %s",
                         action_description, e, exc_info=True)
            return None, 500

    def get_playlist_details(self, playlist_id):
        """Retrieve snippet details for a specific playlist."""
        logger = logging.getLogger(__name__)
        params = {"part": "snippet", "id": playlist_id, "key": self.api_key}
        data, _ = self.make_api_call(
            f"{self.base_url}/playlists", logger,
            "Fetch playlist details", params=params)
        if data is None or not data.get("items"):
            logger.warning("Playlist '%s' not found or not accessible.", playlist_id)
            return None
        return data["items"][0]

    def get_playlist_items(self, playlist_id):
        """Retrieve all video IDs from a playlist."""
        logger = logging.getLogger(__name__)
        video_ids = []
        page_token = None

        while True:
            params = {
                "part": "contentDetails",
                "playlistId": playlist_id,
                "maxResults": 50,
                "key": self.api_key,
            }
            if page_token:
                params["pageToken"] = page_token

            data, status = self.make_api_call(
                f"{self.base_url}/playlistItems", logger,
                "Fetch playlist items", params=params)
            if data is None:
                logger.warning("Failed to retrieve items for playlist '%s': status=%s",
                               playlist_id, status)
                break

            for item in data.get("items", []):
                video_id = item.get("contentDetails", {}).get("videoId")
                if video_id:
                    video_ids.append(video_id)

            page_token = data.get("nextPageToken")
            if not page_token:
                break

        logger.info("Retrieved %d video IDs from playlist '%s'.",
                    len(video_ids), playlist_id)
        return video_ids

    def get_channel_playlists(self, channel_id):
        """Retrieve all playlists for a channel, formatted for the DB.

        Returns a list of playlist dicts, or an int status code on
        unrecoverable error (e.g. quota exceeded).
        """
        logger = logging.getLogger(__name__)
        playlists = []
        page_token = None
        logger.info("Retrieving playlists for channel: %s", channel_id)

        while True:
            params = {
                "part": "snippet,contentDetails",
                "channelId": channel_id,
                "maxResults": 50,
                "key": self.api_key,
            }
            if page_token:
                params["pageToken"] = page_token

            data, status = self.make_api_call(
                f"{self.base_url}/playlists", logger,
                "Fetch channel playlists", params=params)

            if data is None:
                if status is not None:
                    logger.warning("Failed to retrieve playlists: status=%s", status)
                    return status
                break

            for item in data.get("items", []):
                snippet = item.get("snippet", {})
                content_details = item.get("contentDetails", {})
                playlists.append({
                    "playlist_title": snippet.get("title", "Untitled"),
                    "playlist_description": snippet.get("description", "No description"),
                    "playlist_length": content_details.get("itemCount", 0),
                    "playlist_publish_date": snippet.get("publishedAt"),
                    "channel_id": channel_id,
                    "playlist_youtube_id": item.get("id"),
                })

            logger.debug("Fetched %d playlists in current batch.",
                         len(data.get("items", [])))
            page_token = data.get("nextPageToken")
            if not page_token:
                logger.info("All playlists retrieved for channel: %s", channel_id)
                break

        return playlists


class DataSaver:
    """Persists channel, playlist, video and comment data via a Database manager."""

    def __init__(self, db_manager):
        self.db_manager = db_manager
        self.last_processed_video_id = None
        self.logger = logging.getLogger(__name__)

    def _get_current_channel_relational_id(self):
        result = self.db_manager.cursor.execute(
            "SELECT MAX(relational_channel_id) FROM Channels"
        ).fetchone()
        return result[0] if result and result[0] is not None else None

    def save_channel_info(self, channel_data):
        """Save channel information to the Channels table."""
        channel_id = channel_data.get("channelId", "Unknown ID")
        title = channel_data.get("title", "No Title")
        try:
            description = channel_data.get("description")
            published_at = channel_data.get("published_at")
            video_count = int(channel_data.get("video_count", -1) or -1)
            subscribers_count = int(channel_data.get("subscribers_count", -1) or -1)
            view_count_raw = channel_data.get("view_count")
            view_count = int(view_count_raw) if view_count_raw is not None else 0

            insert_query = """
                INSERT OR IGNORE INTO Channels (
                    channel_id, title, description, published_at,
                    video_count, subscribers_count, view_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """
            self.db_manager.cursor.execute(insert_query, (
                channel_id, title, description, published_at,
                video_count, subscribers_count, view_count,
            ))
            self.db_manager.conn.commit()
            self.logger.info("Channel '%s' data saved successfully.", title)
        except Exception as e:  # noqa: BLE001 — log-and-continue persistence layer
            self.logger.error("Error saving channel data for '%s': %s",
                              title, e, exc_info=True)

    def save_playlists_data(self, playlists):
        """Save a list of playlist dicts to the Playlists table.

        Returns the number of playlists successfully saved.
        """
        related_channel_id = self._get_current_channel_relational_id()
        successful_inserts = 0

        query = """
            INSERT OR IGNORE INTO Playlists
            (playlist_title, playlist_description, playlist_length,
             playlist_publish_date, relational_channel_id, playlist_url,
             playlist_youtube_id)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """
        for playlist in playlists:
            try:
                playlist_id = playlist.get("playlist_youtube_id", "")
                self.db_manager.cursor.execute(query, (
                    playlist.get("playlist_title"),
                    playlist.get("playlist_description"),
                    playlist.get("playlist_length"),
                    playlist.get("playlist_publish_date"),
                    related_channel_id,
                    f"https://www.youtube.com/playlist?list={playlist_id}",
                    playlist_id,
                ))
                successful_inserts += 1
            except Exception as e:  # noqa: BLE001
                self.logger.error("Failed to insert playlist '%s': %s",
                                  playlist.get("playlist_title"), e)

        self.db_manager.conn.commit()
        self.logger.info("Inserted %d playlists into the database.",
                         successful_inserts)
        return successful_inserts

    def save_video_data(self, video_stats, video_comments,
                        playlist_youtube_id="Not in playlist"):
        """Save video statistics and flattened comments to the database."""
        title = video_stats.get("title", "Unknown Title")
        video_youtube_id = video_stats.get("video_youtube_id", "")
        video_youtube_link = (get_youtube_video_link(video_youtube_id)
                              if video_youtube_id else "")
        related_channel_id = self._get_current_channel_relational_id()

        try:
            stats = video_stats.get("statistics", {})
            view_count = int(stats.get("viewCount", -1) or -1)
            like_count = int(stats.get("likeCount", -1) or -1)
            favorite_count = int(stats.get("favoriteCount", -1) or -1)
            comment_count = int(stats.get("commentCount", -1) or -1)
            video_length = video_stats.get("duration_seconds", "")
            publish_date = video_stats.get("publish_date", "")

            self.last_processed_video_id = video_youtube_id

            insert_query = """
                INSERT INTO Vids (
                    title, viewCount, video_length, likeCount, favoriteCount,
                    commentCount, publish_date, video_youtube_id,
                    video_youtube_link, related_channel_id, playlist_youtube_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
            self.db_manager.cursor.execute(insert_query, (
                title, view_count, video_length, like_count, favorite_count,
                comment_count, publish_date, video_youtube_id,
                video_youtube_link, related_channel_id, playlist_youtube_id,
            ))
            self.db_manager.conn.commit()
            self.logger.info("Video '%s' data saved successfully.", title)
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error saving video stats for '%s': %s",
                              title, e, exc_info=True)

        try:
            comments_text = "\n".join(
                f"{c['text']} ,Likes: {c['likeCount']}, "
                f"total_replies: {c['total_replies']}, replies:{len(c['replies'])}"
                for c in video_comments
            )
            comment_likes = sum(c["likeCount"] for c in video_comments)

            insert_comments_query = """
                INSERT INTO Video_comments (
                    related_channel_id, comments, video_sum_comment_likes,
                    video_youtube_link
                ) VALUES (?, ?, ?, ?)
            """
            self.db_manager.cursor.execute(insert_comments_query, (
                related_channel_id, comments_text, comment_likes,
                video_youtube_link,
            ))
            self.db_manager.conn.commit()
            self.logger.info("Comments for video '%s' saved successfully.", title)
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error saving comments for '%s': %s",
                              title, e, exc_info=True)

    def save_metadata(self, last_processed_video_id):
        """Record the last processed video ID in the metadata table."""
        self.logger.info("Saving metadata with last_video_id = %s",
                         last_processed_video_id)
        try:
            self.db_manager.cursor.execute(
                "INSERT INTO metadata (last_processed_video_id) VALUES (?)",
                (last_processed_video_id,),
            )
            self.db_manager.conn.commit()
        except Exception as e:  # noqa: BLE001
            self.logger.error("Failed to save metadata: %s", e)


class MockEngine(YouTubeAPIClient):
    """Offline engine serving canned data from a moke.json file.

    Same public surface as YouTubeAPIClient but performs no network calls,
    so the full pipeline can be exercised without spending API quota.
    """

    def __init__(self, mock_data_path: Path):
        super().__init__(api_key="mock", timeout=5)
        self.logger = logging.getLogger(__name__)
        with open(mock_data_path, encoding="utf-8") as f:
            self.mock = json.load(f)

    def get_channel_info(self, channel_id):
        for channel in self.mock.get("channels", []):
            if channel["channelId"] == channel_id:
                return {
                    "channelId": channel["channelId"],
                    "title": channel["title"],
                    "description": channel.get("description"),
                    "published_at": channel.get("published_at"),
                    "video_count": channel.get("video_count", -1),
                    "subscribers_count": channel.get("subscribers_count", -1),
                    "view_count": channel.get("view_count", -1),
                }
        return None

    def get_all_video_ids_from_channel(self, channel_id):
        for channel in self.mock.get("channels", []):
            if channel["channelId"] == channel_id:
                return list(channel.get("video_ids", [])), None
        return [], None

    def get_video_stats(self, video_id):
        for video in self.mock.get("videos", []):
            if video["video_youtube_id"] == video_id:
                return {
                    "video_youtube_id": video["video_youtube_id"],
                    "title": video["title"],
                    "description": video.get("description", ""),
                    "publish_date": video.get("publish_date"),
                    "duration_seconds": video.get("duration_seconds", 0),
                    "statistics": video.get("statistics", {}),
                }
        return {"error": "Video not found in mock data."}

    def get_all_video_comments(self, video_id):
        for video in self.mock.get("videos", []):
            if video["video_youtube_id"] == video_id:
                return video.get("comments", [])
        return []

    def get_comment_replies(self, comment_id):
        return []

    def get_channel_playlists(self, channel_id):
        for channel in self.mock.get("channels", []):
            if channel["channelId"] == channel_id:
                return [{
                    "playlist_title": p.get("title", "Untitled"),
                    "playlist_description": "Mock playlist",
                    "playlist_length": p.get("video_count", 0),
                    "playlist_publish_date": None,
                    "channel_id": channel_id,
                    "playlist_youtube_id": p.get("playlistId"),
                } for p in channel.get("playlists", [])]
        return []

    def get_channel_videos(self, channel_id, max_videos: int = 0):
        videos = super().get_channel_videos(channel_id, max_videos=max_videos)
        return videos


class Crawler:
    """Orchestrates channel crawling with checkpoint-based quota recovery."""

    def __init__(self, client: YouTubeAPIClient, data_saver: DataSaver,
                 channel_ids: list[str],
                 playlist_extractor: YouTubePlaylist | None = None,
                 checkpoint: CheckpointManager | None = None,
                 max_videos_per_channel: int = 0):
        self.client = client
        self.data_saver = data_saver
        self.channel_ids = channel_ids
        self.playlist_extractor = playlist_extractor
        self.checkpoint = checkpoint
        self.max_videos_per_channel = max_videos_per_channel
        self.logger = logging.getLogger(__name__)

    def run(self, resume: bool = False, with_comments: bool = True) -> dict:
        """Crawl all configured channels.

        On quota exhaustion or a fatal per-video error, saves a checkpoint
        and stops; `resume=True` continues from the checkpoint.
        Set `with_comments=False` to skip comment harvesting (saves quota).
        """
        checkpoint = self.checkpoint.load() if (self.checkpoint and resume) else None
        start_index = checkpoint.get("channel_index", 0) if checkpoint else 0
        start_video_id = checkpoint.get("last_video_id") if checkpoint else None

        stats = {"channels": 0, "videos": 0, "quota_exceeded": False}
        playlist_source = self.playlist_extractor
        if playlist_source is None and hasattr(self.client, "get_channel_playlists"):
            playlist_source = self.client
        for channel_index in range(start_index, len(self.channel_ids)):
            channel_id = self.channel_ids[channel_index]
            try:
                channel_info = self.client.get_channel_info(channel_id)
                if channel_info:
                    self.data_saver.save_channel_info(channel_info)

                if playlist_source:
                    playlist_data = playlist_source.get_channel_playlists(
                        channel_id)
                    if isinstance(playlist_data, list):
                        self.data_saver.save_playlists_data(playlist_data)
                    else:
                        self.logger.warning(
                            "Skipping playlist save for channel %s: status %s",
                            channel_id, playlist_data)
            except Exception as e:  # noqa: BLE001
                self.logger.error("Error fetching channel info for %s: %s",
                                  channel_id, e)
                continue

            video_ids, status = self.client.get_all_video_ids_from_channel(
                channel_id)
            if status == 403:
                self.logger.warning("Quota exceeded while fetching video IDs "
                                    "for channel %s. Saving checkpoint.", channel_id)
                if self.checkpoint:
                    self.checkpoint.update(
                        last_channel_id=channel_id,
                        channel_index=channel_index,
                        reason="quotaExceeded",
                    )
                stats["quota_exceeded"] = True
                break

            if not video_ids:
                self.logger.info("No video IDs found for channel %s.", channel_id)
                continue

            if self.max_videos_per_channel:
                video_ids = video_ids[:self.max_videos_per_channel]

            skip_until_start = bool(start_video_id)
            for video_id in video_ids:
                if skip_until_start:
                    if video_id == start_video_id:
                        skip_until_start = False
                    else:
                        continue

                try:
                    video_stats = self.client.get_video_stats(video_id)
                    if isinstance(video_stats, dict) and "error" in video_stats:
                        self.logger.warning("Skipping video %s: %s",
                                            video_id, video_stats.get("error"))
                        continue
                    video_comments = (
                        self.client.get_all_video_comments(video_id)
                        if with_comments else []
                    )
                    self.data_saver.save_video_data(video_stats, video_comments)
                    stats["videos"] += 1
                except QuotaExceededError as e:
                    self.logger.warning("%s. Saving checkpoint.", e)
                    if self.checkpoint:
                        self.checkpoint.update(
                            last_channel_id=channel_id,
                            last_video_id=video_id,
                            video_ids_list=video_ids,
                            channel_index=channel_index,
                            reason="quotaExceeded",
                        )
                    stats["quota_exceeded"] = True
                    return stats
                except Exception as e:  # noqa: BLE001
                    self.logger.error("Error fetching video data for %s: %s",
                                      video_id, e, exc_info=True)
                    if self.checkpoint:
                        self.checkpoint.update(
                            last_channel_id=channel_id,
                            last_video_id=video_id,
                            video_ids_list=video_ids,
                            channel_index=channel_index,
                            reason="error",
                        )

            stats["channels"] += 1
            start_video_id = None  # Only skip videos in the first (resumed) channel

        if self.checkpoint and not stats["quota_exceeded"]:
            self.checkpoint.clear()
        self.logger.info("Crawl finished: %s", stats)
        return stats
