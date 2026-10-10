"""RDF/Turtle export of the knowledge graph.

Serializes channels, videos and comments from the political database into
RDF triples using schema.org terms plus a project-specific namespace
(``ytm:``). ``rdflib`` is imported lazily so the exporter only raises when
actually invoked without the package installed.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

SCHEMA = "https://schema.org/"
YTM = "https://www.youtube-media-pipeline.org/ns#"


class RDFExporter:
    """Builds and serializes the pipeline's RDF knowledge graph."""

    def __init__(self, namespace: str = YTM):
        try:
            from rdflib import Graph, Literal, Namespace, RDF, URIRef, XSD
        except ImportError as e:
            raise ImportError(
                "rdflib is required for RDF export. "
                "Install it with: pip install rdflib"
            ) from e
        self.Graph = Graph
        self.Literal = Literal
        self.URIRef = URIRef
        self.RDF = RDF
        self.XSD = XSD
        self.schema = Namespace(SCHEMA)
        self.ytm = Namespace(namespace)
        self.graph = Graph()
        self.graph.bind("schema", self.schema)
        self.graph.bind("ytm", self.ytm)
        self.logger = logging.getLogger(__name__)

    # ------------------------------------------------------------------ #
    # Triple builders
    # ------------------------------------------------------------------ #

    def _channel_uri(self, channel_id: str) -> str:
        return f"https://www.youtube.com/channel/{channel_id}"

    def _video_uri(self, video_id: str) -> str:
        return f"https://www.youtube.com/watch?v={video_id}"

    def add_channel(self, channel: dict) -> str:
        """Add a channel row as a schema:Organization."""
        channel_id = str(channel.get("channel_id") or "")
        uri = self._channel_uri(channel_id)
        subject = self.URIRef(uri)
        self.graph.add((subject, self.RDF.type, self.schema.Organization))
        self.graph.add((subject, self.schema.name,
                        self.Literal(channel.get("title") or "")))
        self.graph.add((subject, self.ytm.youtubeChannelId,
                        self.Literal(channel_id)))
        subscribers = channel.get("subscribers_count")
        if subscribers is not None:
            self.graph.add((subject, self.ytm.subscriberCount,
                            self.Literal(subscribers, datatype=self.XSD.integer)))
        return uri

    def add_video(self, video: dict, channel_id: str = "",
                  sentiment: Optional[float] = None) -> str:
        """Add a Vids row as a schema:VideoObject linked to its channel."""
        video_id = str(video.get("video_youtube_id") or "")
        uri = self._video_uri(video_id)
        subject = self.URIRef(uri)
        self.graph.add((subject, self.RDF.type, self.schema.VideoObject))
        self.graph.add((subject, self.schema.name,
                        self.Literal(video.get("title") or "")))
        self.graph.add((subject, self.ytm.youtubeVideoId, self.Literal(video_id)))
        if channel_id:
            self.graph.add((subject, self.schema.producer,
                            self.URIRef(self._channel_uri(channel_id))))
        for column, predicate in (
            ("viewCount", self.schema.interactionCount),
            ("likeCount", self.ytm.likeCount),
            ("commentCount", self.ytm.commentCount),
            ("video_length", self.ytm.durationSeconds),
        ):
            value = video.get(column)
            if value is not None:
                self.graph.add((subject, predicate,
                                self.Literal(value, datatype=self.XSD.integer)))
        if sentiment is not None:
            self.graph.add((subject, self.ytm.sentimentScore,
                            self.Literal(sentiment, datatype=self.XSD.float)))
        return uri

    def add_comment(self, video_id: str, text: str, likes: int = 0) -> str:
        """Add a single comment as a schema:Comment linked to its video."""
        video_uri = self._video_uri(video_id)
        comment_uri = f"{video_uri}#comment-{abs(hash((video_id, text)))}"
        subject = self.URIRef(comment_uri)
        self.graph.add((subject, self.RDF.type, self.schema.Comment))
        self.graph.add((subject, self.schema.text, self.Literal(text)))
        self.graph.add((subject, self.schema.about, self.URIRef(video_uri)))
        if likes:
            self.graph.add((subject, self.ytm.likeCount,
                            self.Literal(likes, datatype=self.XSD.integer)))
        return comment_uri

    # ------------------------------------------------------------------ #
    # Full export
    # ------------------------------------------------------------------ #

    def export_graph(self, db_handler,
                     output_path: Path | str = "exports/graph.ttl",
                     sentiment_by_video: Optional[dict] = None,
                     max_comments_per_video: int = 50) -> Path:
        """Serialize the whole database into a Turtle file.

        Parameters
        ----------
        db_handler : DatabaseHandler
            Pandas read layer over the political-schema database.
        output_path : Path or str, optional
            Destination ``.ttl`` file.
        sentiment_by_video : dict, optional
            Video link/id -> sentiment score (0..1).
        max_comments_per_video : int, optional
            Cap on comments serialized per video.

        Returns
        -------
        Path
            The written Turtle file.
        """
        from analytics.sentiment import parse_comment_blob  # lazy pandas import

        sentiment_by_video = sentiment_by_video or {}
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        channels = db_handler.get_channel().to_dict("records")
        videos = db_handler.get_vids().to_dict("records")
        comment_blobs = db_handler.get_video_comments().to_dict("records")

        channel_id_by_rel_id = {
            channel["relational_channel_id"]: str(channel.get("channel_id") or "")
            for channel in channels
        }
        for channel in channels:
            self.add_channel(channel)

        blobs_by_link: dict[str, list[str]] = {}
        for blob in comment_blobs:
            link = str(blob.get("video_youtube_link") or "")
            text = str(blob.get("comments") or "")
            if link and text:
                blobs_by_link.setdefault(link, []).append(text)

        for video in videos:
            link = str(video.get("video_youtube_link") or "")
            video_id = str(video.get("video_youtube_id") or "")
            sentiment = (sentiment_by_video.get(link)
                         or sentiment_by_video.get(video_id))
            self.add_video(
                video,
                channel_id=channel_id_by_rel_id.get(video.get("related_channel_id"), ""),
                sentiment=sentiment,
            )
            for blob in blobs_by_link.get(link, [])[:max_comments_per_video]:
                for comment in parse_comment_blob(blob).to_dict("records"):
                    text = str(comment.get("comment", "")).strip()
                    if text:
                        self.add_comment(video_id, text, int(comment.get("likes") or 0))

        self.graph.serialize(destination=str(output_path), format="turtle")
        self.logger.info("Serialized %d triples to '%s'",
                         len(self.graph), output_path)
        return output_path
