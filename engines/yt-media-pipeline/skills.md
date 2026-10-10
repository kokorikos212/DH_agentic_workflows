# Agent Skills & Execution Workflows (`skills.md`)

This document defines standard, single-shot execution patterns for frequent
tasks. When a user intent matches a skill below, execute the specified tool
sequence directly without exploratory trial-and-error.

Tool names and parameters below match the registered harness tools exactly
(see `python harness_cli.py --manifest`). `db_path` accepts the aliases
`political`, `player`, `duckdb`, or any project-relative/absolute database
path.

---

## Skill 1: Database Inspection & Health Summary
* **Trigger Intent:** "What's in the database?", "Database status", "Show DB counts"
* **Execution Pattern:**
  1. `query_database(sql="SELECT 'channels' AS store, COUNT(*) AS rows FROM Channels UNION ALL SELECT 'vids', COUNT(*) FROM Vids UNION ALL SELECT 'playlists', COUNT(*) FROM Playlists UNION ALL SELECT 'comment_blobs', COUNT(*) FROM video_comments", db_path="political")`
  2. `query_database(sql="SELECT 'songs' AS store, COUNT(*) AS rows FROM Songs UNION ALL SELECT 'artists', COUNT(*) FROM Artists UNION ALL SELECT 'song_artist_links', COUNT(*) FROM SongArtist UNION ALL SELECT 'playlists', COUNT(*) FROM Playlists UNION ALL SELECT 'playlist_song_links', COUNT(*) FROM SongPlaylist", db_path="player")`
* **Output Format:** Return a consolidated Markdown table comparing store row counts.

---

## Skill 2: Random Comment Sampling
* **Trigger Intent:** "Get a random comment", "Sample comment from [Party/Channel]"
* **Execution Pattern:**
  1. `query_database(sql="SELECT c.comment_id, c.comments, c.video_youtube_link, ch.title FROM video_comments c LEFT JOIN Channels ch ON ch.relational_channel_id = c.related_channel_id WHERE c.comments IS NOT NULL AND TRIM(c.comments) != '' ORDER BY RANDOM() LIMIT 1", db_path="political")`
* **Output Format:** Return channel name, video URL, comment ID, and the comment text. NOTE: `c.comments` is a flattened blob of `"text ,Likes: N, total_replies: M, replies:K"` lines — extract the text by splitting each line at the first `,Likes:` marker (or use `analytics.sentiment.parse_comment_blob`).

---

## Skill 3: Single-Video Comment Fetch
* **Trigger Intent:** "Give me the first comment of <video>", "Comments on <URL>"
* **Execution Pattern:**
  1. `video_comments(video_id_or_url="<ID-or-URL>", top_n=None)` — the first entry of the returned list is the top comment.
* **Output Format:** Report `first_comment.text` (and like count) with the video URL; if `comment_count` is 0, report the tool's `note` explaining why (missing video / comments disabled / quota).

---

## Skill 4: End-to-End Pipeline Execution
* **Trigger Intent:** "Run full pipeline for [Party]", "Harvest and export [Channel]"
* **Execution Pattern:**
  1. `harvest(channel_ids=["UC..."], max_videos_per_channel=100, with_comments=True)`
  2. `analyze(limit=None)` — Greek BERT sentiment over harvested comments; results saved to `data/comments_with_sentiments_harness.xlsx`.
  3. `export_obsidian(vault_path="exports/vault")`
  4. `export_rdf(output_path="exports/graph.ttl")`
* **Output Format:** Report execution status and the path artifacts generated at each stage (DB path, xlsx, vault notes, .ttl triples count).

---

## Skill 5: Single-Video Media Download
* **Trigger Intent:** "Download this video as mp3/mp4", "Get the audio of <URL>", "Save <video> to downloads"
* **Execution Pattern:**
  1. `download_video(url="<URL-or-ID>", fmt="mp3", output_dir=None)` — `mp3`/`m4a`/`wav` extracts the best audio; `mp4` merges the best video+audio into an mp4 container. Playlist URLs are rejected (use Skill 6 for playlists).
* **Output Format:** Report the saved file path and format; surface the tool's error when the video is unavailable/private. The song is also registered in db/player.db (Songs/Artists/SongArtist).

---

## Skill 6: Playlist Media Download
* **Trigger Intent:** "Download this playlist", "Get the audio of <playlist URL>", "Save <playlist> to downloads"
* **Execution Pattern:**
  1. `download_playlist(url="<playlist-URL>", fmt="mp3", output_dir=None)` — downloads every entry into a per-playlist folder; `mp3`/`m4a`/`wav` extracts the best audio, `mp4` merges video+audio. One unavailable/private video is skipped without aborting the playlist. The playlist (Playlists) and each downloaded song (Songs + SongPlaylist) are registered in db/player.db.
* **Output Format:** Report the number of downloaded files and their paths; surface the tool's error when the playlist is unavailable/private.

---

## Skill 7: Proposing New Capability (never edit core directly)
* **Trigger Intent:** "Add a new tool/feature to the system", "Build me a …"
* **Execution Pattern:**
  1. `propose_feature(feature_name="...", description="...", python_code="...", test_code="...")` — stages an isolated, tested proposal under `proposals/` with a `PROPOSAL.md` for human review.
* **Output Format:** Report the proposal folder and the isolated test status. The human promotes it with `python cli.py promote-proposal <folder> <target_module>`.
