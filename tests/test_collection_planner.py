"""Offline tests for catalogue parsing, work matching and plan persistence.

The HTML fixture mirrors the structure of Wikipedia's
"List of compositions by Maurice Ravel": one table with genre section rows,
multi-movement titles split over several lines, A-numbered arrangements of
other composers, and a second "Uncatalogued Works" table.
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src
from talos_src.core.collections import planner  # noqa: E402
from talos_src.core.collections.catalogue import parse_catalogue_html  # noqa: E402
from talos_src.core.collections.text import slugify  # noqa: E402

PAGE_TITLE = "List of compositions by Maurice Ravel"
PAGE_URL = "https://en.wikipedia.org/wiki/List_of_compositions_by_Maurice_Ravel"

CATALOGUE_HTML = """
<html><body>
<h2>List of compositions</h2>
<table class="wikitable">
  <tr><th>M.</th><th>Title</th><th>Scoring</th><th>Date</th><th>Notes</th></tr>
  <tr><td colspan="5">Orchestra [edit]</td></tr>
  <tr>
    <td>54</td>
    <td><i>Rapsodie espagnole</i>
      <div><ol><li>Prélude à la nuit</li><li>Malagueña</li>
      <li>Habanera</li><li>Feria</li></ol></div>
    </td>
    <td>Orchestra</td><td>1907</td><td></td>
  </tr>
  <tr>
    <td>A15</td>
    <td><a href="/wiki/Nikolai_Rimsky-Korsakov">Nikolai Rimsky-Korsakov</a>: <i>Antar</i></td>
    <td>Orchestra</td><td>1909</td><td>Incidental music</td>
  </tr>
  <tr>
    <td>A4</td>
    <td><i>Quel galant m'est comparable</i>, song</td>
    <td>Voice and piano</td><td>1904</td><td>Folk song</td>
  </tr>
  <tr><td colspan="5">Piano solo [edit]</td></tr>
  <tr>
    <td>19</td><td><i>Pavane pour une infante défunte</i></td>
    <td>Piano</td><td>1899</td><td></td>
  </tr>
  <tr>
    <td>19a</td><td><i>Pavane pour une infante défunte</i></td>
    <td>Orchestra</td><td>1910</td><td>Orchestration</td>
  </tr>
</table>
<h3>Uncatalogued Works</h3>
<table class="wikitable">
  <tr><th>Title</th><th>Scoring</th><th>Date</th><th>Notes</th></tr>
  <tr>
    <td><i>Le ciel est, par-dessus le toit</i></td>
    <td>Voice and piano</td><td>1892</td><td>Song</td>
  </tr>
</table>
</body></html>
"""


# ── Catalogue parsing ───────────────────────────────────────────────────────

def _works():
    result = parse_catalogue_html(CATALOGUE_HTML, PAGE_TITLE, PAGE_URL)
    return {work["title"]: work for work in result["works"]}, result


def test_catalogue_uses_the_first_line_as_the_work_title():
    works, result = _works()
    assert result["ok"] is True
    assert "Rapsodie espagnole" in works
    # Movements live on following lines and must not be glued to the title.
    assert not any("Prélude à la nuit" in title for title in works)


def test_catalogue_drops_arrangements_of_other_composers():
    works, _ = _works()
    assert not any("Rimsky-Korsakov" in title for title in works)
    # Ravel's own A-numbered folk-song harmonisation is still his work.
    # The trailing ", song" descriptor sits on its own line and is trimmed.
    assert "Quel galant m'est comparable" in works


def test_catalogue_deduplicates_orchestral_and_piano_versions():
    works, _ = _works()
    pavanes = [title for title in works
               if title.startswith("Pavane pour une infante")]
    assert pavanes == ["Pavane pour une infante défunte"]


def test_catalogue_parses_the_uncatalogued_table():
    works, result = _works()
    assert "Le ciel est, par-dessus le toit" in works
    assert works["Le ciel est, par-dessus le toit"]["genre"] == "Uncatalogued Works"
    assert result["count"] == 4
    assert result["warnings"] == []


def test_catalogue_warns_when_nothing_parses():
    result = parse_catalogue_html("<html><body><p>No tables here.</p></body></html>",
                                  "Maurice Ravel", PAGE_URL)
    assert result["ok"] is False
    assert result["count"] == 0
    assert any("No works could be parsed" in warning
               for warning in result["warnings"])


# ── Work ↔ track matching ───────────────────────────────────────────────────

def _album(*tracks):
    return {"title": "", "channel": "", "tracks": [{"title": t} for t in tracks]}


def test_matching_finds_a_work_inside_a_movement_track():
    assert planner._work_in_album(
        "Rapsodie espagnole",
        _album("Rapsodie espagnole - II. Malagueña"))


def test_matching_folds_accents():
    assert planner._work_in_album("Boléro", _album("Bolero"))


def test_matching_does_not_combine_tokens_across_tracks():
    """Piano + Concerto appearing in separate tracks is not a match."""
    assert not planner._work_in_album(
        "Piano Concerto in G",
        _album("Piano Sonata", "Violin Concerto in G"))


def test_matching_accepts_a_token_reordered_title():
    assert planner._work_in_album(
        "Ma mère l'Oye",
        _album("Ma Mere l Oye - Suite"))


def test_matching_rejects_an_unrelated_album():
    assert not planner._work_in_album(
        "Daphnis et Chloé",
        _album("Piano Sonata No. 2", "Gymnopédie No. 1"))


# ── Selection and statistics ────────────────────────────────────────────────

def test_greedy_selection_skips_albums_that_add_nothing():
    works = [{"title": "Rapsodie espagnole"}, {"title": "Pavane pour une infante défunte"}]
    broad = planner._annotate_album({
        "title": "Ravel: Complete Works",
        "channel": "Label",
        "track_count": 2,
        "duration_seconds": 1200,
        "tracks": [{"title": "Rapsodie espagnole"},
                   {"title": "Pavane pour une infante défunte"}],
    }, works, "Maurice Ravel")
    narrow = planner._annotate_album({
        "title": "Ravel: Piano Works",
        "channel": "Label",
        "track_count": 1,
        "duration_seconds": 600,
        "tracks": [{"title": "Pavane pour une infante défunte"}],
    }, works, "Maurice Ravel")

    selected, warnings = planner._select_albums([narrow, broad], works, max_albums=5)
    assert [album["title"] for album in selected] == ["Ravel: Complete Works"]
    assert warnings == []


def test_select_albums_falls_back_when_nothing_matches():
    works = [{"title": "Rapsodie espagnole"}]
    album = planner._annotate_album({
        "title": "Ravel: Orchestral Works", "channel": "Label",
        "track_count": 10, "duration_seconds": 3600,
        "tracks": [{"title": "Unrelated"}],
    }, works, "Maurice Ravel")
    selected, warnings = planner._select_albums([album], works, max_albums=5)
    assert selected == [album]
    assert any("No album matched" in warning for warning in warnings)


def test_stats_report_coverage_duration_and_size():
    works = [{"title": "Rapsodie espagnole"},
             {"title": "Pavane pour une infante défunte"}]
    album = {"matched_works": ["Rapsodie espagnole"],
             "track_count": 3, "duration_seconds": 600}
    stats = planner._stats(works, [album])
    assert stats["works_total"] == 2
    assert stats["works_covered"] == 1
    assert stats["coverage_percent"] == 50.0
    assert stats["albums"] == 1
    assert stats["tracks"] == 3
    assert stats["duration_seconds"] == 600
    assert stats["duration_human"] == "10:00"
    assert stats["estimated_size_mb"] == 23.4


# ── build_plan (fully offline) ─────────────────────────────────────────────

CATALOGUE = {
    "ok": True,
    "page_title": PAGE_TITLE,
    "page_url": PAGE_URL,
    "works": [
        {"title": "Rapsodie espagnole", "date": "1907",
         "genre": "Orchestra", "catalogue": "54"},
        {"title": "Pavane pour une infante défunte", "date": "1899",
         "genre": "Piano solo", "catalogue": "19"},
    ],
    "count": 2,
    "warnings": [],
}

CANDIDATES = {
    "candidates": [
        {
            "title": "Ravel: Complete Works",
            "channel": "Label",
            "url": "https://www.youtube.com/playlist?list=PLbroad",
            "playlist_id": "PLbroad",
            "track_count": 2,
            "duration_seconds": 1200,
            "tracks": [{"title": "Rapsodie espagnole"},
                       {"title": "Pavane pour une infante défunte"}],
        },
        {
            "title": "Ravel: Piano Works",
            "channel": "Label",
            "url": "https://www.youtube.com/playlist?list=PLnarrow",
            "playlist_id": "PLnarrow",
            "track_count": 1,
            "duration_seconds": 600,
            "tracks": [{"title": "Pavane pour une infante défunte"}],
        },
    ],
    "warnings": [],
}


def test_build_plan_is_offline_and_reports_complete_coverage(monkeypatch, tmp_path):
    monkeypatch.setattr(planner, "wikipedia_catalogue",
                        lambda composer: dict(CATALOGUE))
    monkeypatch.setattr(planner, "search_album_candidates",
                        lambda composer, **kwargs: dict(CANDIDATES))

    plan = planner.build_plan("Maurice Ravel", max_albums=3)

    assert plan["composer"] == "Maurice Ravel"
    assert plan["source"]["url"] == PAGE_URL
    assert [album["title"] for album in plan["albums"]] == ["Ravel: Complete Works"]
    assert plan["stats"]["works_total"] == 2
    assert plan["stats"]["works_covered"] == 2
    assert plan["stats"]["coverage_percent"] == 100.0
    assert plan["unmatched_works"] == []
    assert plan["download_dir"] == "downloads/Maurice Ravel"
    assert plan["plan_id"].startswith("maurice-ravel-")
    # A spaced plan id passed the regex nowhere: saving is the integration
    # point that must accept what build_plan produced.
    assert planner.save_plan(tmp_path, plan).is_file()
    assert plan["warnings"] == []


def test_build_plan_ids_are_safe_for_accented_composers(monkeypatch, tmp_path):
    monkeypatch.setattr(planner, "wikipedia_catalogue",
                        lambda composer: dict(CATALOGUE))
    monkeypatch.setattr(planner, "search_album_candidates",
                        lambda composer, **kwargs: dict(CANDIDATES))

    plan = planner.build_plan("Frédéric Chopin", max_albums=1)

    assert plan["plan_id"].startswith("frederic-chopin-")
    assert planner.save_plan(tmp_path, plan).is_file()


# ── Plan persistence ────────────────────────────────────────────────────────

def _plan(plan_id="ravel-20260101-120000-abcdef",
          composer="Maurice Ravel",
          created_at="2026-01-01T12:00:00+00:00"):
    return {"plan_id": plan_id, "composer": composer,
            "created_at": created_at, "albums": [], "works": [],
            "stats": {}, "warnings": [], "download_dir": "downloads/x"}


def test_plan_round_trips_under_the_project_sandbox(tmp_path):
    plan = _plan()
    path = planner.save_plan(tmp_path, plan)
    assert path == tmp_path / "collections" / plan["plan_id"] / "plan.json"
    assert planner.load_plan(tmp_path, plan["plan_id"]) == plan


def test_saved_plan_writes_a_human_readable_catalogue(tmp_path):
    plan = _plan()
    plan["source"] = {"title": PAGE_TITLE, "url": PAGE_URL}
    plan["works"] = [
        {"title": "Pavane pour une infante défunte", "date": "1899",
         "genre": "Piano", "catalogue": "M. 19"},
        {"title": "A | B", "date": "", "genre": "", "catalogue": ""},
    ]
    path = planner.save_plan(tmp_path, plan)

    text = (path.parent / "works.md").read_text(encoding="utf-8")
    assert "# Maurice Ravel" in text
    assert PAGE_URL in text
    assert "2 works" in text
    assert "| 1 | Pavane pour une infante défunte | 1899 | Piano | M. 19 |" in text
    assert "A \\| B" in text


def test_latest_plan_filters_by_composer(tmp_path):
    planner.save_plan(tmp_path, _plan(
        "older", "Maurice Ravel", "2026-01-01T10:00:00+00:00"))
    newest = _plan("newer", "Maurice Ravel", "2026-01-02T10:00:00+00:00")
    planner.save_plan(tmp_path, newest)

    assert planner.latest_plan(tmp_path, "Maurice Ravel")["plan_id"] == "newer"
    with pytest.raises(FileNotFoundError):
        planner.latest_plan(tmp_path, "Claude Debussy")


def test_plan_id_cannot_escape_the_collections_folder(tmp_path):
    with pytest.raises(ValueError):
        planner.save_plan(tmp_path, _plan(plan_id="../escape"))
    with pytest.raises(ValueError):
        planner.load_plan(tmp_path, "../../etc/passwd")


def test_slugify_is_filesystem_safe():
    assert slugify("Maurice Ravel") == "Maurice Ravel"
    assert slugify("AC/DC") == "ACDC"
    assert slugify("") == "untitled"
    assert slugify("CON") == "CON_"
    assert "/" not in slugify("a/b:c")
