"""The offline mock dataset must exist where the runtime reads it.

``MockEngine`` opens ``settings.mock_data_path`` (``data/moke.json``); the
``--mock`` CLI commands and the agent tools' ``use_mock`` path construct it.
A checkout without this file still passes the rest of the suite, so this test
pins the file and the runtime path resolution together.
"""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_offline_mock_engine_loads_the_configured_dataset():
    from config.settings import get_settings
    from core.engine import MockEngine

    settings = get_settings()
    mock_path = Path(settings.mock_data_path)
    if not mock_path.is_absolute():
        mock_path = PROJECT_ROOT / mock_path

    assert mock_path == PROJECT_ROOT / "data" / "moke.json"

    engine = MockEngine(mock_path)
    assert engine.mock["channels"][0]["channelId"] == "UCC5GG5tZf0APYlBbzup9J9A"
    assert engine.get_channel_info(
        "UCC5GG5tZf0APYlBbzup9J9A")["title"] == "Sample Channel 1"
    assert engine.mock["videos"][0]["video_youtube_id"] == "a-2x58i1P8c"
