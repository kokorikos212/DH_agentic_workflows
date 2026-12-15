"""The key-vault endpoint maps the UI's friendly key names to vault names.

``POST /api/keys`` receives friendly names (``llm`` / ``deepseek`` / ``hf`` /
``brave``) from the Client Key Enclave; every pipeline lookup uses the
resolved vault names instead. Brave is the newest entry and the one the
agent's web_search tool resolves.
"""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app  # noqa: E402 — binds engine roots + loads talos_src
import src.auth_keys as dh_keys  # noqa: E402 — the vault implementation
from app import app as fastapi_app  # noqa: E402

CLIENT = TestClient(fastapi_app)


def test_friendly_key_names_are_stored_under_vault_names():
    user = "brave_key_test_user"
    try:
        body = CLIENT.post("/api/keys", json={
            "user_id": user,
            "keys": {"deepseek": "sk-test-key-1234567890",
                     "hf": "hf-test-token-1234567890",
                     "brave": "BSA-test-key-1234567890"},
            "provider": "deepseek",
        }).json()
        assert body["ok"] is True
        assert body["rejected"] == []

        stored = dh_keys.load_user_keys(user)
        assert stored["DEEPSEEK_KEY"] == "sk-test-key-1234567890"
        assert stored["HF_TOKEN"] == "hf-test-token-1234567890"
        assert stored["BRAVE_API_KEY"] == "BSA-test-key-1234567890"
    finally:
        dh_keys.get_user_settings_path(user).unlink(missing_ok=True)


def test_pangaia_key_is_saved_under_generic_llm_api_key():
    """The UI's Pangaia field must not silently land in DEEPSEEK_KEY."""
    for friendly in ("llm", "pangaia"):
        user = f"pangaia_key_test_{friendly}"
        try:
            body = CLIENT.post("/api/keys", json={
                "user_id": user,
                "keys": {friendly: "pg-test-key-1234567890"},
                "provider": "deepseek",
            }).json()
            assert body["ok"] is True
            assert body["rejected"] == []

            stored = dh_keys.load_user_keys(user)
            assert stored["LLM_API_KEY"] == "pg-test-key-1234567890"
            assert "DEEPSEEK_KEY" not in stored
        finally:
            dh_keys.get_user_settings_path(user).unlink(missing_ok=True)


def test_get_keys_returns_masks_never_plaintext():
    user = "brave_key_get_test_user"
    secret = "BSA-1234567890-secret"
    try:
        dh_keys.save_user_keys(user, {"BRAVE_API_KEY": secret})
        body = CLIENT.get("/api/keys", params={"user_id": user}).json()

        masked = body["keys"]["BRAVE_API_KEY"]
        assert masked != secret
        assert secret not in masked
        assert masked.startswith("BSA-") and masked.endswith("cret")
    finally:
        dh_keys.get_user_settings_path(user).unlink(missing_ok=True)


def test_fragments_and_masks_are_rejected_not_stored():
    """A display suffix must never become the stored key.

    Saving "2722" made every DeepSeek call fail with 401 while looking like a
    configured key; the .env fallback only applies when no user key is stored.
    """
    user = "brave_key_invalid_test_user"
    try:
        body = CLIENT.post("/api/keys", json={
            "user_id": user,
            "keys": {"deepseek": "2722",
                     "brave": "BSA-••••••••abcd"},
            "provider": "deepseek",
        }).json()

        assert body["ok"] is False
        assert len(body["rejected"]) == 2
        assert dh_keys.load_user_keys(user) == {}
    finally:
        dh_keys.get_user_settings_path(user).unlink(missing_ok=True)


def test_legacy_friendly_key_names_are_renamed():
    """Keys posted by an early Enclave build used "brave", not "BRAVE_API_KEY"."""
    user = "brave_key_migration_user"
    try:
        dh_keys.save_user_keys(user, {"brave": "BSA-legacy-key-1234567890"})
        assert "BRAVE_API_KEY" not in dh_keys.load_user_keys(user)

        # ``app`` is this repo's launcher module; its package is talos_src.
        app.auth_router.migrate_legacy_key_names()

        stored = dh_keys.load_user_keys(user)
        assert stored["BRAVE_API_KEY"] == "BSA-legacy-key-1234567890"
        assert "brave" not in stored
    finally:
        dh_keys.get_user_settings_path(user).unlink(missing_ok=True)


def test_empty_values_do_not_overwrite_a_saved_key():
    user = "brave_key_test_user"
    try:
        dh_keys.save_user_keys(user, {"BRAVE_API_KEY": "BSA-real"})
        CLIENT.post("/api/keys", json={
            "user_id": user, "keys": {"brave": ""}, "provider": "deepseek"})

        assert dh_keys.load_user_keys(user)["BRAVE_API_KEY"] == "BSA-real"
    finally:
        dh_keys.get_user_settings_path(user).unlink(missing_ok=True)
