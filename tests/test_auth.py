"""
Authentication tests — registration, login, project CRUD.
"""

import json
import shutil
import tempfile
from pathlib import Path

from src import auth


class TestAuth:
    """Verify user registration and login flows."""

    def test_register_creates_credentials(self):
        """Registration creates .credentials.json with hashed password."""
        ok, msg = auth.register_user("testuser_auth", "secret123")
        assert ok
        creds_file = auth.USERS_DIR / "testuser_auth" / ".credentials.json"
        assert creds_file.exists()
        creds = json.loads(creds_file.read_text(encoding="utf-8"))
        assert creds["username"] == "testuser_auth"
        assert "password" in creds
        # Cleanup
        shutil.rmtree(auth.USERS_DIR / "testuser_auth", ignore_errors=True)

    def test_duplicate_username_rejected(self):
        """Same username twice should fail."""
        auth.register_user("dup_user", "pw1")
        ok, msg = auth.register_user("dup_user", "pw2")
        assert not ok
        assert "already exists" in msg.lower()
        shutil.rmtree(auth.USERS_DIR / "dup_user", ignore_errors=True)

    def test_empty_credentials_rejected(self):
        """Empty username or password returns failure."""
        ok, _ = auth.register_user("", "")
        assert not ok
        ok, _ = auth.register_user("user", "")
        assert not ok

    def test_login_correct_password(self):
        """Valid password authenticates successfully."""
        auth.register_user("login_test", "mypassword")
        ok, msg = auth.authenticate_user("login_test", "mypassword")
        assert ok
        assert "successful" in msg.lower()
        shutil.rmtree(auth.USERS_DIR / "login_test", ignore_errors=True)

    def test_login_wrong_password(self):
        """Invalid password is rejected."""
        auth.register_user("wrong_pw", "correct")
        ok, msg = auth.authenticate_user("wrong_pw", "incorrect")
        assert not ok
        assert "invalid" in msg.lower()
        shutil.rmtree(auth.USERS_DIR / "wrong_pw", ignore_errors=True)

    def test_login_nonexistent_user(self):
        """Non-existent user returns the same generic failure message."""
        ok, msg = auth.authenticate_user("no_such_user_xyz", "any")
        assert not ok
        assert msg == auth.INVALID_CREDENTIALS
        assert msg.lower() == "invalid username or password."

    def test_list_projects_empty(self):
        """New user has no projects."""
        auth.register_user("no_projects", "pw")
        projects = auth.list_user_projects("no_projects")
        assert projects == []
        shutil.rmtree(auth.USERS_DIR / "no_projects", ignore_errors=True)

    def test_create_and_list_projects(self):
        """Creating projects reflects in the list."""
        auth.register_user("proj_owner", "pw")
        ok, slug = auth.create_project("proj_owner", "My Debate")
        assert ok
        assert slug == "my_debate"
        projects = auth.list_user_projects("proj_owner")
        assert "my_debate" in projects
        # A project starts as a bare folder — no documents/notes/graphs skeleton.
        proj_dir = auth.USERS_DIR / "proj_owner" / "projects" / "my_debate"
        assert proj_dir.is_dir()
        assert not (proj_dir / "documents").exists()
        assert not (proj_dir / "notes").exists()
        assert not (proj_dir / "graphs").exists()
        shutil.rmtree(auth.USERS_DIR / "proj_owner", ignore_errors=True)

    def test_register_does_not_scaffold_user_folders(self):
        """A fresh account holds only its credentials file."""
        ok, _ = auth.register_user("bare_account", "pw")
        assert ok
        user_dir = auth.USERS_DIR / "bare_account"
        assert (user_dir / ".credentials.json").is_file()
        for name in ("documents", "graphs", "input", "notes"):
            assert not (user_dir / name).exists(), f"unexpected skeleton {name}/"
        shutil.rmtree(user_dir, ignore_errors=True)
