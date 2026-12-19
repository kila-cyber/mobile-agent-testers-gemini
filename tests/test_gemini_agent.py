"""Unit tests for scripts/gemini_agent.py (security boundaries, tool dispatch, output schema)."""
import base64
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import agent_status
import gemini_agent


class GeminiAgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        (self.root / "results" / "anna").mkdir(parents=True)
        (self.root / "scripts" / "android").mkdir(parents=True)
        (self.root / "scripts" / "android" / "screen.py").write_text("print('ok')\n", encoding="utf-8")
        (self.root / "AGENT_BRIEF.md").write_text("# Brief\n", encoding="utf-8")
        (self.root / ".git").mkdir()
        (self.root / ".git" / "config").write_text("secret=123\n", encoding="utf-8")
        self.allowed = (
            "Bash(adb:*),Bash(python3 scripts/android/screen.py:*),Bash(sleep:*),"
            "Read(AGENT_BRIEF.md),Read(results/**),Write(./results/**),Edit(./results/**)"
        )
        self.commands, self.reads, self.writes = gemini_agent.grants(
            self.allowed, self.root, skip={"sleep", "ls", "mkdir"}, who="test"
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_refuses_shell_operators_and_disallowed_adb(self):
        env = gemini_agent._clean_env()
        msg, is_err = gemini_agent.exec_bash("adb devices; cat .git/config", self.commands, self.writes, self.root, env)
        self.assertTrue(is_err)
        self.assertIn("Refused", msg)

        msg, is_err = gemini_agent.exec_bash("adb push .git/config /tmp/x", self.commands, self.writes, self.root, env)
        self.assertTrue(is_err)
        self.assertIn("Refused", msg)

    def test_read_write_edit_boundaries_and_image_multimodal(self):
        # Cannot read .git/config
        msg, is_err = gemini_agent.exec_read(".git/config", self.reads, self.writes, self.root)
        self.assertTrue(is_err)

        # Can read brief
        msg, is_err = gemini_agent.exec_read("AGENT_BRIEF.md", self.reads, self.writes, self.root)
        self.assertFalse(is_err)
        self.assertIn("# Brief", msg)

        # Cannot write outside results/
        msg, is_err = gemini_agent.exec_write("AGENT_BRIEF.md", "hacked", self.writes, self.root)
        self.assertTrue(is_err)

        # Can write & edit under results/anna/
        msg, is_err = gemini_agent.exec_write("results/anna/report.md", "hello world", self.writes, self.root)
        self.assertFalse(is_err)
        msg, is_err = gemini_agent.exec_edit("results/anna/report.md", "world", "gemini", self.writes, self.root)
        self.assertFalse(is_err)
        self.assertEqual((self.root / "results" / "anna" / "report.md").read_text(encoding="utf-8"), "hello gemini")

        # Reading a PNG returns multimodal image content block
        png_bytes = b"\x89PNG\r\n\x1a\nfake"
        (self.root / "results" / "anna" / "01.png").write_bytes(png_bytes)
        res, is_err = gemini_agent.exec_read("results/anna/01.png", self.reads, self.writes, self.root)
        self.assertFalse(is_err)
        self.assertIsInstance(res, list)
        self.assertEqual(res[0]["type"], "image")
        self.assertEqual(res[0]["mime_type"], "image/png")
        self.assertEqual(base64.b64decode(res[0]["data"]), png_bytes)

    def test_clean_env_strips_gemini_keys(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "secret", "GOOGLE_API_KEY": "secret2", "SAFE_VAR": "ok"}):
            cleaned = gemini_agent._clean_env()
            self.assertNotIn("GEMINI_API_KEY", cleaned)
            self.assertNotIn("GOOGLE_API_KEY", cleaned)
            self.assertEqual(cleaned.get("SAFE_VAR"), "ok")

    def test_agent_status_gemini_secret(self):
        with mock.patch.dict(os.environ, {"AGENT_CLI": "gemini"}, clear=False):
            self.assertEqual(agent_status.secret_name(), "GEMINI_API_KEY")


if __name__ == "__main__":
    unittest.main()

