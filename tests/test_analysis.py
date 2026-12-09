from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

from src.analysis import (
    author_stats,
    biggest_commit_stats,
    match_candidate_email,
    read_commits,
)

def _force_remove(func, path, exc_info):
    """Clear read-only bits so shutil.rmtree can delete .git folders on Windows."""
    os.chmod(path, stat.S_IWRITE)
    func(path)


class TestAnalysis(unittest.TestCase):
    def setUp(self):
        self.repo_dir = tempfile.mkdtemp(prefix="test_analysis_")
        self._git("init")
        self._git("config", "user.name", "Test Author")
        self._git("config", "user.email", "tester@example.com")

        # Commit 1: add 3 lines in hello.py (3 lines changed)
        (Path(self.repo_dir) / "hello.py").write_text(
            "def greet():\n"
            "    return 'hi'\n"
            "print(greet())\n",
            encoding="utf-8",
        )
        self._git("add", "hello.py")
        self._commit("first commit", "2026-06-01T10:00:00+05:30")

        # Commit 2 (15 min later): edit 1 line in hello.py (+1/-1 = 2)
        # and add 2 lines in util.py (+2) -> 4 lines changed total
        (Path(self.repo_dir) / "hello.py").write_text(
            "def greet():\n"
            "    return 'hello'\n"
            "print(greet())\n",
            encoding="utf-8",
        )
        (Path(self.repo_dir) / "util.py").write_text(
            "def add(a, b):\n"
            "    return a + b\n",
            encoding="utf-8",
        )
        self._git("add", "hello.py", "util.py")
        self._commit("update hello and add util", "2026-06-01T10:15:00+05:30")

    def tearDown(self):
        shutil.rmtree(self.repo_dir, onerror=_force_remove)

    def _git(self, *args, env=None):
        subprocess.run(
            ["git", "-C", self.repo_dir, *args],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )

    def _commit(self, message, iso_date):
        env = os.environ.copy()
        env["GIT_AUTHOR_DATE"] = iso_date
        env["GIT_COMMITTER_DATE"] = iso_date
        self._git("commit", "-m", message, env=env)

    def test_read_commits_count_author_and_lines(self):
        commits = read_commits(self.repo_dir)
        self.assertEqual(len(commits), 2)

        latest, first = commits[0], commits[1]
        self.assertEqual(first.author_email, "tester@example.com")
        self.assertEqual(first.subject, "first commit")
        self.assertEqual(first.lines_changed, 3)
        self.assertEqual(first.files, ["hello.py"])

        self.assertEqual(latest.author_email, "tester@example.com")
        self.assertEqual(latest.subject, "update hello and add util")
        self.assertEqual(latest.lines_changed, 4)
        self.assertEqual(latest.files, ["hello.py", "util.py"])

    def test_author_stats_count_and_span(self):
        commits = read_commits(self.repo_dir)
        stats = author_stats(commits)

        self.assertEqual(list(stats.keys()), ["tester@example.com"])
        info = stats["tester@example.com"]
        self.assertEqual(info["count"], 2)
        self.assertEqual(info["first_date"], "2026-06-01T10:00:00+05:30")
        self.assertEqual(info["last_date"], "2026-06-01T10:15:00+05:30")
        self.assertEqual(info["span_minutes"], 15.0)

    def test_rename_normalizes_file_path(self):
        (Path(self.repo_dir) / "old.py").write_text("x = 1\n", encoding="utf-8")
        sub = Path(self.repo_dir) / "tests"
        sub.mkdir()
        (sub / "test_db.py").write_text("assert True\n", encoding="utf-8")
        self._git("add", "old.py", "tests/test_db.py")
        self._commit("add files to rename", "2026-06-01T10:20:00+05:30")

        self._git("mv", "old.py", "new.py")
        self._git("mv", "tests/test_db.py", "tests/test_store.py")
        self._commit("rename files", "2026-06-01T10:25:00+05:30")

        commits = read_commits(self.repo_dir)
        self.assertEqual(commits[0].files, ["new.py", "tests/test_store.py"])

    def test_author_stats_deterministic_order(self):
        self._git("config", "user.email", "alex@example.com")
        (Path(self.repo_dir) / "a.py").write_text("a = 1\n", encoding="utf-8")
        self._git("add", "a.py")
        self._commit("alex commit", "2026-06-01T10:30:00+05:30")

        self._git("config", "user.email", "zoe@example.com")
        (Path(self.repo_dir) / "z.py").write_text("z = 1\n", encoding="utf-8")
        self._git("add", "z.py")
        self._commit("zoe commit", "2026-06-01T10:35:00+05:30")

        stats = author_stats(read_commits(self.repo_dir))
        self.assertEqual(
            list(stats.keys()),
            ["tester@example.com", "alex@example.com", "zoe@example.com"],
        )
        self.assertEqual(stats["tester@example.com"]["count"], 2)
        self.assertEqual(stats["alex@example.com"]["count"], 1)
        self.assertEqual(stats["zoe@example.com"]["count"], 1)
    def test_match_candidate_email_picks_most_frequent_any_host(self):
        resume = (
            "Profile: code.campus.edu/maya-dev\n"
            "Project 1: https://code.campus.edu/maya-dev/alpha\n"
            "Project 2: https://code.campus.edu/maya-dev/beta\n"
            "Team repo: https://code.campus.edu/teammate-sam/shared-app\n"
        )
        emails = [
            "teammate-sam@users.code.campus.edu",
            "maya-dev@users.code.campus.edu",
        ]
        self.assertEqual(
            match_candidate_email(resume, emails),
            "maya-dev@users.code.campus.edu",
        )


    def test_match_candidate_email_tie_returns_none(self):
        resume = (
            "Project 1: https://git.school.org/alice/one\n"
            "Project 2: https://git.school.org/bob/two\n"
        )
        emails = ["alice@example.org", "bob@example.org"]
        self.assertIsNone(match_candidate_email(resume, emails))


    def test_match_candidate_email_github_noreply(self):
        resume = (
            "Code: mygit.internal.net/maya-dev/service\n"
            "Tools: https://mygit.internal.net/maya-dev/cli\n"
        )
        emails = [
            "123456+maya-dev@users.noreply.github.com",
            "other@users.noreply.github.com",
        ]
        self.assertEqual(
            match_candidate_email(resume, emails),
            "123456+maya-dev@users.noreply.github.com",
        )
    def test_biggest_commit_ignores_pure_renames(self):
        pkg_dir = Path(self.repo_dir) / "pkg"
        pkg_dir.mkdir()
        self._git("mv", "hello.py", "pkg/hello.py")
        self._commit("move hello into pkg", "2026-06-01T10:30:00+05:30")

        commits = read_commits(self.repo_dir)
        self.assertEqual(commits[0].lines_changed, 0)

        big = biggest_commit_stats(commits)
        # Commit 1 = 3 lines, Commit 2 = 4 lines, Commit 3 (rename) = 0 lines -> 4/7
        self.assertEqual(big["biggest_lines"], 4)
        self.assertEqual(big["biggest_share"], round(4 / 7, 3))

if __name__ == "__main__":
    unittest.main()