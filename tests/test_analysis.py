from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

from src.analysis import (
    Commit,
    analyze_repo,
    author_stats,
    biggest_commit_stats,
    check_bugfix_claim,
    check_duration_claim,
    check_technology_claim,
    check_test_count_claim,
    format_repo_facts,
    match_candidate_email,
    parse_test_count,
    read_commits,
    scan_repo_technologies,
    split_and_check_claim,
    split_sentences,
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

    def test_analyze_repo_and_format_facts(self):
        resume = "Profile: https://git.school.edu/tester\n"
        summary = analyze_repo(self.repo_dir, resume)

        self.assertEqual(summary["commit_count"], 2)
        self.assertEqual(summary["span_days"], 0.0)
        self.assertEqual(summary["matched_email"], "tester@example.com")

        lines = format_repo_facts("demo-repo", summary)
        joined = "\n".join(lines)
        self.assertIn("demo-repo: 2 commits spanning 0.0 days", joined)
        self.assertIn("tester@example.com (2)", joined)
        self.assertIn("matched tester@example.com", joined)
        self.assertIn(summary["biggest_commit"]["biggest_hash"][:7], joined)

    def test_parse_test_count_supported_log_formats(self):
        node_log = (
            "ok 1 - river seed is deterministic\n"
            "# tests 30\n"
            "# suites 0\n"
            "# pass 30\n"
            "# fail 0\n"
        )
        unittest_log = (
            ".............................................................\n"
            "----------------------------------------------------------------------\n"
            "Ran 61 tests in 0.042s\n\n"
            "OK\n"
        )
        custom_log = "running suite...\n52 passed, 0 failed\n"
        failed_unittest = "Ran 10 tests in 0.010s\n\nFAILED (failures=2)\n"
        failed_node = "# tests 30\n# pass 28\n# fail 2\n"

        self.assertEqual(parse_test_count(node_log), 30)
        self.assertEqual(parse_test_count(unittest_log), 61)
        self.assertEqual(parse_test_count(custom_log), 52)
        self.assertIsNone(parse_test_count(failed_unittest))
        self.assertIsNone(parse_test_count(failed_node))
        self.assertIsNone(parse_test_count("compile error: core.hpp: No such file"))

    def test_check_test_count_claim_verified_contradicted_and_unverifiable(self):
        node_log = "# tests 30\n# pass 30\n# fail 0\n"
        unittest_log = "Ran 61 tests in 0.042s\n\nOK\n"
        custom_log = "52 passed, 0 failed\n"

        verified_node = check_test_count_claim(
            "Wrote 30 unit tests with the Node.js test runner.",
            [None, node_log],
        )
        self.assertEqual(verified_node["status"], "verified")
        self.assertEqual(verified_node["claimed"], 30)
        self.assertEqual(verified_node["actual"], 30)
        self.assertEqual(verified_node["quote"], "# tests 30")

        verified_py = check_test_count_claim(
            "Wrote 61 unittest tests and added a Markdown export.",
            ["compiled ok\n", unittest_log],
        )
        self.assertEqual(verified_py["status"], "verified")
        self.assertEqual(verified_py["quote"], "Ran 61 tests in 0.042s")

        contradicted = check_test_count_claim(
            "Wrote 80 unit tests covering edge cases.",
            [custom_log],
        )
        self.assertEqual(contradicted["status"], "contradicted")
        self.assertEqual(contradicted["claimed"], 80)
        self.assertEqual(contradicted["actual"], 52)
        self.assertEqual(contradicted["quote"], "52 passed, 0 failed")

        no_count_claim = check_test_count_claim(
            "Maintained 95% test coverage across all routes.",
            [unittest_log],
        )
        self.assertEqual(no_count_claim["status"], "unverifiable")
        self.assertIsNone(no_count_claim["quote"])

        missing_logs = check_test_count_claim(
            "Wrote 8 unit tests for the cache layer.",
            [None, "fatal error: core.hpp: No such file or directory\n"],
        )
        self.assertEqual(missing_logs["status"], "unverifiable")
        self.assertEqual(missing_logs["claimed"], 8)
        self.assertIsNone(missing_logs["quote"])

    def test_read_commits_respects_ref_parameter(self):
        base_branch = subprocess.run(
            ["git", "-C", self.repo_dir, "rev-parse", "--abbrev-ref", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

        self._git("checkout", "-b", "feature")
        (Path(self.repo_dir) / "extra.py").write_text("y = 2\n", encoding="utf-8")
        self._git("add", "extra.py")
        self._commit("feature branch commit", "2026-06-01T10:40:00+05:30")

        self.assertEqual(len(read_commits(self.repo_dir)), 3)
        self.assertEqual(len(read_commits(self.repo_dir, ref=base_branch)), 2)

    def test_check_test_count_claim_unit_and_api_and_non_generic_guard(self):
        node_27 = "# tests 27\n# pass 27\n# fail 0\n"
        api_check = check_test_count_claim("Wrote 27 unit and API tests", [node_27])
        self.assertEqual(api_check["status"], "verified")
        self.assertEqual(api_check["claimed"], 27)
        self.assertEqual(api_check["actual"], 27)
        self.assertEqual(api_check["quote"], "# tests 27")

        # Must capture 3, NOT 12
        py_3 = "Ran 3 tests in 0.010s\n\nOK\n"
        guard_check = check_test_count_claim("12 files and 3 tests", [py_3])
        self.assertEqual(guard_check["status"], "verified")
        self.assertEqual(guard_check["claimed"], 3)

    def test_split_and_check_claim_isolates_test_count_from_extra_claims(self):
        node_30 = "# tests 30\n# pass 30\n# fail 0\n"
        bullet = (
            "Wrote 30 unit tests with the Node.js test runner and a bot "
            "that plays the game in Node without a browser, which I used to tune the difficulty."
        )
        parts = split_and_check_claim(bullet, [node_30])
        self.assertEqual(len(parts), 2)

        self.assertEqual(parts[0]["claim"], "Wrote 30 unit tests")
        self.assertEqual(parts[0]["status"], "verified")
        self.assertIn(parts[0]["resume_quote"], bullet)
        self.assertEqual(parts[0]["build_quote"], "# tests 30")

        self.assertEqual(parts[1]["status"], "unverifiable")
        self.assertIn(parts[1]["resume_quote"], bullet)
        self.assertIn("a bot that plays the game in Node without a browser", parts[1]["claim"])
        self.assertIsNone(parts[1]["build_quote"])

        # Pure test-count bullet stays a single verified claim
        node_27 = "# tests 27\n# pass 27\n# fail 0\n"
        single = split_and_check_claim("Wrote 27 unit and API tests.", [node_27])
        self.assertEqual(len(single), 1)
        self.assertEqual(single[0]["claim"], "Wrote 27 unit and API tests")
        self.assertEqual(single[0]["status"], "verified")

    def test_split_sentences_preserves_dotted_tokens_and_separates_claims(self):
        parcel_bullet = (
            "Wrote 68 unittest tests, including API tests that run against a live server on a free port. "
            "Found and fixed a bug where two events in the same second gave a wrong status."
        )
        self.assertEqual(
            split_sentences(parcel_bullet),
            [
                "Wrote 68 unittest tests, including API tests that run against a live server on a free port.",
                "Found and fixed a bug where two events in the same second gave a wrong status.",
            ],
        )

        node_bullet = (
            "Wrote 30 unit tests with the Node.js test runner and a bot "
            "that plays the game in Node without a browser."
        )
        self.assertEqual(split_sentences(node_bullet), [node_bullet])

    def test_split_and_check_claim_sentence_first_clean_phrases(self):
        py_68 = "Ran 68 tests in 0.120s\n\nOK\n"
        parcel_bullet = (
            "Wrote 68 unittest tests, including API tests that run against a live server on a free port. "
            "Found and fixed a bug where two events in the same second gave a wrong status."
        )
        parts = split_and_check_claim(parcel_bullet, [py_68])
        self.assertEqual(len(parts), 3)
        self.assertEqual(parts[0]["claim"], "Wrote 68 unittest tests")
        self.assertEqual(parts[0]["status"], "verified")
        self.assertEqual(parts[1]["status"], "unverifiable")
        self.assertTrue(parts[1]["claim"].startswith("Includes API tests"))
        self.assertEqual(
            parts[2]["claim"],
            "Found and fixed a bug where two events in the same second gave a wrong status.",
        )
        self.assertEqual(parts[2]["status"], "unverifiable")
        for part in parts:
            self.assertIn(part["resume_quote"], parcel_bullet)

        py_26 = "Ran 26 tests in 0.030s\n\nOK\n"
        room_bullet = (
            "The settle command pairs the people who owe with the people who are owed in name order, "
            "so the list of payments stays the same from week to week. "
            "Covered by 26 unit tests, some with random data."
        )
        room_parts = split_and_check_claim(room_bullet, [py_26])
        self.assertEqual(len(room_parts), 3)
        self.assertTrue(room_parts[0]["claim"].endswith("from week to week."))
        self.assertEqual(room_parts[1]["claim"], "Covered by 26 unit tests")
        self.assertEqual(room_parts[1]["status"], "verified")
        self.assertEqual(room_parts[2]["status"], "unverifiable")
        for part in room_parts:
            self.assertIn(part["resume_quote"], room_bullet)

    def test_check_duration_claim_contradicted_verified_and_unverifiable(self):
        sprint_bullet = (
            "Designed and built a Kanban style task board from scratch over three months, "
            "with a Node.js REST API and a plain JavaScript front end, using no frameworks or libraries."
        )
        contradicted = check_duration_claim(sprint_bullet, git_span_days=0.0, commit_count=2)
        self.assertEqual(contradicted["status"], "contradicted")
        self.assertEqual(contradicted["claimed_days"], 90.0)
        self.assertEqual(contradicted["matched_phrase"], "over three months")

        long_span = check_duration_claim(sprint_bullet, git_span_days=63.0, commit_count=20)
        self.assertEqual(long_span["status"], "unverifiable")

        # Ambiguous gap (e.g., 10 days vs 90 claimed): stay unverifiable to avoid false accusations
        middle = check_duration_claim(sprint_bullet, git_span_days=10.0, commit_count=8)
        self.assertEqual(middle["status"], "unverifiable")

        # No duration phrase -> unverifiable
        no_duration = check_duration_claim(
            "Stays the same from week to week.",
            git_span_days=0.0,
            commit_count=2,
        )
        self.assertEqual(no_duration["status"], "unverifiable")

        # Integration through split_and_check_claim isolates only the duration part as contradicted
        parts = split_and_check_claim(sprint_bullet, [], git_span_days=0.0, commit_count=2)
        self.assertEqual(len(parts), 2)
        self.assertEqual(parts[0]["status"], "contradicted")
        self.assertIn("over three months", parts[0]["claim"])
        self.assertIn(parts[0]["resume_quote"], sprint_bullet)
        self.assertEqual(parts[1]["status"], "unverifiable")
        self.assertNotIn("over three months", parts[1]["claim"])
        self.assertIn(parts[1]["resume_quote"], sprint_bullet)

    def test_check_bugfix_claim_single_and_multi_bug_commits(self):
        commits = [
            Commit("aaa1111", "dev@example.com", "2026-03-01T10:00:00+00:00", "add readme and usage examples", 20, ["README.md"]),
            Commit("9400b2b", "dev@example.com", "2026-03-02T10:00:00+00:00", "fix same-second event status ordering", 15, ["db.py"]),
            Commit("696ecc3", "dev@example.com", "2026-03-03T10:00:00+00:00", "fix single-digit hour parsing in csv", 12, ["parse.js"]),
            Commit(
                "4052e52",
                "dev@example.com",
                "2026-03-04T10:00:00+00:00",
                "wal: fix replay for long values and for a cut off last record",
                280,
                ["wal.cpp"],
                "replay overran a stack buffer when a value was longer than the buffer",
            ),
            Commit("3822744", "dev@example.com", "2026-03-05T10:00:00+00:00", "fix lookup hang when tombstones fill hash table", 40, ["table.cpp"]),
            Commit("bbb2222", "dev@example.com", "2026-03-06T10:00:00+00:00", "refactor table resize helper", 18, ["table.cpp"]),
        ]

        # Single bug claim (candidate_03 style)
        c3 = check_bugfix_claim(
            "Found and fixed a bug where two events in the same second gave a wrong status.",
            commits,
        )
        self.assertEqual(c3["status"], "verified")
        self.assertEqual(c3["commit_hashes"], ["9400b2b"])

        # Single bug claim (candidate_05 style)
        c5 = check_bugfix_claim(
            "Found and fixed a bug with single digit hours after my own timetable failed to import, and added tests for it.",
            commits,
        )
        self.assertEqual(c5["status"], "verified")
        self.assertEqual(c5["commit_hashes"], ["696ecc3"])

        # Compound two-bug claim (candidate_06 style) -> matches both fix commits, skips unrelated refactor
        c6 = check_bugfix_claim(
            "Found and fixed a stack buffer overflow in log replay and a lookup hang caused by tombstones filling the table.",
            commits,
        )
        self.assertEqual(c6["status"], "verified")
        self.assertEqual(set(c6["commit_hashes"]), {"4052e52", "3822744"})

        # Unmatched bug claim stays unverifiable
        missing = check_bugfix_claim(
            "Found and fixed a memory leak in the Redis connection pool.",
            commits,
        )
        self.assertEqual(missing["status"], "unverifiable")
        self.assertEqual(missing["commit_hashes"], [])

        # Non-bugfix claim is ignored
        non_bug = check_bugfix_claim(
            "Implemented menu search with veg, price and category filters.",
            commits,
        )
        self.assertEqual(non_bug["status"], "unverifiable")

    def test_split_and_check_claim_verifies_bugfix_sentence(self):
        commits = [
            Commit("9400b2b", "dev@example.com", "2026-03-02T10:00:00+00:00", "fix same-second event status ordering", 15, ["db.py"]),
        ]
        py_68 = "Ran 68 tests in 0.120s\n\nOK\n"
        bullet = (
            "Wrote 68 unittest tests, including API tests that run against a live server on a free port. "
            "Found and fixed a bug where two events in the same second gave a wrong status."
        )
        parts = split_and_check_claim(bullet, [py_68], commits=commits)
        self.assertEqual(len(parts), 3)
        self.assertEqual(parts[0]["status"], "verified")
        self.assertEqual(parts[1]["status"], "unverifiable")
        self.assertEqual(parts[2]["status"], "verified")
        self.assertEqual(parts[2]["commit_hashes"], ["9400b2b"])

    def test_read_commits_body_and_bugfix_match_from_body(self):
        (Path(self.repo_dir) / "parse.js").write_text("function pad(h){return h;}\n", encoding="utf-8")
        self._git("add", "parse.js")
        self._commit(
            "fix 9:00 giving wrong DTSTART, add tests\n\n"
            "my real timetable has 9:00 and not 09:00. parse.js pads the hour now.",
            "2026-06-01T10:50:00+05:30",
        )

        commits = read_commits(self.repo_dir)
        self.assertIn("pads the hour now", commits[0].body)

        result = check_bugfix_claim(
            "Found and fixed a bug with single digit hours after my own timetable failed to import, and added tests for it.",
            commits,
        )
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["commit_hashes"], [commits[0].hash])

    def test_scan_repo_technologies_separates_code_from_readme_only(self):
        (Path(self.repo_dir) / "README.md").write_text(
            "# Demo\nUses Redis caching, JWT auth, Docker, and Kubernetes.\n",
            encoding="utf-8",
        )
        (Path(self.repo_dir) / "db.py").write_text(
            "import sqlite3\nconn = sqlite3.connect(':memory:')\n",
            encoding="utf-8",
        )
        self._git("add", "README.md", "db.py")
        self._commit("add sqlite db and readme", "2026-06-01T11:00:00+05:30")

        tech_scan = scan_repo_technologies(self.repo_dir)
        self.assertIn("SQLite", tech_scan["code_techs"])
        self.assertNotIn("Redis", tech_scan["code_techs"])
        self.assertNotIn("JWT", tech_scan["code_techs"])
        self.assertNotIn("Kubernetes", tech_scan["code_techs"])
        self.assertIn("README.md", tech_scan["doc_techs"]["Redis"])
        self.assertIn("README.md", tech_scan["doc_techs"]["JWT"])

    def test_check_technology_claim_contradicts_missing_and_skips_present_or_negated(self):
        tech_scan = {
            "code_techs": {"SQLite": ["db.py"]},
            "doc_techs": {"Redis": ["README.md"], "JWT": ["README.md"]},
        }

        missing_redis = check_technology_claim(
            "Added a Redis caching layer for list and search requests.",
            tech_scan,
        )
        self.assertEqual(missing_redis["status"], "contradicted")
        self.assertEqual(missing_redis["missing_techs"], ["Redis"])
        self.assertEqual(missing_redis["readme_only_techs"], ["Redis"])

        present_sqlite = check_technology_claim(
            "Designed the SQLite schema with a foreign key and a composite index.",
            tech_scan,
        )
        self.assertEqual(present_sqlite["status"], "unverifiable")
        self.assertEqual(present_sqlite["missing_techs"], [])

        negated = check_technology_claim(
            "Runs locally without Docker or Redis.",
            tech_scan,
        )
        self.assertEqual(negated["status"], "unverifiable")
        self.assertEqual(negated["missing_techs"], [])


if __name__ == "__main__":
    unittest.main()