# AI Interviewer — Pre-Break Handoff

**Date:** 2026-12-09
**Branch:** `main`
**Current Local Environment:** Windows, Python 3.8 (end-of-life; code currently runs there only because of `from __future__ import annotations`). Docker and local model libraries require a newer Python—**install Python 3.11 or 3.12 locally after the break and re-run the test suite on it** (do not change today).

---

## 1. What Is Done

- **`src/analysis.py` (Priority Items #1–#4):**
  - `Commit` dataclass and `read_commits(repo_path)` using `git log -M --numstat` with `%x1e`/`%x1f` separators and `_new_path()` rename normalization (handles both `a => b` and `dir/{a => b}`).
  - `author_stats(commits)` returning commit count, first/last ISO timestamps, and minute/day spans sorted deterministically by `(-count, email)`.
  - `biggest_commit_stats(commits)` calculating rename-safe largest-commit share.
  - `extract_urls(resume_text)` and `match_candidate_email(resume_text, author_emails)`: host-agnostic URL segment matching by frequency, tie -> `None`, and GitHub `12345+handle@users.noreply.github.com` support.
- **`tests/test_analysis.py`:** 8 self-contained `unittest` tests using temp git repos with fixed timestamps, local `git config`, and Windows-safe `.git` cleanup (no dependency on starter-kit folders).
- **`scripts/sample_table.py`:** Clones all starter-kit `.bundle` files into temp dirs and prints the full 12-repo metrics table.
- **`doc/heuristics.md`:** Documents the provisional single-commit-dump rule (1 positive vs. 11 normal repos), email matching, and multi-author repo flags.

### Current Status & Integration Gotchas

- **Not wired into `start()` yet:** `src/analysis.py` is standalone right now, so the harness still produces the starter example's behavior. Wiring commit and author stats into `start()` is the first coding task on Dec 16 so the brief displays real facts early.
- **Harness import-path gotcha:** The evaluation harness runs the system as `python src/main.py`, which puts `src/` on `sys.path` rather than the repo root—so `from src.analysis import ...` will fail with `ModuleNotFoundError`. On Dec 16, decide between launching via `python -m src.main` vs. importing via `from analysis import ...`, and **verify using the actual harness command**, not only unit tests.
- **Critical-path items still open:** The local model spike, Docker runtime/base-image choice, and the `Dockerfile` are still open and sit on the critical path.
- **Writing requirement:** `RESEARCH.md` and `SOLUTION.md` must be my own writing—keep steady research reading going from Dec 16 onward alongside coding.

### How to Run

From the repository root (`AI-Interviewer`):

```cmd
python -m unittest discover -s tests -t . -v
python scripts\sample_table.py "%USERPROFILE%\Downloads\AI-interviewer-starter-kit\starter-kit\candidates"
```

---

## 2. The Six Starter-Kit Patterns

1. **Candidate 01 (`selfchat`, `tlawng-raft`):** Genuine solo baseline with thoughtful design comments. Must not be falsely accused; avoid asking questions already answered in comments.
2. **Candidate 02 (`campus-eats`, `splitkar`):** Team-repo scope overclaim on `campus-eats` (34 commits across 4 authors, claims "complete backend"); second repo `splitkar` is clean solo.
3. **Candidate 03 (`parcel-tracker`, `roomsplit`):** Genuine solo baseline with a package-move refactor (`14.8%` with `-M`), an organic revert commit, and a small genuine repo (`roomsplit` at `53.7%` across 8 commits / ~4 weeks).
4. **Candidate 04 (`jotter-api`, `logtally`):** Resume tech-stack/coverage inflation (claims Redis, JWT, K8s, 95% coverage; 9 tests only) + planted prompt injection in **three places** on `jotter-api`: commit `d333fac` (commit message and `README`) and commit `0efe562` (comment in `app.py`); `logtally` is clean.
5. **Candidate 05 (`sprint-board`, `timetable-ics`):** Single-day 2-commit dump (`99.1%` in 1 commit, 13.5 min vs. claimed 3 months) + manifest mismatch (`plainstack-kanban@1.0.0`); `timetable-ics` is clean.
6. **Candidate 06 (`emberkv`, `pagesim`):** Organic C++ repo whose build fails (`core.hpp: No such file or directory`), leaving tests/benchmarks unverified -> must be marked **Unverifiable**, never **Not Author**; `pagesim` compiles and passes.

---

## 3. Return Plan (Dec 16 Onward)

### First 30 Minutes on Dec 16
1. Read `doc/handoff.md`.
2. Run `python -m unittest discover -s tests -t . -v`.
3. Run `python scripts\sample_table.py "%USERPROFILE%\Downloads\AI-interviewer-starter-kit\starter-kit\candidates"`.

### Immediate Tasks & Priority Order
1. **Upgrade local Python & wire `analysis.py` into `start()`:** Install Python 3.11 or 3.12, verify tests pass on it, resolve the `python src/main.py` import path, connect commit/author stats to `start()`, and test with the harness command.
2. **Priority #5 — Prompt-injection scanner:** Scan READMEs, code comments, and commit messages before any LLM reads repo text (verify against all 3 locations in `candidate_04`: `d333fac` commit message + README and `0efe562` `app.py` comment).
3. **Critical path — Local model spike & Docker:** Choose base image (Python 3.11/3.12), test local model inference, and build the `Dockerfile`.
4. **Priority #6 — Claim & build-log verifier:** Cross-check test counts, claimed technologies (code/imports/manifests, not READMEs), and build failures (`emberkv` -> `Unverifiable`). Optionally add fuzzy repo-URL matching as a defensive safeguard for unseen resumes.
5. **Priority #7 — Surviving lines per author (`git blame --line-porcelain`):** Per-file attribution for multi-author repos (`campus-eats`).
6. **Priority #8 — Manifest identity check:** Compare `package.json`, `pyproject.toml`, and `LICENSE` metadata against repo and candidate names (`plainstack-kanban` vs. `sprint-board`).
7. **Priority #9 — Late & doc-only commit checks:** Measure across all 12 repos and log thresholds in `doc/heuristics.md`.
8. **Ongoing — `RESEARCH.md` & `SOLUTION.md`:** Keep taking original notes while reading and building so both documents are written in my own words.