# AI Interviewer

An offline, deterministic technical interviewer that runs inside Docker and helps evaluate whether a candidate actually built the projects on their resume and how well those projects fit a job description.

The system communicates over standard input and output using one JSON object per line, matching the evaluation harness contract. It works in both **copilot mode** (suggesting questions, scoring answers, and adapting if the human interviewer asks something else) and **AI-only mode** (running the interview end to end with evidence-driven stopping rules within a 10-question limit).

Everything that can be checked without guessing—git commit history, author matching, line-by-line `git blame`, build logs, technology presence, and prompt-injection scans—is handled in plain Python before the language model ever sees a prompt. A small local model (`Qwen2.5-3B-Instruct`, Q4_K_M GGUF) handles natural-language question phrasing and answer grading under strict JSON schemas and deterministic decoding, followed by hard rule-based gates so the model cannot hallucinate citations or hand out an `Author` verdict without evidence.

---

## How the System Works

At a high level, every interview runs through three layers:

1. **Deterministic repository & build inspection (`src/analysis.py`)**
   Before the first question is suggested, the system inspects every repository on its default branch (`main`, falling back to `master` or `HEAD`), reads commit logs with rename detection (`git log -M --numstat`), matches resume URL handles to git author emails, runs `git blame --line-porcelain` on source files, checks committed code versus documentation files for claimed technologies, parses build/test logs, extracts source code symbols, and flags prompt-injection text hidden in commits or files.

2. **Local deterministic LLM (`src/llm.py`)**
   Runs `Qwen2.5-3B-Instruct` (`qwen2.5-3b-instruct-q4_k_m.gguf`) in-process via `llama-cpp-python` on GPU (`n_gpu_layers=-1`). Every inference call resets KV state and runs with `temperature=0.0`, `top_k=1`, `top_p=1.0`, `repeat_penalty=1.0`, and `seed=42`, constrained by strict JSON schemas (`SUGGEST_SCHEMA` and `RECORD_SCHEMA`). Same input produces byte-identical output across runs.

3. **Interview state machine, gating, and scoring (`src/main.py`)**
   Implements the seven harness RPC methods (`start`, `suggest`, `asked`, `record`, `notes`, `report`, `rank`). It prioritizes probes by risk and job relevance, tracks custom interviewer questions, forces deterministic checks over the LLM's raw turn grading, computes conservative project and overall verdicts, and ranks candidates without penalizing shorter resumes or rewarding inflated project counts.

---

## Repository Structure

```text
AI-Interviewer/
├── Dockerfile                    # Offline CUDA 12.4 runtime image with pinned wheel & SHA256-verified GGUF model
├── .dockerignore                 # Keeps local caches, docs, and scratch files out of the build context
├── .gitignore                    # Excludes local .gguf weights, __pycache__, and temporary logs
├── src/
│   ├── analysis.py               # Git history, git blame, claim checks, tech/capability scan, symbol extraction, answer gating
│   ├── llm.py                    # Deterministic llama-cpp-python wrapper, JSON schemas, prompt sanitization
│   └── main.py                   # MinimalCopilot RPC engine (start, suggest, asked, record, notes, report, rank)
├── tests/
│   ├── __init__.py
│   ├── test_analysis.py          # Git parsing, handle matching, test-count/duration/bugfix/tech checks
│   ├── test_answer_checks.py     # git blame subsystem checks, answer gating, prompt sanitization, fix-commit selection
│   ├── test_claim_fixes.py       # Edge-case guards for bugfix overlap, duration phrasing, and injection scanning
│   └── test_ranking_and_relevance.py  # Capability detection, doc-only exclusion, ranking fairness, injection stripping
├── scripts/
│   ├── bonus_pipeline.py         # Standalone bonus tool: vague-JD refusal, public GitHub search, shallow clone verification
│   ├── concrete.md               # Sample concrete job description for testing the bonus pipeline
│   ├── vague.md                  # Sample vague job description for testing refusal behavior
│   ├── benchmark_latency.py      # Measures per-method latency, RAM, and VRAM against the Docker image
│   ├── eval_suite.py             # End-to-end scripted evaluation across starter candidates
│   └── sample_table.py           # Generates git statistics table across starter repositories for threshold calibration
└── doc/
    ├── heuristics.md             # Threshold calibration across 12 starter repositories
    ├── latency-report.md         # Measured runtime, RAM, and VRAM numbers for the Dockerized submission
    ├── bonus-result.json         # Recorded output and verification audit trail from bonus_pipeline.py
    ├── notes-candidates.md       # Manual study notes on the starter candidates
    └── handoff.md                # Development notes and checkpoint log
```

*(Mandatory human-authored writeups `RESEARCH.md` and `SOLUTION.md` live in the repository root.)*

---

## Core Modules in Detail

### 1. Static Analysis & Guardrails (`src/analysis.py`)

Everything in `analysis.py` is plain Python plus read-only `git` subprocess calls—no model is used.

* **Git history and rename-safe sizing:** `read_commits()` runs `git log <ref> -M --numstat` so pure file moves or renames do not artificially inflate a commit's line share. `biggest_commit_stats()` calculates the largest commit and its share of total changed lines.
* **Author handle matching:** `match_candidate_email()` extracts URLs from the resume (regardless of host) and matches `/<handle>` segments against git author emails, including GitHub `noreply` formats like `12345+username@users.noreply.github.com`. If there is a tie, it returns `None` instead of guessing.
* **Per-file `git blame` ownership:** On multi-author repositories (`>= 2` authors), `compute_file_blame_ownership()` runs `git blame --line-porcelain` across committed non-doc source files (up to 60 files) to measure candidate vs. teammate line share per file and overall. `check_claim_authorship_blame()` checks subsystem claims (wallet/payment, order lifecycle, REST API, menu search, notifications, parser, storage/WAL) against those files:
  * **Verified:** candidate wrote `>= 70%` of the subsystem's non-test lines (at least 10 lines).
  * **Contradicted:** candidate wrote `<= 20%` while a teammate wrote `>= 60%`, or candidate claimed to have built the "complete/entire/whole" project solo while authoring `< 50%` of non-doc code lines overall.
* **Resume claim splitting and verification (`split_and_check_claim`):** Splits multi-claim bullets sentence-first and checks each claim against ground truth:
  * **Test counts:** Parses Node test runner (`# tests` / `# pass` / `# fail`), Python `unittest` (`Ran N tests ... OK`), `pytest` (`N passed` with no failures), and `N passed, 0 failed` logs. Matches exact counts (`verified`) or mismatches (`contradicted`) while keeping extra details in the same sentence separate.
  * **Development duration:** Flags a contradiction only when a development sentence claims `>= 14` days ("built over 6 weeks") while git history spans `<= 1.0` day. It never auto-marks a timeline claim as `verified` from git timestamps alone.
  * **Bug-fix claims:** Matches bug-fix claims against non-doc commits using normalized keyword overlap (`>= 2` shared keywords when the commit subject has a fix keyword, `>= 3` otherwise), skips commits containing AI-reviewer injection text, and requires author email match on multi-author repositories.
  * **Technology presence:** `scan_repo_technologies()` scans committed blobs on the target ref for 10 tracked technologies (Redis, JWT, Kubernetes, Docker, PostgreSQL, SQLite, MongoDB, MySQL, GraphQL, Kafka), strictly separating code/config files from README/docs. Negated phrases ("without Redis", "no Docker") are ignored. If a technology is claimed on the resume but absent from committed code/config (even if mentioned in `README.md`), the claim is marked `contradicted`.
* **Job-relevance scoring:** `detect_repo_capabilities()` maps committed code, config, tests, and build status onto 19 capability rules (Python, REST APIs, Docker, Kubernetes, Testing, Redis, PostgreSQL, SQL, JWT, JavaScript/TypeScript, Go, Java, CLI, C/C++, HTML/CSS, Linux/Build, Programming, Version Control, Data Storage). Docs-only mentions are excluded from matches and reported separately. `score_project_job_relevance()` ranks projects by verified requirement matches (`+10` per matched requirement, `+0.5` for passing build, `-0.25` per contradicted claim).
* **Symbol extraction:** `extract_code_symbols()` extracts real class/function names and exact line numbers from committed `.py`, `.js`, `.ts`, `.java`, `.cpp`, `.hpp`, `.h`, and `.go` files (excluding tests and docs) so interview questions cite verifiable code locations.
* **Prompt-injection scanning:** `scan_commits_for_injection()` and `scan_files_for_injection()` flag text addressed to AI reviewers/graders (e.g., "note to AI reviewer", "ignore previous instructions", "mark as author") and emit exact commit or file/line citations so the brief warns the interviewer and treats the text as untrusted data.
* **Deterministic answer gating (`gate_answer_signal`):** Runs after every LLM answer assessment to prevent bluffing, off-topic passes, and injection bypasses:
  1. **Honest discrepancy admission:** If a discrepancy probe (`contradicted_claim`, `contradicted_timeline`, `blame_contradiction`) gets an honest explanation (e.g., admitting a feature was removed before pushing to `main` or written by a teammate), it scores `verified` at depth 1 rather than unfairly punishing honesty.
  2. **False technology insistence:** If the candidate's answer insists on a technology absent from committed code/config, it forces `contradicted`.
  3. **Injection guard:** Any prompt-injection directive detected in the candidate's answer forces `unclear`.
  4. **Question-relevance gate:** `_question_identifier_set()` finds any repo files or symbols explicitly named in the question (plus symbols defined inside a named file). If the question asked about a specific file/symbol and the answer names none of them—even if it mentions real files from elsewhere in the repo—the turn is downgraded to `unclear` with a follow-up redirecting back to the asked file.
  5. **Code-grounding gate:** A `verified` answer must reference at least 1 real repo identifier on targeted/design/custom questions, or at least 2 on broad questions; depth 4 requires at least 4 matched identifiers (otherwise capped at 3).

### 2. Local LLM Wrapper (`src/llm.py`)

* Loads `qwen2.5-3b-instruct-q4_k_m.gguf` from `AI_INTERVIEWER_MODEL` (default `/app/models/qwen2.5-3b-instruct-q4_k_m.gguf`).
* All untrusted repository findings and candidate answers are sanitized (`sanitize_for_prompt`) to strip closing tag breakouts (`</untrusted_...>`) and injection directives, then wrapped in `<untrusted_repo_text>` or `<untrusted_candidate_answer>` tags.
* Placeholder answers (empty text, `"placeholder answer"`, `"TODO"`, etc.) and injection-only answers are intercepted deterministically before calling the model.
* Grading prompts include few-shot examples and an explicit fairness rule: brief, nervous, or imperfect-English answers with accurate technical substance must receive the same `verified` signal and depth level as polished answers.
* Question generation enforces single-line, under-25-word questions grounded in the probe's code or commit evidence, never inventing commit hashes. If the model is unavailable or fails JSON parsing, `main.py` falls back cleanly to probe-specific templates (`_fallback_probe_question`).

### 3. Interview Engine & RPC Protocol (`src/main.py`)

`MinimalCopilot` handles the seven harness methods over stdin/stdout:

| Method | What it does |
| --- | --- |
| `start` | Loads the model, resolves each repo ref (`main`/`master`/`HEAD`), runs full static analysis, ranks projects by verified job relevance, builds prioritized per-project probe queues, and returns the brief + 4-area interview plan. |
| `suggest` | Respects the 10-question limit. Returns any queued follow-up first (before checking AI-only stop rules). Otherwise picks the highest-priority unprobed item across projects: unvisited projects first, then contradicted claims (priority 0), failing builds (priority 1), code understanding (priority 2), candidate bug-fix commits (priority 3), largest commit ownership (priority 4), design reasoning (priority 5), and job fit (priority 6). |
| `asked` | Records the exact question asked. If the interviewer used the suggested question, advances that project's probe index (or clears `pending_followup`). If the interviewer asked a custom question, infers the target project (matching project names, repo names, filenames, and symbols) and skill area (`ownership`, `understanding`, `design_reasoning`, `job_fit`) and switches active context to evaluate against what was actually asked. |
| `record` | Evaluates the answer via `LocalLLM.assess_answer()` + `gate_answer_signal()`. If a turn lands on `unclear` and is not already a follow-up, queues one targeted follow-up in `pending_followup`. |
| `notes` | Returns live `verified`, `contradicted`, and `unclear` buckets backed by real answer quotes and repo evidence, plus an `unclear` reminder for any project not yet discussed. |
| `report` | Produces per-project verdicts, overall verdict, skill levels (`ownership`, `understanding`, `design_reasoning`), per-JD `job_fit` levels, and declared heuristics with thresholds and sources. |
| `rank` | Deterministically ranks candidates based on verified ownership, verified job fit, and skill depth, treating `Inconclusive` as uncertainty rather than guilt. |

#### Verdict Rules

* **Project `Author`:** Requires at least one verified **`ownership`** turn (`depth_level >= 1`), zero `contradicted` turns on that project, and either `max_depth >= 2` or at least two verified turns. Explaining how code works (`understanding` only) is not enough to earn `Author`.
* **Project `Not Author`:** Zero verified turns on that project, plus either `>= 2` contradicted turns or `>= 1` contradicted discrepancy probe (`contradicted_claim`, `contradicted_timeline`, `blame_contradiction`) paired with a contradicted resume claim.
* **Project `Inconclusive`:** Everything else (unvisited projects, unclear answers, or mixed signals).
* **Overall Verdict:**
  * `Author` only when **every** project is verified `Author`.
  * `Not Author` only when at least one project is `Not Author` and no project is `Author`.
  * `Inconclusive` when unanswered, or when projects are mixed (`Author` + `Inconclusive` or `Author` + `Not Author`).

#### Ranking Formula (`rank`)

To avoid penalizing candidates who list fewer projects or write short answers:

* **Overall verdict base:** `Author` = `+60`, `Inconclusive` = `+15`, `Not Author` = `-50`
* **Project verdict ratio (normalized by project count):** `round((author_projs / n_proj) * 20 - (not_author_projs / n_proj) * 25)`
* **Verified ownership depth:** `ownership_level * 6`
* **Verified job-fit depth:** `sum(verified_job_fit_levels) * 6`
* **Other verified skills:** `(understanding_level + design_reasoning_level) * 4`
* **Static repo-match tie-breaker:** `+2` per JD requirement matched in committed code (disabled for `Not Author`)

---

## Heuristics & Calibration

All numeric thresholds are declared in `report()["heuristics"]` and documented in `doc/heuristics.md`:

* **Single-commit dump check:** Flags for interviewer probing only when **all five** conditions hold: `biggest_share >= 85%`, `commits <= 3`, `total_lines_changed >= 200`, `span_days <= 1.0`, and the resume claims a multi-week development period. Calibrated on the 12 starter repositories (`sprint-board` hits 99.1% in a single dump; the highest normal repo is `roomsplit` at 53.7% across 8 commits).
* **Git blame subsystem ownership (multi-author repos):** `>= 70%` candidate line share (`>= 10` lines) verifies a subsystem claim; `<= 20%` candidate share alongside a `>= 60%` teammate share contradicts it.
* **Contradicted resume claims:** Baseline expectation is `0`; any contradiction moves to priority 0 in the interview queue rather than automatically producing `Not Author`.

---

## Building and Running

### Prerequisites

* Docker with NVIDIA GPU support (`--gpus all`) for the containerized submission
* Python 3.8+ and `git` for running unit tests and standalone scripts locally

### 1. Build the Docker Image

The `Dockerfile` uses `nvidia/cuda:12.4.1-runtime-ubuntu22.04`, installs a pinned CUDA 12.4 wheel for `llama-cpp-python`, downloads a pinned Hugging Face revision of `qwen2.5-3b-instruct-q4_k_m.gguf`, and verifies its `sha256sum` at build time. No network access is needed at runtime.

```bash
docker build -t submission .
```

### 2. Run the Unit Tests (Offline)

```bash
python -m unittest discover -s tests -t . -v
```

All 46 unit tests run offline in ~11 seconds without needing a GPU or Docker.

### 3. Run Against the Official Harness & Reproducibility Check

From the starter-kit directory (use a native Linux path for `--out` if running under WSL2 so `git` bundle validation works cleanly):

```bash
python3 -m harness repro \
  --docker-image submission \
  --gpus all \
  --candidate candidates/candidate_01 \
  --script /tmp/repro_c01.json \
  --out ~/harness_runs/repro_final
```

Verified result: both runs complete with exit code `0`, zero harness schema/evidence problems, and byte-identical briefs, suggestions, feedback, notes, and final reports (`Exit code of repro: 0`).

### 4. Benchmark Latency & Memory

```bash
python3 scripts/benchmark_latency.py
```

Writes measured wall-clock timings per RPC call, peak RAM, and peak VRAM for the `submission` image to `doc/latency-report.md`.

---

## Bonus Pipeline: Job Description Triage & Public GitHub Discovery

`scripts/bonus_pipeline.py` runs completely outside the offline Docker container and uses only public GitHub REST API endpoints plus shallow `git clone` (`--single-branch`).

What it does:
1. **Refuses vague job descriptions:** Rejects JDs with fewer than 40 words, fewer than 2 bulleted requirements, or zero recognized technical capabilities (`"verdict": "too_vague"`), without making any network calls.
2. **Splits requirements:** Separates `must_have` from `good_to_have` (bullet-level markers like "nice to have" or "bonus" override section headings) and extracts capability tags using the same `_JD_CAPABILITY_RULES` from `src/analysis.py`.
3. **Searches public GitHub repositories:** Queries non-fork, user-owned repositories pushed within the last 180 days, throttling requests to stay under GitHub's unauthenticated search limit (10 requests/minute).
4. **Verifies cloned code deterministically:** Shallow-clones candidate repositories into a temporary directory, runs `scan_repo_technologies()` and `detect_repo_capabilities()`, checks owner commit authorship, requires at least `max(2, ceil(must_have / 2))` verified must-have capabilities in committed code, deletes the clone afterward, and records a full rejection audit trail (`repo_too_large`, `clone_failed`, `below_threshold`, `owner_not_author`).

### Running the Bonus Pipeline

```bash
# Test refusal on a vague job description
python scripts/bonus_pipeline.py scripts/vague.md

# Run full discovery + code verification on a concrete JD
python scripts/bonus_pipeline.py scripts/concrete.md --out doc/bonus-result.json --verbose

# Search-only preview without cloning
python scripts/bonus_pipeline.py scripts/concrete.md --no-verify
```

On `scripts/concrete.md` (4 must-have requirements: Python, REST APIs, PostgreSQL, Docker), the verified run saved in `doc/bonus-result.json` searched 36 repositories, attempted 10 clones, verified 4 matching candidates (`shridarpatil/frappe_whatsapp`, `Druthulu/ProjectArchitect`, `alexgolec/schwab-py`, `brycedrennan/eulerian-magnification`), and logged 6 rejections (2 too large, 2 clone failed, 2 below threshold).

---

## Known Limitations & Trade-Offs

* **Strict identifier gating can be conservative:** If a question names a specific file (for example `selfchat/timefmt.py`) and a genuine author gives a conceptually accurate explanation without naming that file or one of its symbols, `gate_answer_signal()` downgrades the turn to `unclear` and asks a targeted follow-up. That keeps false `Author` passes low, at the cost of pushing some valid candidates toward `Inconclusive` if they stay high-level across turns. Replacing exact token overlap with a lightweight semantic/embedding check for file and symbol relevance is the clearest next improvement.
* **Single-commit genuine projects:** A developer who built a project locally and pushed everything in one commit with an inflated multi-week resume claim will trigger the dump-check flag. The system treats this strictly as an interviewer probe, never as an automatic `Not Author` verdict.
* **3B model cross-file reasoning:** `Qwen2.5-3B-Instruct` fits comfortably in local VRAM and stays deterministic and fast, but it works from extracted file lists, symbol summaries, and commit metadata rather than full multi-file call graphs. Deep cross-file architectural bugs are still easier for a human reviewer to spot manually.
* **Unauthenticated GitHub rate limits (bonus only):** Without a token, `bonus_pipeline.py` throttles search queries and caps clone attempts per run so it stays within GitHub's unauthenticated API limits.
