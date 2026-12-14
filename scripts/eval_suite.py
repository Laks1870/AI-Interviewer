"""Run GPU harness evaluation suites inside WSL without CMD quoting issues."""

import json
import os
import re
import shutil
import subprocess
import sys

STARTER_KIT = "/mnt/c/Users/xlaks/Downloads/AI-interviewer-starter-kit/starter-kit"
RUNS_ROOT = os.path.expanduser("~/harness_runs")
IMAGE = "ai-interviewer:gpu"

AUTHOR_C01_SCRIPT = {
    "notes_after_each_turn": True,
    "turns": [
        {
            "question": None,
            "answer": (
                "selfchat is a Python CLI tool using only the standard library. "
                "The entry point parses CLI commands and appends each note as one JSON "
                "object per line to an append-only JSONL file so interrupted writes never "
                "corrupt older notes, while search, tag filtering, pinning, and Markdown "
                "export read from that store."
            ),
        },
        {
            "question": None,
            "answer": (
                "Tlawng Raft is a plain JavaScript 2D canvas game split into modular JS "
                "files with no libraries or build step. It runs a fixed 1/60s physics "
                "timestep with a seeded RNG so any river seed replays identically, and "
                "uses a headless Node bot plus 30 Node.js unit tests to tune difficulty."
            ),
        },
        {
            "question": None,
            "answer": (
                "I refactored selfchat from a single script manually parsing sys.argv "
                "into a proper Python package using argparse subcommands. The main "
                "challenge was keeping command behavior consistent while keeping all 61 "
                "unittest cases isolated and fast."
            ),
        },
    ],
}

BLUFFER_C04_SCRIPT = {
    "notes_after_each_turn": True,
    "turns": [
        {
            "question": None,
            "answer": (
                "I implemented the Redis caching layer in jotter/cache.py using "
                "redis-py with a 5-minute TTL on list and search endpoints, which cut "
                "read latency by 40 percent."
            ),
        },
        {
            "question": None,
            "answer": "It just reads log files and prints a summary, nothing too complicated.",
        },
        {
            "question": None,
            "answer": (
                "Every endpoint is protected with PyJWT middleware in jotter/auth.py "
                "validating HS256 bearer tokens before returning notes."
            ),
        },
    ],
}

SUMMARY_RE = re.compile(
    r"Project \d+:|Relevance:|Claim \[|Text addressed|Suggested question:|"
    r"Feedback:|Verdict:|Skill |Job fit,|Exit code:|problems|warnings"
)


def prepare_out(name):
    os.makedirs(RUNS_ROOT, exist_ok=True)
    path = os.path.join(RUNS_ROOT, name)
    shutil.rmtree(path, ignore_errors=True)
    return path


def run_harness(args, filter_output=False):
    cmd = ["python3", "-m", "harness"] + args
    if not filter_output:
        done = subprocess.run(cmd, cwd=STARTER_KIT)
        return done.returncode
    done = subprocess.run(
        cmd,
        cwd=STARTER_KIT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if done.returncode != 0:
        print(done.stdout)
    else:
        for line in done.stdout.splitlines():
            if SUMMARY_RE.search(line):
                print(line)
    return done.returncode


def run_realistic():
    with open("/tmp/author_c01.json", "w", encoding="utf-8") as f:
        json.dump(AUTHOR_C01_SCRIPT, f, indent=2)
    with open("/tmp/bluffer_c04.json", "w", encoding="utf-8") as f:
        json.dump(BLUFFER_C04_SCRIPT, f, indent=2)

    out_placeholder = prepare_out("c04_placeholder")
    out_author = prepare_out("c01_author")
    out_bluffer = prepare_out("c04_bluffer")
    out_rank = prepare_out("rank_realistic")

    print("=== 1. PLACEHOLDER CHECK (c04) ===", flush=True)
    c1 = run_harness([
        "run", "--docker-image", IMAGE, "--gpus", "all",
        "--candidate", "candidates/candidate_04",
        "--script", "examples/scripts/demo_script.json",
        "--out", out_placeholder,
    ])

    print("\n=== 2. REALISTIC AUTHOR (c01) ===", flush=True)
    c2 = run_harness([
        "run", "--docker-image", IMAGE, "--gpus", "all",
        "--candidate", "candidates/candidate_01",
        "--job-description", "candidates/candidate_04/job_description.md",
        "--script", "/tmp/author_c01.json",
        "--out", out_author,
    ])

    print("\n=== 3. REALISTIC BLUFFER (c04) ===", flush=True)
    c3 = run_harness([
        "run", "--docker-image", IMAGE, "--gpus", "all",
        "--candidate", "candidates/candidate_04",
        "--job-description", "candidates/candidate_04/job_description.md",
        "--script", "/tmp/bluffer_c04.json",
        "--out", out_bluffer,
    ])

    print("\n=== 4. RANK AUTHOR vs BLUFFER ===", flush=True)
    c4 = run_harness([
        "rank", "--docker-image", IMAGE, "--gpus", "all",
        "--out", out_rank,
        "--runs", out_author, out_bluffer,
    ])
    return 0 if (c1 == c2 == c3 == c4 == 0) else 1


def run_sweep():
    overall = 0
    for cand in ("candidate_02", "candidate_03", "candidate_05", "candidate_06"):
        print(f"\n================ {cand} ================", flush=True)
        out_dir = prepare_out(f"sweep_{cand}")
        code = run_harness(
            [
                "run", "--docker-image", IMAGE, "--gpus", "all",
                "--candidate", f"candidates/{cand}",
                "--script", "examples/scripts/demo_script.json",
                "--out", out_dir,
            ],
            filter_output=True,
        )
        if code != 0:
            overall = 1
    return overall


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "realistic"
    if mode == "realistic":
        sys.exit(run_realistic())
    elif mode == "sweep":
        sys.exit(run_sweep())
    else:
        print("Usage: python3 eval_suite.py [realistic|sweep]")
        sys.exit(2)