# Latency, Memory, and VRAM Report

## Environment & Model
- **Docker image:** `ai-interviewer:gpu` (offline runtime, `--gpus all`)
- **Local model:** `qwen2.5-3b-instruct-q4_k_m.gguf` (rev `7dabda4d13d513e3e842b20f0d435c732f172cbe`, SHA-256 `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`)
- **Inference backend:** `llama-cpp-python==0.3.16-cu124` (`n_gpu_layers=-1`, `n_ctx=2048`, `temperature=0.0`, `seed=42`)
- **GPU measured on:** NVIDIA GeForce GTX 1650 (4096 MiB total)
- **Transcript call keys observed:** `error, method, params, result, seconds`

## Per-Candidate Latency & Resource Usage (Shared JD, 3 Turns)

| Candidate | `start` (s) | `suggest` avg (s) | `suggest` max (s) | `record` avg (s) | `record` max (s) | `report` (s) | Total Wall (s) | Peak Container RAM (MiB) | Peak GPU VRAM Delta (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| candidate_01 | 2.83 | 2.80 | 4.22 | 6.87 | 7.48 | 0.00 | 32.96 | 572 | +2289 |
| candidate_02 | 3.02 | 2.78 | 4.53 | 6.67 | 7.73 | 0.00 | 32.58 | 576 | +2289 |
| candidate_03 | 3.12 | 2.73 | 4.30 | 6.97 | 7.28 | 0.00 | 33.33 | 575 | +2289 |
| candidate_04 | 2.93 | 2.55 | 3.84 | 7.02 | 7.27 | 0.00 | 32.71 | 576 | +2289 |
| candidate_05 | 3.13 | 2.48 | 4.10 | 6.17 | 6.63 | 0.00 | 30.17 | 575 | +2289 |
| candidate_06 | 3.17 | 2.62 | 4.30 | 6.79 | 7.41 | 0.00 | 32.63 | 576 | +2289 |

## Aggregate Summary vs. Evaluation Limits

| Metric | Measured Mean | Measured Peak | Evaluation Limit | Headroom |
| :--- | ---: | ---: | ---: | :--- |
| Preparation (`start`) | 3.03 s | 3.17 s | 600.00 s | Well within 10-minute cap |
| Suggestion (`suggest`) | 2.66 s | 4.53 s | 20.00 s | Well within 20-second cap |
| Answer evaluation (`record`) | 6.75 s | 7.73 s | 20.00 s | Well within 20-second cap |
| Final report (`report`) | 0.00 s | 0.00 s | 20.00 s | Sub-second deterministic aggregation |
| Ranking (`rank`, 6 candidates) | 1.43 s | 1.43 s (wall 1.91 s) | 600.00 s | Sub-second deterministic ranking |
| Peak Container RAM | — | 576 MiB (0.56 GiB) | 30,720 MiB (30 GiB) | < 10% of limit |
| Peak GPU VRAM (model delta / total used) | — | +2289 MiB / 2289 MiB | 16,384 MiB (16 GiB T4) | Fits comfortably on a 16 GB T4 |
