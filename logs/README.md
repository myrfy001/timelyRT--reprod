# Logs Directory Convention

- `logs/results/`: Compact structured benchmark & test results (`.json`, `.csv`, `.jsonl`) committed to git so every iteration's experimental evidence is reproducible and auditable. Each result file should record:
  - `git_commit`: short SHA of the repo state
  - `timestamp`: ISO-8601 UTC timestamp
  - `host`: node hostname & DCU IDs used
  - `metrics`: structured throughput, latency (p50/p95/p99), memory, compile time, and correctness flags
- `logs/raw/`: Raw stdout/stderr logs, server logs, and profiler traces (gitignored).
