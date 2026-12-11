# Optional: running on a remote CPU machine

The paper's experiments ran on an AWS EC2 m7i.4xlarge (16 vCPUs, 61 GB) driven from a laptop. These helpers are
optional; every script also runs locally from the repository root.

- `setup_remote.sh` runs on the instance (Amazon Linux 2023): installs build tools, Rust and Python 3.11, builds LARQL
  at the pinned commit and creates `.venv`. Apply `third_party/larql_prompt_template.patch` there before building.
- `run_remote.sh <name> '<command>'` runs from the laptop: pushes `scripts/` and `src/`, starts the command detached on
  the host `larql-ec2` (an entry in `~/.ssh/config`), waits for it, then pulls `results/` and `patches/` back.
  It does not relaunch a job whose remote log already exists.
- `runner.sh` / `quick_runner.sh` execute shell jobs dropped into `jobs/pending/` and `jobs/quick/`, one at a time.
