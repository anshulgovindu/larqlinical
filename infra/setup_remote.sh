#!/bin/bash
# Runs ON the EC2 instance (Amazon Linux 2023). Idempotent.
set -e
cd ~
sudo dnf install -y -q cmake gcc-c++ git openblas-devel protobuf-compiler python3.11 python3.11-pip rsync tmux perl clang clang-devel openssl-devel pkgconf-pkg-config make findutils
if ! command -v cargo >/dev/null 2>&1 && [ ! -x ~/.cargo/bin/cargo ]; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y -q
fi
. ~/.cargo/env
mkdir -p ~/larql-biomedical-editing && cd ~/larql-biomedical-editing
[ -d larql ] || git clone -q https://github.com/chrishayuk/larql.git
cd larql && git fetch -q && git checkout -q fe8c7cff4eea24fa1cd18b0036fee2952e72a060
if ! cargo build --release -p larql-cli > ~/build.log 2>&1; then
  echo 'larql-cli build failed; errors:'; grep -n -E '^error|error\[|error:' ~/build.log | head -30
  grep -n -A30 '^error' ~/build.log | head -80
  exit 1
fi
ls -la target/release/larql
cd ..
[ -d .venv ] || python3.11 -m venv .venv
. .venv/bin/activate
pip install -q --upgrade pip
pip install -q torch --index-url https://download.pytorch.org/whl/cpu
pip install -q transformers safetensors accelerate datasets pandas numpy
python -c "import torch, transformers; print('torch', torch.__version__, 'threads', torch.get_num_threads(), 'transformers', transformers.__version__)"
echo SETUP_DONE
