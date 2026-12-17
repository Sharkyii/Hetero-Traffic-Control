#!/bin/bash
# Run from the laptop. Creates the VM, ships the code and the v2 trajectories, starts
# run_signal_study.sh detached. Fetch results and delete the VM with fetch_and_delete.sh.
set -euo pipefail
G=${GCLOUD:-~/google-cloud-sdk/bin/gcloud}
VM=${VM:-htc-signal-study}
ZONE=${ZONE:-asia-south1-a}
TYPE=${TYPE:-c2d-standard-32}
cd "$(dirname "$0")/../.."
STAGE=$(mktemp -d)
git rev-parse HEAD > "$STAGE/base_commit.txt"
git status --short > "$STAGE/working_tree_status.txt"
tar czf "$STAGE/htc.tgz" --exclude=.git --exclude='__pycache__' --exclude=.pytest_cache \
    --exclude='./results' --exclude='./data/trajectories' --exclude='.cache_real_exits_*' .
ls -la "$STAGE"
$G compute instances create "$VM" --zone "$ZONE" --machine-type "$TYPE" \
    --image-family debian-12 --image-project debian-cloud --boot-disk-size 30GB
sleep 30
$G compute scp --zone "$ZONE" "$STAGE/htc.tgz" "$STAGE/base_commit.txt" "$STAGE/working_tree_status.txt" \
    scripts/gcp/run_signal_study.sh "$VM":~
$G compute ssh "$VM" --zone "$ZONE" --command '
  set -e
  sudo apt-get -qq update && sudo apt-get -qq install -y python3-venv > /dev/null
  python3 -m venv ~/venv && ~/venv/bin/pip -q install --upgrade pip
  mkdir -p ~/htc && tar xzf ~/htc.tgz -C ~/htc
  ~/venv/bin/pip -q install -r ~/htc/requirements.txt
  mkdir -p ~/htc/results/gcp_run_2026-12-17/logs
  cp ~/base_commit.txt ~/working_tree_status.txt ~/htc/results/gcp_run_2026-12-17/logs/
  setsid nohup bash ~/run_signal_study.sh > ~/htc/results/gcp_run_2026-12-17/logs/run_all.log 2>&1 < /dev/null &
  sleep 2; echo started'
rm -rf "$STAGE"
