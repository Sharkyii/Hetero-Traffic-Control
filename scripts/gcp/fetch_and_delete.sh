#!/bin/bash
# Run from the laptop after "ALL DONE" appears in run_all.log. Copies the results into a new
# local folder, verifies the checksums, and deletes the VM only if they verify.
set -euo pipefail
G=${GCLOUD:-~/google-cloud-sdk/bin/gcloud}
VM=${VM:-htc-signal-study}
ZONE=${ZONE:-asia-south1-a}
OUT=gcp_run_2026-12-17
cd "$(dirname "$0")/../.."
[ -e "results/$OUT" ] && { echo "results/$OUT exists; not overwriting"; exit 1; }
$G compute ssh "$VM" --zone "$ZONE" --command "cd ~/htc/results && tar czf ~/results.tgz $OUT"
$G compute scp --zone "$ZONE" "$VM":~/results.tgz /tmp/htc_results_$OUT.tgz
tar xzf /tmp/htc_results_$OUT.tgz -C results
(cd "results/$OUT" && sha256sum -c --quiet SHA256SUMS) || { echo "checksum mismatch; VM kept"; exit 1; }
echo "checksums OK"
mv /tmp/htc_results_$OUT.tgz "results/$OUT/results_gcp.tgz"
$G compute instances delete "$VM" --zone "$ZONE" --quiet
