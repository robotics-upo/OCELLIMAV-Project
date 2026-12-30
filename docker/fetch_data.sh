#!/usr/bin/env bash
# Download only the 11 test sets of the paper (about 0.9 GB). Usage: fetch_data.sh <data>
set -euo pipefail
out=${1:?usage: fetch_data.sh <data>}
base=https://robotics.upo.es/datasets/ocellimav/processed_data
mkdir -p "$out/real_data" "$out/synthetic_data"
for f in real_data/data{10,14}v synthetic_data/data{12,23,44,55,72,89,101,117,126}v; do
  curl -fsS -C - --retry 5 -o "$out/$f.npz" "$base/$f.npz"
done
