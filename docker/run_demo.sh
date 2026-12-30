#!/usr/bin/env bash
# Offline demo on the bundled text files; ends by itself. Criterion: demo_criterion.txt
set -eo pipefail
D=/opt/ocelli/docker
T=$(mktemp -d)
head -n 500 /opt/ocelli/geometry_approach/ocelli_optimizer/data/data10.txt > "$T/data10_500.txt"
for node in ocelliopt_node ocelliopt_node_zeroed; do
  GEOMETRY_TIMEOUT=600 bash $D/run_geometry.sh "$T/data10_500.txt" "$T/$node.csv" $node
  python2.7 $D/evaluate.py --geometry "$T/$node.csv"
done
python2.7 $D/evaluate.py --bundled
