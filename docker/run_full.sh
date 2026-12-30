#!/usr/bin/env bash
# Full evaluation on the 11 released test sets: /data (read only) -> /out
set -eo pipefail
D=/opt/ocelli/docker
python2.7 $D/evaluate.py --data /data --out /out | tee /out/network.txt
python2.7 $D/export_text.py /data/real_data/data14v.npz /out/data14v.txt
for node in ocelliopt_node ocelliopt_node_zeroed; do
  bash $D/run_geometry.sh /out/data14v.txt /out/geometry_$node.csv $node || echo "geometry $node: exit $?"
  python2.7 $D/evaluate.py --geometry /out/geometry_$node.csv --truth /data/real_data/data14v.npz | tee /out/geometry_$node.txt
done
echo "info: left and right images turned by 180 degrees (tried afterwards, not a criterion)"
python2.7 $D/export_text.py /data/real_data/data14v.npz /out/data14v.txt --turn-sides
bash $D/run_geometry.sh /out/data14v.txt /out/geometry_turned.csv ocelliopt_node_zeroed
python2.7 $D/evaluate.py --geometry /out/geometry_turned.csv --truth /data/real_data/data14v.npz | tee /out/geometry_turned.txt
rm -f /out/data14v.txt
