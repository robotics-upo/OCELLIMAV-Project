"""Write a .npz test set in the text format of ocelliopt_node.

export_text.py <npz> <txt> [--turn-sides]   (left and right images turned by 180 degrees)
"""
import sys

from ocelli_data import load_npz, turn_sides, write_text

simple, _, labels, _ = load_npz(sys.argv[1])
if '--turn-sides' in sys.argv[3:]:
    simple = turn_sides(simple)
write_text(sys.argv[2], simple, labels)
