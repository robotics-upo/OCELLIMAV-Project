"""Data access shared by the replication scripts."""
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_npz(path):
    """Return simple_inputs, inputs_seq, labels, rates. Pickled objects are refused."""
    with np.load(path, allow_pickle=False) as d:
        return d['simple_inputs'], d['inputs_seq'], d['labels'], d['rates']


def sequence(simple):
    """Five-frame sequences, oldest first, as data/processing_data.py builds them."""
    idx = np.arange(len(simple))[:, None] + np.arange(-4, 1)[None, :]
    return simple[np.maximum(idx, 0)]


def load_text(name):
    """Bundled geometry_approach text file -> network layout.

    Text rows hold Left, Right, Front; the network wants Left, Front, Right.
    """
    path = os.path.join(ROOT, 'geometry_approach', 'ocelli_optimizer', 'data', name + '.txt')
    raw = np.array(open(path).read().replace(',', ' ').split(), dtype=np.float64)
    raw = raw.reshape(-1, 483)
    img = raw[:, :480].reshape(-1, 2, 8, 30)
    simple = np.concatenate([img[..., :10], img[..., 20:30], img[..., 10:20]], axis=3)
    return sequence(simple), raw[:, 480:], simple


def turn_sides(simple):
    """Turn the left and right images by 180 degrees (convention of the bundled text files)."""
    out = simple.copy()
    out[..., :10] = simple[..., 9::-1][..., ::-1, :]
    out[..., 20:] = simple[..., :19:-1][..., ::-1, :]
    return out


def write_text(path, simple, labels):
    """Inverse of load_text, input of ocelliopt_node."""
    img = np.concatenate([simple[..., :10], simple[..., 20:30], simple[..., 10:20]], axis=3)
    np.savetxt(path, np.hstack([img.reshape(len(img), -1), labels]), fmt='%.10g')
