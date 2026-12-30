"""Relate the bundled text files to the released .npz test sets (identity only, no model)."""
import sys

import numpy as np

from ocelli_data import load_npz, load_text

for name in ('data10', 'data15'):
    seq_t, lab_t, simple_t = load_text(name)
    for s in ('data10v', 'data14v'):
        simple, seq, lab, rates = load_npz(sys.argv[1] + '/real_data/%s.npz' % s)
        print('%s.txt %s | %s.npz simple %s seq %s labels %s mean rate %.2f Hz' % (
            name, simple_t.shape, s, simple.shape, seq.shape, lab.shape, np.mean(1 / rates[rates > 0])))
        # nearest frame of the npz for some text frames, by image content
        for i in (100, 1000, 2500):
            d = np.abs(simple - simple_t[i]).mean(axis=(1, 2, 3))
            j = int(d.argmin())
            print('   text frame %d -> npz frame %d, mean abs pixel difference %.4f, labels %s %s' % (
                i, j, d[j], np.round(lab_t[i], 4), np.round(lab[j], 4)))
        j = 1000
        print('   npz order: seq[j,k] equals simple[j-4+k]: %s' % all(
            np.allclose(seq[j, k], simple[j - 4 + k]) for k in range(5)))
