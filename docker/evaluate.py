"""Evaluate the released networks and the geometric baseline (without plots).

Same metric as scripts/fine_tune_testing.py and scripts/ocellimav.py: per-axis mean
and standard error of the squared error, and their mean over the axes.
"""
from __future__ import print_function

import argparse
import os
import sys

import numpy as np

from ocelli_data import ROOT, load_npz, load_text, sequence, turn_sides

SETS = [  # scenario, model, folder, sets, Table I MSE
    ('synthetic outdoor', 'synthetic', (12, 23, 44), 0.034),
    ('synthetic indoor', 'synthetic', (55, 72, 89), 0.044),
    ('synthetic porch', 'synthetic', (101, 117, 126), 0.044),
    ('real outdoor', 'real', (10,), 0.171),
    ('real indoor', 'real', (14,), 0.228),
]
FIG7_CNN = np.array([0.437, 0.396, 0.453])
FIG7_GEO = np.array([0.946, 0.822, 0.908])


def metrics(pred, truth):
    err = (pred - truth) ** 2
    return err.mean(axis=0), err.std(axis=0) / np.sqrt(len(err))


def show(label, pred, truth):
    mse, sem = metrics(pred, truth)
    print('  %-26s MSE x %.4f y %.4f z %.4f | mean %.4f (SEM %.4f)' % (
        (label,) + tuple(mse) + (mse.mean(), sem.mean())))
    return mse


def trivial(truth):
    zero = show('always zero', np.zeros_like(truth), truth)
    mean = show('mean rate of the set', np.tile(truth.mean(axis=0), (len(truth), 1)), truth)
    return min(zero.mean(), mean.mean())


def verdict(name, ok):
    print('  [%s] %s' % ('PASS' if ok else 'FAIL', name))
    return ok


def load_network(name):
    from keras.models import load_model
    return load_model(os.path.join(ROOT, 'models', name + '_model.hdf5'))


def full(data, out):
    ok_all = True
    nets = {}
    for scenario, kind, numbers, paper in SETS:
        if kind not in nets:
            nets[kind] = load_network(kind)
        preds, truths = [], []
        print('== %s, %s_model.hdf5, sets %s' % (scenario, kind, list(numbers)))
        for n in numbers:
            _, seq, lab, _ = load_npz('%s/%s_data/data%dv.npz' % (data, kind, n))
            if kind == 'synthetic':  # axes of the real sensor, as in upstream scripts
                lab = np.stack([-lab[:, 1], lab[:, 2], -lab[:, 0]], axis=1)
            pred = nets[kind].predict(seq, batch_size=100)
            np.savez_compressed('%s/%s_data%dv_pred.npz' % (out, kind, n), pred=pred, labels=lab)
            show('set %d, n=%d' % (n, len(lab)), pred, lab)
            preds.append(pred)
            truths.append(lab)
        pred, truth = np.concatenate(preds), np.concatenate(truths)
        mse = show('NETWORK, n=%d' % len(truth), pred, truth)
        base = trivial(truth)
        ratio = mse.mean() / paper
        ok_all &= verdict('A: %.4f vs Table I %.3f (%+.1f %%), limit 15 %%' % (
            mse.mean(), paper, 100 * (ratio - 1)), abs(ratio - 1) <= 0.15)
        ok_all &= verdict('B: below both trivial predictors (%.4f)' % base, mse.mean() < base)
        if scenario == 'real indoor':
            rmse = np.sqrt(mse)
            verdict('C (secondary): RMSE %s vs Fig. 7 %s' % (np.round(rmse, 3), FIG7_CNN),
                    np.all(np.abs(rmse / FIG7_CNN - 1) <= 0.10))
    print('[full] RESULT: %s (criteria A and B)' % ('PASS' if ok_all else 'FAIL'))


def bundled():
    """Offline demo on the two text files of the repository (not the paper's test sets)."""
    ok_all = True
    net = load_network('real')
    for name in ('data10', 'data15'):
        seq, truth, simple = load_text(name)
        print('== %s.txt (bundled, not a test set of the paper), real_model.hdf5, n=%d' % (name, len(truth)))
        mse = show('NETWORK', net.predict(seq, batch_size=100), truth).mean()
        base = trivial(truth)
        ok_all &= verdict('below both trivial predictors: %.4f < %.4f' % (mse, base), mse < base)
        # Found afterwards by trying image turns and axis orders; the same choice is best for both files.
        turned = net.predict(sequence(turn_sides(simple)), batch_size=100)
        show('info: other convention', turned, np.stack([truth[:, 1], -truth[:, 0], truth[:, 2]], axis=1))
    print('[demo] RESULT: %s' % ('PASS' if ok_all else 'FAIL'))
    return ok_all


def geometry(path, truth_path=None):
    """Node output: gx gy gz ax ay az err; the feof() loop repeats the last row."""
    rows = np.array([[float(v) for v in line.split(',')] for line in open(path)
                     if line.count(',') == 6])
    if truth_path:
        rows = rows[:len(load_npz(truth_path)[2])]
    truth, pred = rows[:, :3], rows[:, 3:6]
    good = np.isfinite(rows).all(axis=1)
    print('== geometry, %s, n=%d, non-finite %d' % (os.path.basename(path), len(rows), (~good).sum()))
    mse = show('GEOMETRY', pred[good], truth[good])
    trivial(truth[good])
    corr = [np.corrcoef(pred[good][:, i], truth[good][:, i])[0, 1] for i in range(3)]
    rmse = np.sqrt(mse)
    print('  RMSE %s, correlation with gyro %s' % (np.round(rmse, 3), np.round(corr, 3)))
    print('  info: RMSE with the sign reversed %s' % np.round(np.sqrt(metrics(-pred[good], truth[good])[0]), 3))
    if truth_path:
        verdict('D (secondary): RMSE vs Fig. 7 %s' % FIG7_GEO,
                np.all(np.abs(rmse / FIG7_GEO - 1) <= 0.15))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data')
    parser.add_argument('--out')
    parser.add_argument('--geometry', help='output file of ocelliopt_node')
    parser.add_argument('--truth', help='.npz of the same set')
    parser.add_argument('--bundled', action='store_true')
    args = parser.parse_args()
    if args.geometry:
        geometry(args.geometry, args.truth)
    elif args.bundled:
        sys.exit(0 if bundled() else 1)
    else:
        full(args.data, args.out)
