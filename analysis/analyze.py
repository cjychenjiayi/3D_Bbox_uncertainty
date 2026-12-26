"""Recompute SIGMA Table III(b) and the CARLA range fit on separate frame splits."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import erf
from sklearn.isotonic import IsotonicRegression

ARCHIVE = Path(__file__).with_name('matches.npz')


def base_radius(sx, sy, target):
    """Invert the CDF of max(|dx|, |dy|) for independent Gaussian errors."""
    lo = np.zeros_like(sx)
    hi = 5.0 * np.maximum(sx, sy)
    for _ in range(48):
        r = (lo + hi) / 2
        cdf = erf(r / (np.sqrt(2) * sx)) * erf(r / (np.sqrt(2) * sy))
        hi = np.where(cdf >= target, r, hi)
        lo = np.where(cdf < target, r, lo)
    return hi


def coverage(required, radius, fit, target):
    k = int(np.ceil((fit.sum() + 1) * target))
    if not 1 <= k <= fit.sum() or fit.all():
        raise ValueError('Insufficient calibration or evaluation matches')
    scale = np.sort(required[fit] / radius[fit])[k - 1]
    before = radius[~fit]
    after = scale * before
    truth = required[~fit]
    return dict(scale=float(scale), before_m=float(np.median(before)),
                after_m=float(np.median(after)), before_pct=100 * np.mean(truth <= before),
                after_pct=100 * np.mean(truth <= after))


def fit_range(distance, padding):
    """Fit binwise 90th percentiles, weighted by matched-car count."""
    bins = np.minimum((distance // 5).astype(int), 11)
    ids, counts = np.unique(bins, return_counts=True)
    centers = 5 * ids + 2.5
    raw = [np.quantile(padding[bins == j], .9) for j in ids]
    fitted = IsotonicRegression().fit_transform(centers, raw, sample_weight=counts)
    return dict(centers_m=centers.tolist(), q90_m=fitted.tolist(),
                raw_q90_m=raw, counts=counts.tolist())


def covered(d, mask, model):
    margin = np.interp(d['distance'][mask], model['centers_m'], model['q90_m'])
    return d['padding'][mask] <= margin


def evaluate_range(d, test):
    if test.all() or not test.any():
        raise ValueError('Range evaluation requires nonempty fit and holdout sets')
    model = fit_range(d['distance'][~test], d['padding'][~test])
    hit = covered(d, test, model)
    model.update(fit=int((~test).sum()), holdout=int(test.sum()),
                 covered=int(hit.sum()), coverage=float(hit.mean()))
    return model


def trend_bins(mean_std, loss):
    groups = np.searchsorted(np.quantile(mean_std, [.2, .4, .6, .8]), mean_std, side='right')
    trend = [float(loss[groups == i].mean()) if (groups == i).any() else None for i in range(5)]
    return trend


def analyze(d):
    trend = trend_bins(*d['trend'].T)
    print('Mean BEV overlap loss by uncertainty quintile:', [round(x, 4) if x is not None else None for x in trend])
    frame = d['frame']
    ids = np.unique(frame)
    np.random.default_rng(2830).shuffle(ids)
    fit = np.isin(frame, ids[:len(ids) // 2])
    print(f"Table III(b) | calibration {fit.sum()} | evaluation {(~fit).sum()}")
    print('Target   Scale     Median m        Coverage %      Abs. error pp')
    table = {}
    for target in (.85, .90, .95):
        r = base_radius(d['sx'], d['sy'], target)
        row = coverage(d['radius'], r, fit, target)
        table[str(target)] = row
        a, b = row['before_pct'], row['after_pct']
        print(f"{target:5.0%}    {row['scale']:.5f}   {row['before_m']:.3f} -> {row['after_m']:.3f}"
              f"   {a:.2f} -> {b:.2f}    {abs(a-100*target):.2f} -> {abs(b-100*target):.2f}")
    model = evaluate_range(d, frame % 5 == 0)
    print(f"Range fit | fit {model['fit']} | covered {model['covered']}/{model['holdout']}"
          f" ({model['coverage']:.2%})")
    return dict(overlap_loss=trend, table=table, range_fit=model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ARCHIVE)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    with np.load(args.data, allow_pickle=False) as archive:
        results = analyze(dict(archive))
    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + '\n')
