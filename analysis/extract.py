"""Extract frame-wise scalar statistics from trusted KITTI evaluation files."""
import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np


def axes(box):
    c, s = np.cos(box[6]), np.sin(box[6])
    return np.array([[c, s], [-s, c]])


def corners(box):
    signs = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]], np.float32)
    return (signs * box[3:5] / 2) @ axes(box) + box[:2]


def iou(a, b):
    x, y = corners(a).astype('f'), corners(b).astype('f')
    area = cv2.intersectConvexConvex(x, y)[0]
    return area / (cv2.contourArea(x) + cv2.contourArea(y) - area)


def world_radius(a, b):
    # Edge normals of the predicted rectangle and world-axis square.
    a, b = a.astype(float), b.astype(float)
    normals = np.vstack([np.eye(2), axes(a)])
    true = np.max(abs((corners(b) - a[:2]) @ normals.T), axis=0)
    pred = np.max(abs((corners(a) - a[:2]) @ normals.T), axis=0)
    return max(0, np.max((true - pred) / abs(normals).sum(axis=1)))


def side_margin(a, b):
    local = (corners(b) - a[:2]) @ axes(a).T
    return max(0, (abs(local) - a[3:5] / 2).max())


def matches(predictions, infos, trend):
    gt = {int(r['point_cloud']['lidar_idx']): r['annos'] for r in infos}
    seen = set()
    for r in predictions:
        frame = int(r['frame_id'])
        if frame in seen:
            raise ValueError(f'Duplicate prediction frame {frame}')
        seen.add(frame)
        g = gt[frame]
        names = g['name'][g['name'] != 'DontCare']
        available = [b for name, b in zip(names, g['gt_boxes_lidar']) if name == 'Car']
        keep = np.flatnonzero((r['scores'] >= .3) & (r['labels'] == 1))
        for j in keep[np.argsort(-r['scores'][keep])]:
            a = r['boxes_3d'][j]
            overlaps = [iou(a, b) for b in available]
            best = np.argmax(overlaps) if overlaps else None
            overlap = overlaps[best] if overlaps else 0.
            sigma = r['uncertainty_xyz'][j, :2] * np.linalg.norm(a[3:5])
            sz = r['uncertainty_xyz'][j, 2] * a[5]
            # The trend plot includes detections with no remaining match.
            trend.append((np.mean([*sigma, sz]), 1.0 - overlap))
            if overlap < .1:
                continue
            b = available.pop(best)
            yield (frame, *sigma, world_radius(a, b), np.linalg.norm(a[:2]),
                   side_margin(a, b), overlaps[best], sz)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('predictions', type=Path)
    p.add_argument('infos', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    trend = []
    with args.predictions.open('rb') as f, args.infos.open('rb') as g:
        rows = list(matches(pickle.load(f), pickle.load(g), trend))
    if not rows:
        raise ValueError('No matched KITTI cars')
    frame, sx, sy, radius, distance, padding, overlap, sz = np.array(rows).T
    np.savez_compressed(args.output, trend=np.asarray(trend, dtype='f'),
                        frame=frame.astype(int), sx=sx, sy=sy, sz=sz,
                        radius=radius, distance=distance, padding=padding, iou=overlap)
    print(len(rows), 'matches from', len(np.unique(frame)), 'frames')
