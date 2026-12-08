"""Evaluate the active SRCF-UAV validation tokens with the nuScenes detection metrics."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from mmdet3d.datasets.nuscenes_dataset import output_to_nusc_box
from nuscenes.eval.common.data_classes import EvalBoxes
from nuscenes.eval.common.utils import center_distance
from nuscenes.eval.detection.algo import accumulate, calc_ap, calc_tp
from pyquaternion import Quaternion


def prediction_records(info, result):
    records = []
    for box in output_to_nusc_box(result['pts_bbox']):
        box.rotate(Quaternion(info['lidar2ego_rotation']))
        box.translate(info['lidar2ego_translation'])
        if np.linalg.norm(box.center[:2]) >= 30:
            continue
        box.rotate(Quaternion(info['ego2global_rotation']))
        box.translate(info['ego2global_translation'])
        records.append(
            dict(
                sample_token=info['token'],
                translation=box.center.tolist(),
                size=box.wlh.tolist(),
                rotation=box.orientation.elements.tolist(),
                velocity=box.velocity[:2].tolist(),
                detection_name='uav.drone',
                detection_score=float(box.score),
                attribute_name='',
            )
        )
    return records


def evaluate(dataset, results, output_dir=None):
    if len(results) != len(dataset):
        raise ValueError("Expected one prediction result for each validation sample")
    predictions = EvalBoxes()
    ground_truth = EvalBoxes()
    by_token = {}
    origins = {}
    for info, result in zip(dataset.data_infos, results):
        token = info['token']
        origins[token] = np.asarray(info['ego2global_translation'])
        rows = prediction_records(info, result)
        by_token[token] = rows
        predictions.add_boxes(token, [SimpleNamespace(**row) for row in rows])
        ground_truth.add_boxes(token, [])

    tables = Path(dataset.data_root) / dataset.version
    with (tables / 'sample_annotation.json').open() as f:
        for row in json.load(f):
            token = row['sample_token']
            if token not in origins:
                continue
            center = np.asarray(row['translation'])
            if np.linalg.norm((center - origins[token])[:2]) >= 30:
                continue
            box = SimpleNamespace(
                sample_token=token,
                detection_name='uav.drone',
                translation=center,
                rotation=row['rotation'],
                size=row['size'],
                velocity=row['velocity'][:2],
                attribute_name='',
            )
            ground_truth.add_boxes(token, [box])
    if not ground_truth.all:
        raise ValueError("No matching annotations for the validation sample tokens")

    scores = {}
    for threshold in (0.5, 1.0, 2.0, 4.0):
        matches = accumulate(ground_truth, predictions, 'uav.drone', center_distance, threshold)
        scores[f'AP@{threshold:g}m'] = float(calc_ap(matches, 0.1, 0.1))
        if threshold == 2.0:
            tp_matches = matches
    scores['mAP'] = float(np.mean(list(scores.values())))
    errors = {
        'mATE': 'trans_err',
        'mASE': 'scale_err',
        'mAOE': 'orient_err',
        'mAVE': 'vel_err',
        'mAAE': 'attr_err',
    }
    for name, metric in errors.items():
        scores[name] = float(calc_tp(tp_matches, 0.1, metric))
    scores['NDS'] = (5 * scores['mAP'] + sum(max(0.0, 1 - scores[k]) for k in errors)) / 10
    if output_dir is not None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        with (output / 'results_nusc.json').open('w') as f:
            json.dump({'meta': dataset.modality, 'results': by_token}, f)
        with (output / 'metrics.json').open('w') as f:
            json.dump(scores, f, indent=2)
    return {'pts_bbox_NuScenes/' + k: v for k, v in scores.items()}
