"""Rebuild the R50 v3.0 split and four-frame inputs from velocity-v2."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import pickle
import sys

CODE = Path(__file__).resolve().parents[1] / 'code'
sys.path.insert(0, str(CODE / 'loaders'))
from camera_extrinsics import apply_camera_extrinsics

ROOT = Path('data/nuscenes')
HISTORY_FIELDS = ('data_path', 'timestamp', 'cam_intrinsic',
                  'sensor2global_rotation', 'sensor2global_translation')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def relative(path):
    return Path(path).relative_to(ROOT).as_posix()


def source_views(infos, index):
    """Follow the v2 loader's history before filtering training rows."""
    views = []
    while index >= 0 and len(views) < 60:
        sweeps = infos[index]['sweeps']
        if not sweeps:
            break
        views.extend(sweeps)
        if index == 0:
            break
        views.append(infos[index - 1]['cams'])
        index -= 1
    return views


class CameraHistory:
    def __init__(self, data, excluded_tokens, media, reserved_rgb):
        tables = data / 'full'
        self.scene = {x['token']: x['scene_token']
                      for x in json.loads((tables / 'sample.json').read_text())}
        self.by_scene = defaultdict(list)
        self.owner = {}
        for row in json.loads((tables / 'sample_data.json').read_text()):
            name = row['filename']
            if not name.startswith(('samples/CAM_FRONT/', 'sweeps/CAM_FRONT/')):
                continue
            if row['is_key_frame'] and row['sample_token'] in excluded_tokens:
                continue
            if reserved_rgb and media[name] in reserved_rgb:
                continue
            scene = self.scene[row['sample_token']]
            self.owner[name] = scene
            if not row['is_key_frame']:
                self.by_scene[scene].append((row['timestamp'], name))
        for rows in self.by_scene.values():
            rows.sort()

    def select(self, info, previous):
        """Choose three different past timestamps near thirds of the available span."""
        current = info['cams']['CAM_FRONT']
        now = current['timestamp']
        scene = self.scene[info['token']]
        unique = {}
        seen = {current['data_path']}
        for view in previous:
            cam = view.get('CAM_FRONT')
            if not cam or cam['data_path'] in seen:
                continue
            ts = cam['timestamp']
            if ts in unique or not 0 < now - ts <= 500_000:
                continue
            if self.owner.get(relative(cam['data_path'])) == scene:
                unique[ts] = cam
                seen.add(cam['data_path'])

        # The camera is stationary within each recording. For short histories,
        # recover earlier non-keyframes with that recording's fixed camera pose.
        if len(unique) < 3:
            rows = self.by_scene[scene]
            for i in range(bisect_left(rows, (now, '')) - 1, -1, -1):
                ts, name = rows[i]
                if now - ts > 600_000 or len(unique) >= 3:
                    break
                path = str(ROOT / name)
                if ts not in unique and path not in seen:
                    unique[ts] = dict(current, timestamp=ts, data_path=path)
                    seen.add(path)
        if len(unique) < 3:
            return []

        times = sorted(unique, reverse=True)
        span = now - times[-1]
        selected = []
        start = 0
        for k in range(1, 4):
            target = k * span / 3
            # Reserve a distinct timestamp for every remaining slot.
            indices = range(start, len(times) - 3 + k)
            best = min(indices, key=lambda i: abs(now - times[i] - target))
            selected.append(unique[times[best]])
            start = best + 1
        return selected


def build(data, out):
    for line in Path(__file__).with_name('velocity_v2.sha256').read_text().splitlines():
        digest, name = line.split()
        require(sha256(data / name) == digest, f'Unexpected velocity-v2 file: {name}')
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), 'Use an empty output directory')
    media, signatures = {}, {}
    with (data / 'media_paths.tsv').open() as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            path = row['hf_archive_path']
            media[row['nuscenes_path']] = path
            signatures[path] = (int(row['bytes']), row['crc32'])
    split = json.loads((data / 'srcf_uav_trainval.json').read_text())
    require(set(split['train']).isdisjoint(split['val']), 'Shared sample tokens')

    stats, kept = {}, {}
    dropped = {'radar_overlap': [], 'radar_same_bytes': [], 'short_history': []}
    reserved_rgb, reserved_radar, reserved_signatures = set(), set(), set()
    for part, other in [('val', 'train'), ('train', 'val')]:
        name = f'nuscenes_infos_{part}_mingfusion_sweep.pkl'
        with (data / name).open('rb') as stream:
            blob = pickle.load(stream)
        orig = sorted(blob['infos'], key=lambda x: x['timestamp'])
        require({i['token'] for i in orig} == set(split[part]), 'Unexpected tokens')
        require(blob['metadata']['velocity_convention'] == 'utm_grid_xy_mps_v2', 'Velocity mismatch')
        apply_camera_extrinsics(orig, data, CODE / 'configs/camera_extrinsics.json')
        history = CameraHistory(data, set(split[other]), media, reserved_rgb)
        selected, rgb, radar = [], set(), set()
        long_history = 0
        by_scene = Counter()
        for i, info in enumerate(orig):
            token = info['token']
            scans = {media[relative(p)] for p in info['radar_sweeps']['radar_sweeps_path']}
            require(scans, 'Missing radar input')
            if scans & reserved_radar:
                dropped['radar_overlap'].append(token)
                continue
            # Also exclude matching size and CRC32 under different scan names.
            if any(signatures[p] in reserved_signatures for p in scans):
                dropped['radar_same_bytes'].append(token)
                continue
            past = history.select(info, source_views(orig, i))
            if not past:
                require(part == 'train', 'Incomplete validation history')
                dropped['short_history'].append(token)
                continue
            front = info['cams']['CAM_FRONT']
            paths = [media[relative(c['data_path'])] for c in [front, *past]]
            require(len(set(paths)) == 4, 'Repeated frame')
            require(len({p.split('/')[1] for p in set(paths) | scans}) == 1, 'Mixed recordings')
            require(reserved_rgb.isdisjoint(paths), 'Shared RGB input')
            long_history += int(front['timestamp'] - past[-1]['timestamp'] > 500_000)
            by_scene[paths[0].split('/')[1]] += 1
            sweeps = [{'CAM_FRONT': {k: c[k] for k in HISTORY_FIELDS}} for c in past]
            selected.append(dict(info, sweeps=sweeps))
            rgb.update(paths)
            radar.update(scans)

        require(len(selected) == (3877 if part == 'val' else 12780), f'Unexpected {part} count')
        if part == 'val':
            reserved_rgb, reserved_radar = rgb, radar
            reserved_signatures = {signatures[p] for p in radar}
        else:
            for train_set, val_set in [(radar, reserved_radar), (rgb, reserved_rgb)]:
                require({signatures[p] for p in train_set}.isdisjoint(signatures[p] for p in val_set),
                        'Shared media signature')
        meta = dict(blob['metadata'], history_policy='strict_timegrid_v1', sweeps_num=3)
        with (out / name).open('xb') as stream:
            pickle.dump(dict(metadata=meta, infos=selected), stream, protocol=4)
        kept[part] = [it['token'] for it in selected]
        stats[part] = dict(source=len(orig), kept=len(selected), rgb=len(rgb), radar=len(radar),
                           past_500ms=long_history, scenes=dict(by_scene), sha256=sha256(out / name))
        print(part, len(selected), 'samples,', len(rgb), 'images,', len(radar), 'radar scans')
        del blob, orig, selected, history

    stats['dropped'] = {k: len(v) for k, v in dropped.items()}
    stats['overlap'] = dict(rgb=len(rgb & reserved_rgb), radar=len(radar & reserved_radar))
    require(not any(stats['overlap'].values()), 'Shared input files')
    for name, rows in [('split', kept), ('excluded', dropped), ('audit', stats)]:
        (out / (name + '.json')).write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path, help='Extracted velocity-v2 annotation directory')
    parser.add_argument('out', type=Path, help='New or empty destination for v3 indexes')
    args = parser.parse_args()
    build(args.data, args.out)
