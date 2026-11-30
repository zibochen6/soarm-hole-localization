"""Headless calibration / sampling / acceptance helpers for the 27-hole profile.

Shares the sample store and key rule with the pilot sampler, so samples recorded
here are consumed by RightWallInspector's sample classifier unchanged.
"""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

import aruco_prior
import inspection_references as refs
import installed_reference
import poe_preview as preview
import right_inspection as base
import right27_inspection as right27
import screw_validation

STATES = ('pending', 'required', 'reserved')


def load_config(root):
    return right27.load_profile(root)


def save_profile(root, config):
    candidate = json.loads(json.dumps(config))
    right27.load_profile_data(candidate)
    base.write_json(root / right27.PROFILE.name, candidate)


def set_state(root, number, state):
    config = load_config(root)
    holes = [h for g in config['groups'] for h in g['holes'] if h['id'] == number]
    if not holes:
        raise ValueError(f'未知孔号 {number}')
    if state not in STATES:
        raise ValueError(f'应装状态只能是 {STATES}')
    holes[0]['state'] = state
    save_profile(root, config)
    print(f'{number} -> {state}')


def calibrate_markers(root, reference_frame):
    gray = cv2.cvtColor(base.upright(reference_frame), cv2.COLOR_BGR2GRAY)
    config = load_config(root)
    data = aruco_prior.calibrate(gray, config['reference'])
    base.write_json(root / 'markers.json', data)
    print(f"标记标定已保存：{sorted(data['markers'])}")


def sample(root, camera, tags, engine=None):
    """Capture three fresh frames, locate with the 27-hole engine, store features."""
    engine = engine or right27.RightWallInspector(root, use_samples=False)
    config = engine.config
    states = {h['id']: h['state'] for g in config['groups'] for h in g['holes']}
    tags = {n: s for n, s in tags.items() if states.get(n) == 'required'}
    if not tags:
        raise ValueError('采样标签必须落在已确认的应装孔上')
    frames, reason = base.capture_burst(camera, time.monotonic())
    if reason:
        raise ValueError(reason)
    report_id = time.strftime('%Y%m%d-%H%M%S') + '-sample'
    folder = root / 'runs' / report_id
    observations = []
    for i, frame in enumerate(frames, 1):
        base.write_image(folder / f'frame-{i}.png', frame)
        _, rows = engine.inspect(frame)
        observations.append(rows)
    updates, skipped = {}, {}
    for number, state in tags.items():
        rows = [obs[number] for obs in observations]
        centers = [r.center for r in rows]
        if any(c is None for c in centers):
            skipped[number] = '三帧中存在未定位'
            continue
        if max(np.linalg.norm(np.asarray(c) - centers[0]) for c in centers) > 3:
            skipped[number] = '三帧之间孔位仍在移动'
            continue
        gray_frames = [cv2.cvtColor(base.upright(f), cv2.COLOR_BGR2GRAY) for f in frames]
        features = []
        for gray, row in zip(gray_frames, rows):
            feat, why = base.describe(gray, row.center, row.diameter)
            if feat is None:
                features = None
                skipped[number] = why
                break
            features.append(feat)
        if features is None:
            continue
        group = next(g for g in config['groups'] if any(h['id'] == number for h in g['holes']))
        hole = engine.holes[number]
        inputs = [config['reference'], group['anchors'], group.get('search', right27.WIDE_SEARCH),
                  hole['center'], hole['diameter']]
        key = base.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]
        updates[number] = {'key': key, 'state': state,
                           'features': np.median(features, axis=0).tolist()}
    if updates:
        base.write_json(root / 'samples' / f'{report_id}.json', {'run': report_id, 'holes': updates})
    print(json.dumps({'run': report_id, 'saved': sorted(updates), 'skipped': skipped},
                     ensure_ascii=False))
    return updates, skipped


def summary(root, engine=None):
    engine = engine or right27.RightWallInspector(root)
    config = engine.config
    required = [h['id'] for g in config['groups'] for h in g['holes'] if h['state'] == 'required']
    located = 0
    for _ in range(2 * len(engine.groups)):
        _, rows = engine.inspect(base.read_image(root / config['reference']))
    located = sum(r.center is not None for r in rows.values())
    counts = {n: engine.sample_counts(n) for n in required}
    ready = [n for n, c in counts.items() if min(c.values()) >= base.MIN_SAMPLES]
    print(json.dumps({'required': required, 'located_on_reference': located,
                      'sample_ready': ready, 'counts': counts}, ensure_ascii=False))
    return counts


def prepare_installed(root, expected_version, output, url):
    store = refs.ReferenceStore(root)
    record = store.read('R')
    active = record.get('active')
    if active is None or active['version'] != expected_version:
        raise ValueError('右面生效标定与指定版本不一致')
    engine = right27.RightWallInspector(root, active['profile'], use_samples=False)
    if engine.holes.keys() != installed_reference.RIGHT_HOLES:
        raise ValueError('当前标定必须覆盖右面 27 孔')
    camera = preview.Camera(preview.resolve_url(url))
    try:
        candidate, complete = installed_reference.prepare(active, camera, engine.inspect)
    finally:
        camera.stop()
    if store.read('R') != record:
        raise ValueError('采样期间右面标定已更新')
    base.write_json(output, dict(active=candidate, previous=active, draft=record.get('draft')))
    samples = candidate['installed_baseline']['samples']
    print(json.dumps(dict(version=candidate['version'], complete_frames=complete,
                          samples={n: len(v) for n, v in samples.items()}), ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=base.DEFAULT_DATA)
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('set-state', help='设置单孔应装状态')
    p.add_argument('hole')
    p.add_argument('state', choices=STATES)
    p = sub.add_parser('print-markers', help='生成 ArUco 打印图')
    p.add_argument('--out', type=Path, default=Path('markers-sheet.png'))
    p = sub.add_parser('calibrate-markers', help='用当前相机帧冻结标记参考')
    p.add_argument('--url')
    p = sub.add_parser('sample', help='三帧采样入库（独立摆放后运行）')
    p.add_argument('--url')
    p.add_argument('--all-installed', action='store_true')
    p.add_argument('--hole', action='append', default=[], metavar='Rxx:state')
    p = sub.add_parser('prepare-installed', help='为确认全装的右面生成待验收标定文件')
    p.add_argument('--expect-version', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--url')
    p = sub.add_parser('summary', help='应装清单与样本覆盖')
    p = sub.add_parser('sample-web', help='采集当前 Web 右面标定的实物真值')
    p.add_argument('--split', required=True, choices=('train', 'validation'))
    p.add_argument('--placement', required=True, help='实物放置批次或姿态编号')
    label = p.add_mutually_exclusive_group(required=True)
    label.add_argument('--all-installed', action='store_true', help='仅在实物确认应装孔全部已装时使用')
    label.add_argument('--hole', action='append', metavar='Rxx:installed|missing')
    p.add_argument('--url')
    sub.add_parser('validate-web-samples', help='评估留出的实物样本并保存逐孔通过记录')
    args = parser.parse_args()
    cv2.setLogLevel(0)
    cv2.setNumThreads(2)
    if args.cmd == 'set-state':
        set_state(args.data, args.hole, args.state)
    elif args.cmd == 'print-markers':
        print(aruco_prior.print_sheet(args.out))
    elif args.cmd == 'summary':
        summary(args.data)
    elif args.cmd == 'prepare-installed':
        if args.out.resolve() == (args.data / 'view-references/R.json').resolve():
            parser.error('候选输出须使用独立文件')
        try:
            prepare_installed(args.data, args.expect_version, args.out, args.url)
        except ValueError as error:
            parser.exit(2, f'{error}\n')
    elif args.cmd == 'validate-web-samples':
        store = refs.ReferenceStore(args.data)
        with screw_validation.lock_records(args.data):
            print(json.dumps(screw_validation.validate(args.data, store.active('R')), ensure_ascii=False, indent=2))
    elif args.cmd in ('calibrate-markers', 'sample', 'sample-web'):
        url = preview.resolve_url(args.url)
        camera = preview.Camera(url)
        try:
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                frame, _, at, connected, _, _ = camera.snapshot()
                if connected and frame is not None and time.monotonic() - at < .5:
                    break
                time.sleep(.1)
            else:
                parser.exit(2, '相机无可用画面\n')
            if args.cmd == 'calibrate-markers':
                calibrate_markers(args.data, frame)
            elif args.cmd == 'sample-web':
                store = refs.ReferenceStore(args.data)
                active = store.active('R')
                engine = right27.RightWallInspector(args.data, active['profile'], validated_models={})
                tags = ({n: 'installed' for n, h in engine.holes.items() if h['state'] == 'required'}
                        if args.all_installed else dict(item.split(':', 1) for item in args.hole))
                frames, reason = base.capture_burst(camera, time.monotonic())
                if reason:
                    parser.exit(2, reason + '\n')
                with screw_validation.lock_records(args.data):
                    if store.active('R')['version'] != active['version']:
                        raise ValueError('右面标定已经更换，请重新采样')
                    print(screw_validation.capture(args.data, active, engine, tags, frames, args.placement, args.split))
            else:
                tags = {}
                if args.all_installed:
                    config = load_config(args.data)
                    tags = {h['id']: 'installed' for g in config['groups'] for h in g['holes']
                            if h['state'] == 'required'}
                for item in args.hole:
                    number, _, state = item.partition(':')
                    tags[number] = state or 'installed'
                sample(args.data, camera, tags)
        except (ValueError, OSError, cv2.error) as error:
            parser.exit(2, f'{error}\n')
        finally:
            camera.stop()


if __name__ == '__main__':
    raise SystemExit(main())
