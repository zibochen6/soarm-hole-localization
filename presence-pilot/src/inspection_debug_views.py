"""Render instrumented right27 arrays for the developer UI."""
import cv2
import numpy as np

import right_inspection as base


GREEN = (171, 228, 24)
AMBER = (79, 185, 245)
RED = (113, 113, 240)
WHITE = (245, 248, 250)
MODES = {'track': '追踪', 'seed': '部件初值', 'wide': '宽搜候选'}


def picture(title, array, *, limit=850, jpeg=False):
    scale = min(1, limit / max(array.shape[:2]))
    if scale < 1:
        array = cv2.resize(array, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    extension = '.jpg' if jpeg else '.png'
    options = [cv2.IMWRITE_JPEG_QUALITY, 88] if jpeg else [cv2.IMWRITE_PNG_COMPRESSION, 1]
    ok, data = cv2.imencode(extension, array, options)
    if not ok:
        raise ValueError('无法编码调试图层')
    mime = 'jpeg' if jpeg else 'png'
    return {'title': title, 'mime': f'image/{mime}', 'body': data.tobytes()}


def coordinates(point):
    return tuple(int(round(i)) for i in point)


def pair_text(point):
    return ' / '.join(f'{v:.2f}' for v in point)


def zoom(image, factor=4):
    return cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_NEAREST)


def color(image):
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def label(image, text, point, ink=WHITE, size=.38):
    point = coordinates(point)
    cv2.putText(image, text, point, cv2.FONT_HERSHEY_SIMPLEX, size, (5, 12, 17), 3, cv2.LINE_AA)
    cv2.putText(image, text, point, cv2.FONT_HERSHEY_SIMPLEX, size, ink, 1, cv2.LINE_AA)


def heatmap(array, low, high):
    normalized = np.rint(np.clip((array - low) / (high - low), 0, 1) * 255).astype(np.uint8)
    return cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)


def crop_region(image, points, padding):
    pts = np.array(points).reshape(-1, 2)
    low = np.floor(pts.min(axis=0) - padding).astype(int).clip(0, (image.shape[1]-1, image.shape[0]-1))
    high = np.ceil(pts.max(axis=0) + padding + 1).astype(int).clip(low + 1, (image.shape[1], image.shape[0]))
    return image[low[1]:high[1], low[0]:high[0]], low


def overlay(frame, rows, group, selected):
    h, w = frame.shape[:2]
    scale = min(1, 960 / max(h, w))
    preview = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for n, r in rows.items():
        if r.center is None:
            continue
        center = coordinates(np.asarray(r.center) * scale)
        radius = max(3, int(round(r.diameter * scale / 2)))
        ink = AMBER if n == selected else GREEN if n in group else WHITE
        if n == selected:
            cv2.circle(preview, center, radius + 3, ink, 1, cv2.LINE_AA)
        cv2.circle(preview, center, radius, (8, 17, 24), 3, cv2.LINE_AA)
        cv2.circle(preview, center, radius, ink, 1, cv2.LINE_AA)
        if n in group:
            label(preview, n, (center[0] + radius + 4, center[1] + 4), ink)
    return picture('当前帧定位叠加', preview, limit=960, jpeg=True)


def inspection_overlay(frame, rows, selected, method):
    h, w = frame.shape[:2]
    scale = min(1, 960 / max(h, w))
    preview = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for number, row in rows.items():
        if row.center is None:
            continue
        center = coordinates(np.asarray(row.center) * scale)
        radius = max(3, int(round(row.diameter * scale / 2)))
        if method == 'validated_samples':
            ink = {'installed': GREEN, 'missing': RED}.get(row.status, AMBER)
        elif method == 'installed_reference':
            ink = GREEN if row.status == 'installed' else AMBER
        else:
            ink = WHITE
        cv2.circle(preview, center, radius, (8, 17, 24), 4, cv2.LINE_AA)
        cv2.circle(preview, center, radius, ink, 2, cv2.LINE_AA)
        if number == selected:
            cv2.circle(preview, center, radius + 5, WHITE, 2, cv2.LINE_AA)
            offset = radius + 8 if center[0] + radius + 43 < preview.shape[1] else -radius - 43
            label(preview, number, (center[0] + offset, center[1] + 5), WHITE, size=.45)
    return picture('实时检测画面', preview, limit=960, jpeg=True)


def inputs(result, raw):
    trace = result.trace
    images = [picture('相机原图', raw, jpeg=True), picture('转正后的灰度图', trace.gray)]
    facts = [['输入尺寸', f'{raw.shape[1]} × {raw.shape[0]}'],
             ['灰度尺寸', f'{trace.gray.shape[1]} × {trace.gray.shape[0]}']]
    if trace.coarse is not None:
        images.append(picture('宽搜输入 · 1/4 尺度', trace.coarse['gray']))
    else:
        facts.append(['宽搜', '本帧未执行'])
    return {'images': images, 'facts': facts}


def anchors(result, attempt, index):
    trace = result.trace
    images, facts = [], []
    if trace.coarse is not None:
        wide = trace.coarse
        coarse = heatmap(wide['joint'], -1, 1)
        facts.append(['宽搜峰值', f'{wide["peak_score"]:.3f} / 门槛 {wide["minimum"]:.2f}'])
        for candidate in wide['candidates']:
            cv2.drawMarker(coarse, candidate['peak'], WHITE, cv2.MARKER_CROSS, 9)
            facts.append(['宽搜候选', f'{pair_text(candidate["offset"])} px · {candidate["score"]:.3f}'])
        if not wide['candidates']:
            cv2.drawMarker(coarse, wide['peak'], RED, cv2.MARKER_CROSS, 9)
        if 'reason' in wide:
            facts.append(['宽搜结论', wide['reason']])
        images.append(picture('联合宽搜响应 · −1 至 1', zoom(coarse, 3)))
        plane = trace.coarse['planes'][min(index, len(trace.coarse['planes']) - 1)]
        images.append(picture('当前锚点的宽搜响应 · 邻域最大值', zoom(heatmap(plane, -1, 1), 3)))
    else:
        facts.append(['宽搜', '本帧未执行'])
    if attempt is None:
        facts.append(['精匹配', '宽搜峰值未通过门槛' if trace.coarse is not None else '所选部件等待重搜'])
        return {'images': images, 'facts': facts}
    index = min(index, len(attempt['anchors']) - 1)
    match = attempt['anchors'][index]
    facts.extend([['搜索方式', f'{MODES[attempt["mode"]]} · ±{attempt["radius"]} px'],
                  ['锚点', f'{index + 1} / {len(attempt["anchors"])}'],
                  ['预测坐标', pair_text(match['predicted'])]])
    images.append(picture('参考锚点', zoom(match['reference'])))
    if 'window' in match:
        if match['template'] is not match['reference']:
            images.append(picture('经变换的匹配模板', zoom(match['template'])))
        window = color(zoom(match['window']))
        px, py = (4 * v for v in match['peak'])
        h, w = match['template'].shape
        cv2.rectangle(window, (px, py), (px + 4*w - 1, py + 4*h - 1), GREEN, 2)
        images.append(picture('搜索窗口 · 峰值对应的模板范围', window))
        for title, response in (('归一化相关响应', match['scores']), ('扣除距离惩罚后', match['penalized'])):
            mapped = zoom(heatmap(response, -1, 1), 5)
            cv2.drawMarker(mapped, (match['peak'][0]*5 + 2, match['peak'][1]*5 + 2), WHITE,
                           cv2.MARKER_CROSS, 11)
            images.append(picture(f'{title} · −1 至 1', mapped))
        facts.extend([['相关分', f'{match["score"]:.3f} / 门槛 {result.settings.anchor_floor:.2f}'],
                      ['扣分后', f'{match["penalized_score"]:.3f}'],
                      ['搜索窗口原点', pair_text(match['origin'])]])
    facts.append(['结论', match.get('reason', '锚点匹配通过')])
    return {'images': images, 'facts': facts}


def fit(result, attempt, reference):
    if attempt is None:
        coarse = result.trace.coarse
        reason = coarse.get('reason', '宽搜未给出可验证候选') if coarse is not None else '所选部件等待重搜'
        return {'images': [], 'facts': [['部件配准', reason]]}
    anchors = attempt['anchors']
    left_frame, left_origin = crop_region(reference, [a['source'] for a in anchors], 28)
    right_frame, right_origin = crop_region(result.trace.gray,
                                            [a.get('matched', a['predicted']) for a in anchors], 28)
    w = left_frame.shape[1]
    board = np.full((max(left_frame.shape[0], right_frame.shape[0]), w + 32 + right_frame.shape[1]), 12, np.uint8)
    board[:left_frame.shape[0], :w] = left_frame
    board[:right_frame.shape[0], w + 32:] = right_frame
    board = color(board)
    facts = [['配准结论', '通过' if attempt['accepted'] else attempt.get('reason', '部件几何不一致')],
             ['重投影阈值', f'{result.settings.ransac_px:g} px']]
    for i, anchor in enumerate(anchors, 1):
        source = coordinates(anchor['source'] - left_origin)
        endpoint = coordinates(anchor.get('matched', anchor['predicted']) - right_origin + [w + 32, 0])
        ink = GREEN if anchor.get('inlier') else RED if 'inlier' in anchor else AMBER
        if 'matched' in anchor:
            cv2.line(board, source, endpoint, ink, 1, cv2.LINE_AA)
        if 'projected' in anchor:
            projected = coordinates(anchor['projected'] - right_origin + [w + 32, 0])
            cv2.circle(board, projected, 5, ink, 1)
            cv2.line(board, projected, endpoint, ink, 1)
        for point in (source, endpoint):
            cv2.circle(board, point, 3, ink, -1, cv2.LINE_AA)
            label(board, str(i), (point[0] + 5, point[1] - 5), ink)
        outcome = anchor.get('reason', '匹配通过')
        if 'error' in anchor:
            outcome = f'{"内点" if anchor["inlier"] else "外点"} · {anchor["error"]:.2f} px'
        facts.append([f'锚点 {i}', outcome])
    if 'matrix' in attempt:
        facts.extend([['内点数', f'{sum(a.get("inlier", False) for a in anchors)} / {len(anchors)}'],
                      ['平移', pair_text(attempt['matrix'][:, 2]) + ' px'],
                      ['旋转 / 缩放', f'{attempt["rotation"]:.2f}° / {attempt["scale"]:.3f}'],
                      ['内点相关分中位数', f'{attempt["median"]:.3f} / 门槛 {attempt["score_floor"]:.2f}'],
                      ['锚点分布', f'{attempt["spread"]:.2f} / 门槛 10']])
    return {'images': [picture('参考图（左）与当前帧（右）', board)], 'facts': facts}


def rim_view(result):
    data = result.trace.rim
    row = result.rows[result.trace.hole]
    facts = [['孔位', result.trace.hole], ['结论', row.location_reason or '孔缘已核对']]
    if 'predicted' in data:
        facts.append(['预测孔心', pair_text(data['predicted'])])
    if 'points' not in data:
        if 'margin' in data:
            facts.append(['采样区域半宽 / 半高', pair_text(data['margin']) + ' px'])
        return {'images': [], 'facts': facts}
    points = data['points']
    clip, origin = crop_region(result.trace.gray, points, 12)
    clip = color(zoom(clip))
    pix = np.rint((points - origin) * 4).astype(int)
    middle = np.rint((pix[:32] + pix[32:]) / 2).astype(np.int32)
    cv2.polylines(clip, [middle], True, WHITE, 1, cv2.LINE_AA)
    for inner, outer, passed in zip(pix[:32], pix[32:], data['directions']):
        ink = GREEN if passed else RED
        cv2.line(clip, tuple(inner), tuple(outer), ink, 1, cv2.LINE_AA)
        cv2.circle(clip, tuple(inner), 2, ink, -1)
        cv2.circle(clip, tuple(outer), 3, ink, 1)
    predicted = coordinates((data['predicted'] - origin) * 4)
    cv2.drawMarker(clip, predicted, AMBER, cv2.MARKER_CROSS, 15, 2)
    candidate = data['candidate']
    center = coordinates((data['centers'][candidate] - origin) * 4)
    cv2.drawMarker(clip, center, GREEN if data['accepted'] else RED, cv2.MARKER_TILTED_CROSS, 15, 2)
    shifts = data['shifts'].astype(int)
    offset = shifts.min(axis=0)
    xy = (shifts - offset) // 2
    dimensions = xy.max(axis=0) + 1
    scored = np.full(tuple(dimensions[::-1]), -1., np.float32)
    np.maximum.at(scored, (xy[:, 1], xy[:, 0]), data['raw_scores'])
    image = zoom(heatmap(scored, 0, 68), 20)
    pos = tuple(int(v) for v in xy[candidate]*20+10)
    cv2.drawMarker(image, pos, WHITE, cv2.MARKER_CROSS, 14, 1)
    eligible = np.full(scored.shape, -1., np.float32)
    valid_xy = xy[data['supported']]
    np.maximum.at(eligible, (valid_xy[:, 1], valid_xy[:, 0]), data['scores'][data['supported']])
    after = heatmap(eligible, 0, 68)
    after[eligible < 0] = (12, 20, 28)
    after = zoom(after, 20)
    cv2.drawMarker(after, pos, WHITE, cv2.MARKER_CROSS, 14, 1)
    facts.extend([['候选中心', pair_text(data['centers'][candidate])],
                  ['孔缘分', f'{data["scores"][candidate]:.2f} / 门槛 {data["minimum"]:g}'],
                  ['覆盖率', f'{data["coverage"][candidate]:.1%}'],
                  ['分区覆盖', ' / '.join(f'{v:.0%}' for v in data['quadrant'])],
                  ['亮度差门槛', f'外 − 内 > {result.settings.rim_delta:g}']])
    if row.center is not None:
        facts.append(['最终孔心', pair_text(row.center)])
    samples = [{'inner': int(a), 'outer': int(b), 'delta': int(c), 'accepted': bool(ok)}
               for a, b, c, ok in zip(data['values'][:32], data['values'][32:],
                                      data['difference'], data['directions'])]
    return {'images': [picture('孔缘采样 · 圆点为内侧，空心圈为外侧', clip),
                       picture('候选孔缘分 · 覆盖率筛选前，0–68', image),
                       picture('候选孔缘分 · 筛选后，深色格为剔除', after)],
            'facts': facts, 'samples': samples}


def render_stage(result, raw, reference, stage, attempt_index, anchor_index):
    attempts = result.trace.attempts
    attempt = None if not attempts else attempts[min(attempt_index, len(attempts) - 1)]
    if stage == 'input':
        view = inputs(result, raw)
    elif stage in ('anchors', 'fit') and result.trace.part is not None:
        data = result.trace.part
        facts = [['部件', data['group']], ['定位', '全图局部特征重搜' if data['search'] else '当前帧孔组匹配'],
                 ['孔周结构匹配', f"{data['supported']}/{data['total']}"]]
        if data['pose'] is not None:
            facts.append(['部件缩放', f"{np.linalg.norm(data['pose'][0, :2]):.2f}"])
        view = {'images': [overlay(base.upright(raw), result.rows, result.group_holes, result.trace.hole)],
                'facts': facts}
    elif stage == 'anchors':
        view = anchors(result, attempt, anchor_index)
    elif stage == 'fit':
        view = fit(result, attempt, reference)
    elif stage == 'rim':
        view = rim_view(result)
    else:
        row = result.rows[result.trace.hole]
        view = {'images': [overlay(base.upright(raw), result.rows, result.group_holes, result.trace.hole)],
                'facts': [['已定位', f'{result.located}/{len(result.rows)}'],
                          ['选中孔', result.trace.hole], ['定位原因', row.location_reason or '孔缘已核对']]}
    view['attempts'] = [f'{MODES[a["mode"]]} · {"通过" if a["accepted"] else "未通过"}' for a in attempts]
    view['anchor_count'] = len(attempt['anchors']) if attempt else 0
    if stage == 'anchors' and result.trace.coarse is not None:
        view['anchor_count'] = max(view['anchor_count'], len(result.trace.coarse['planes']))
    return view
