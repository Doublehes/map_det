"""Planning head inference visualization: decode + 3-panel rendering (numpy/OpenCV only).

All rendered text is ASCII because OpenCV Hershey fonts do not support CJK.
"""
import cv2
import numpy as np

CMD_NAMES = ('STRAIGHT', 'LEFT', 'RIGHT')
CMD_TAGS = ('S', 'L', 'R')

# ego_status valid dimensions: [0,1,5,6,7,9]
EGO_VALID_FIELDS = (
    (0, 'ax', 'm/s2'),
    (1, 'ay', 'm/s2'),
    (5, 'yaw_rate', 'rad/s'),
    (6, 'vx', 'm/s'),
    (7, 'vy', 'm/s'),
    (9, 'yaw', 'rad'),
)
EGO_VALID_IDX = tuple(i for i, _, _ in EGO_VALID_FIELDS)

# BGR colors (aligned with tools/infer.py: GT green, Pred blue)
COL_BG = (25, 25, 25)
COL_GRID = (50, 50, 50)
COL_GT = (0, 255, 0)
COL_PRED = (255, 0, 0)
COL_PRED_DIM = (110, 70, 0)
COL_OTHER_CMD = (90, 90, 90)
COL_TEXT = (190, 190, 190)
COL_TEXT_DIM = (130, 130, 130)


def _to_np(x):
    if hasattr(x, 'detach'):
        x = x.detach()
    if hasattr(x, 'cpu'):
        x = x.cpu()
    if hasattr(x, 'numpy'):
        x = x.numpy()
    return np.asarray(x)


def _softmax(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)


def _sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


def decode_planning(planning_out, batch=None):
    """Decode PlanningHead forward output into numpy view data.

    planning_out: dict with plan_cls (B,3,6), plan_delta (B,3,6,6,2),
                  cmd_logits (B,3), plan_status (B,10)
    batch: optional dict; GT is used only when BOTH plan_abs_gt and cmd_gt exist.
    """
    if planning_out is None:
        raise ValueError('planning_out is None')

    plan_cls = _to_np(planning_out['plan_cls']).astype(np.float32)
    plan_delta = _to_np(planning_out['plan_delta']).astype(np.float32)
    cmd_logits = _to_np(planning_out['cmd_logits']).astype(np.float32)
    plan_status = _to_np(planning_out['plan_status']).astype(np.float32)

    # take B=1 item 0
    cmd_prob = _softmax(cmd_logits[0])                  # (3,) semantic order
    mode_score = _sigmoid(plan_cls[0])                  # (3, 6)
    delta = plan_delta[0]                               # (3, 6, T, 2)
    plan_abs = np.concatenate(
        [np.zeros((delta.shape[0], delta.shape[1], 1, 2), dtype=np.float32),
         np.cumsum(delta, axis=-2).astype(np.float32)],
        axis=-2,
    )                                                   # (3, 6, T+1, 2)
    sel_cmd = int(np.argmax(cmd_prob))
    sel_mode = int(np.argmax(mode_score[sel_cmd]))

    vis = {
        'cmd_prob': cmd_prob,
        'mode_score': mode_score,
        'plan_abs': plan_abs,
        'sel_cmd': sel_cmd,
        'sel_mode': sel_mode,
        'status_pred': plan_status[0].astype(np.float32),
        'has_gt': False,
        'gt_cmd': None,
        'gt_abs': None,
        'gt_best_mode': None,
        'l2_3s_sel': None,
        'l2_3s_best': None,
        'l2_3s_oracle18': None,
        'cmd_ok': None,
        'status_gt': None,
        'status_valid': None,
    }

    have_get = batch is not None and hasattr(batch, 'get')
    gt_abs_t = batch.get('plan_abs_gt') if have_get else None
    gt_cmd_t = batch.get('cmd_gt') if have_get else None
    if gt_abs_t is not None and gt_cmd_t is not None:
        gt_abs = _to_np(gt_abs_t).astype(np.float32)
        if gt_abs.ndim == 3:
            gt_abs = gt_abs[0]
        gt_abs = gt_abs[:plan_abs.shape[-2], :2]
        gt_cmd = int(_to_np(gt_cmd_t).reshape(-1)[0])
        if not (0 <= gt_cmd < plan_abs.shape[0]):
            raise ValueError(f'gt_cmd out of range: {gt_cmd}')

        # WTA best mode: identical to PlanningHead.loss
        #   pred_steps: 6-step cumsum (origin excluded), (6 modes, T, 2)
        #   gt_steps:   6-step cumsum, (T, 2)
        #   dist = norm per step, mean over T -> argmin
        pred_steps = np.cumsum(plan_abs[gt_cmd, :, 1:], axis=-2).astype(np.float32)
        gt_steps = np.cumsum(gt_abs[1:], axis=0).astype(np.float32)
        wta_dist = np.linalg.norm(
            pred_steps - gt_steps[None, :, :], axis=-1).mean(axis=-1)
        gt_best_mode = int(np.argmin(wta_dist))

        # endpoint L2 at t=3s (unclipped real coordinates)
        pred_end = plan_abs[:, :, -1, :]                # (3, 6, 2)
        gt_end = gt_abs[-1]                             # (2,)
        end_dist = np.linalg.norm(
            pred_end - gt_end[None, None, :], axis=-1)  # (3, 6)
        l2_sel = float(end_dist[sel_cmd, sel_mode])
        l2_best = float(end_dist[gt_cmd, gt_best_mode])
        l2_oracle = float(np.min(end_dist))

        status_gt_t = batch.get('ego_status') if have_get else None
        status_valid_t = batch.get('ego_status_valid') if have_get else None
        status_gt = _to_np(status_gt_t).astype(np.float32) if status_gt_t is not None else None
        if status_gt is not None and status_gt.ndim == 2:
            status_gt = status_gt[0]
        status_valid = _to_np(status_valid_t).astype(np.float32) if status_valid_t is not None else None
        if status_valid is not None and status_valid.ndim == 2:
            status_valid = status_valid[0]
        if status_valid is None:
            status_valid = np.zeros(plan_status.shape[-1], dtype=np.float32)
            status_valid[list(EGO_VALID_IDX)] = 1.0

        vis.update({
            'has_gt': True,
            'gt_cmd': gt_cmd,
            'gt_abs': gt_abs,
            'gt_best_mode': gt_best_mode,
            'l2_3s_sel': l2_sel,
            'l2_3s_best': l2_best,
            'l2_3s_oracle18': l2_oracle,
            'cmd_ok': bool(sel_cmd == gt_cmd),
            'gt_wta_dist': wta_dist,
            'status_gt': status_gt,
            'status_valid': status_valid,
        })
    return vis


def _world_to_panel(pts, pc_range, pw, ph):
    pts = np.asarray(pts, dtype=np.float32)
    x_min, y_min, _, x_max, y_max, _ = pc_range
    col = ((pts[:, 0] - x_min) / (x_max - x_min) * pw).astype(np.int32)
    row = ((y_max - pts[:, 1]) / (y_max - y_min) * ph).astype(np.int32)
    return np.stack([col, row], axis=1)


def clip_polyline(pts, w, h):
    """Clip a pixel polyline segment-by-segment to the panel rectangle.

    Returns a list of ((x0, y0), (x1, y1)) integer segments inside [0, w-1] x [0, h-1].
    """
    pts = np.asarray(pts)
    segs = []
    rect = (0, 0, int(w) - 1, int(h) - 1)
    for i in range(len(pts) - 1):
        p0 = (int(round(float(pts[i, 0]))), int(round(float(pts[i, 1]))))
        p1 = (int(round(float(pts[i + 1, 0]))), int(round(float(pts[i + 1, 1]))))
        ok, q0, q1 = cv2.clipLine(rect, p0, p1)
        if ok:
            segs.append((q0, q1))
    return segs


def _put_text_box(panel, text, org, scale, color, thickness=1, pad=2, alpha=0.6):
    """Draw text over a translucent dark box for readability on grid/trajectory."""
    (tw, th), base = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = int(org[0]), int(org[1])
    x0 = max(0, x - pad)
    y0 = max(0, y - th - pad)
    x1 = min(panel.shape[1] - 1, x + tw + pad)
    y1 = min(panel.shape[0] - 1, y + base + pad)
    overlay = panel.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), COL_BG, -1)
    cv2.addWeighted(overlay, alpha, panel, 1.0 - alpha, 0, panel)
    cv2.putText(panel, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness)


def _draw_traj(panel, traj, pc_range, color, thickness, dot_radius=2):
    pw, ph = panel.shape[1], panel.shape[0]
    pix = _world_to_panel(traj, pc_range, pw, ph)
    for q0, q1 in clip_polyline(pix, pw, ph):
        cv2.line(panel, q0, q1, color, thickness, lineType=cv2.LINE_AA)
    if dot_radius > 0:
        for p in pix:
            x, y = int(p[0]), int(p[1])
            if 0 <= x < pw and 0 <= y < ph:
                cv2.circle(panel, (x, y), dot_radius, color, -1)
    return pix


def _panel_grid(panel, pc_range):
    pw, ph = panel.shape[1], panel.shape[0]
    x_min, y_min, _, x_max, y_max, _ = pc_range
    for x in range(int(np.floor(x_min)), int(np.ceil(x_max)) + 1, 5):
        px = int((x - x_min) / (x_max - x_min) * pw)
        cv2.line(panel, (px, 0), (px, ph), COL_GRID, 1)
    for y in range(int(np.floor(y_min)), int(np.ceil(y_max)) + 1, 5):
        py = int((y_max - y) / (y_max - y_min) * ph)
        cv2.line(panel, (0, py), (pw, py), COL_GRID, 1)


def _draw_panel_traj(panel, vis, pc_range, tag):
    """Panel 1: Planning BEV Trajectories."""
    pw, ph = panel.shape[1], panel.shape[0]
    panel[:] = COL_BG
    _panel_grid(panel, pc_range)

    x_min, y_min, _, x_max, y_max, _ = pc_range
    scale = pw / float(x_max - x_min) if x_max != x_min else 0.0
    plan_abs = vis['plan_abs']
    mode_score = vis['mode_score']
    sel_cmd = vis['sel_cmd']
    sel_mode = vis['sel_mode']

    # non-selected command branches: top-1 mode each, thin gray
    for cmd in range(plan_abs.shape[0]):
        if cmd == sel_cmd:
            continue
        m = int(np.argmax(mode_score[cmd]))
        _draw_traj(panel, plan_abs[cmd, m], pc_range, COL_OTHER_CMD, 1, dot_radius=1)

    # selected command branch: 6 modes dim blue, selected mode bright blue thick
    for m in range(plan_abs.shape[1]):
        if m == sel_mode:
            continue
        _draw_traj(panel, plan_abs[sel_cmd, m], pc_range, COL_PRED_DIM, 1, dot_radius=1)
    sel_pix = _draw_traj(panel, plan_abs[sel_cmd, sel_mode], pc_range,
                         COL_PRED, 2, dot_radius=2)

    # GT trajectory
    gt_pix = None
    if vis['has_gt']:
        gt_pix = _draw_traj(panel, vis['gt_abs'], pc_range, COL_GT, 2, dot_radius=2)

    # ego marker at origin (drawn last so it stays visible)
    ex = int((0.0 - x_min) / (x_max - x_min) * pw)
    ey = int((y_max - 0.0) / (y_max - y_min) * ph)
    tri = np.array([[ex, ey - 10], [ex - 7, ey + 6], [ex + 7, ey + 6]], dtype=np.int32)
    cv2.fillPoly(panel, [tri], (180, 180, 180))
    cv2.arrowedLine(panel, (ex, ey), (ex + 40, ey), (110, 110, 110), 2, tipLength=0.3)

    # endpoint tag for selected trajectory
    sx, sy = int(sel_pix[-1, 0]), int(sel_pix[-1, 1])
    if 0 <= sx < pw and 0 <= sy < ph:
        cv2.circle(panel, (sx, sy), 4, COL_PRED, -1)
        tx = min(max(sx + 5, 2), pw - 14)
        ty = min(max(sy - 4, 12), ph - 4)
        cv2.putText(panel, CMD_TAGS[sel_cmd], (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL_PRED, 1)
    if gt_pix is not None:
        gx, gy = int(gt_pix[-1, 0]), int(gt_pix[-1, 1])
        if 0 <= gx < pw and 0 <= gy < ph:
            cv2.circle(panel, (gx, gy), 4, COL_GT, -1)

    title = f'Planning BEV ({scale:.0f} px/m)  sel={CMD_NAMES[sel_cmd]} m{sel_mode}'
    _put_text_box(panel, title, (8, 18), 0.42, (220, 220, 220))
    if tag:
        (tw, _), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        _put_text_box(panel, tag, (pw - tw - 6, 18), 0.4, (140, 140, 140))

    if vis['has_gt']:
        legend = 'GT(green)=non_causal_oracle  Sel(blue)  Alt(dim)  OtherCmd(gray)'
    else:
        legend = 'Sel(blue)  Alt(dim)  OtherCmd(gray)  no GT'
    _put_text_box(panel, legend, (8, 34), 0.36, COL_TEXT_DIM)


def _draw_panel_modes(panel, vis):
    """Panel 2: 3x6 mode score matrix."""
    pw, ph = panel.shape[1], panel.shape[0]
    panel[:] = COL_BG
    mode_score = vis['mode_score']
    cmd_prob = vis['cmd_prob']
    sel_cmd = vis['sel_cmd']
    sel_mode = vis['sel_mode']
    has_gt = vis['has_gt']

    cv2.putText(panel, 'Mode scores sigmoid(plan_cls)  [raw, not calibrated]',
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, COL_TEXT, 1)

    for r in range(mode_score.shape[0]):
        y0 = 30 + r * 74
        label = f'{CMD_NAMES[r]}  p={cmd_prob[r]:.2f}'
        col_label = (255, 255, 255) if r == sel_cmd else COL_TEXT
        cv2.putText(panel, label, (14, y0 + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, col_label, 1)

        is_gt_row = bool(has_gt and r == vis['gt_cmd'])
        if is_gt_row:
            cv2.rectangle(panel, (4, y0 - 1), (pw - 5, y0 + 13), COL_GT, 1)
            cv2.putText(panel, 'GT', (pw - 34, y0 + 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL_GT, 1)

        for c in range(mode_score.shape[1]):
            x0 = 8 + c * 85
            cy0 = y0 + 16
            cw, ch = 80, 50
            score = float(mode_score[r, c])
            selected = (r == sel_cmd and c == sel_mode)
            cv2.putText(panel, f'{score:.2f}', (x0 + 4, cy0 + 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (235, 235, 235) if selected else (200, 200, 200), 1)
            cv2.rectangle(panel, (x0 + 4, cy0 + 25), (x0 + 74, cy0 + 37),
                          (55, 55, 55), -1)
            bw = int(round(score * 70))
            if bw > 0:
                cv2.rectangle(panel, (x0 + 4, cy0 + 25), (x0 + 4 + bw, cy0 + 37),
                              COL_PRED if selected else COL_PRED_DIM, -1)
            if selected:
                cv2.rectangle(panel, (x0, cy0), (x0 + cw - 1, cy0 + ch - 1),
                              COL_PRED, 2)
            if bool(has_gt and r == vis['gt_cmd'] and c == vis['gt_best_mode']):
                cv2.circle(panel, (x0 + cw - 10, cy0 + 10), 4, COL_GT, -1)


def _draw_panel_status(panel, vis, note=''):
    """Panel 3: command probabilities, ego_status table, metrics."""
    pw, ph = panel.shape[1], panel.shape[0]
    panel[:] = COL_BG
    cmd_prob = vis['cmd_prob']
    sel_cmd = vis['sel_cmd']
    has_gt = vis['has_gt']

    cv2.putText(panel, 'Status & Metrics', (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL_TEXT, 1)

    # command raw probability bars
    for r in range(cmd_prob.shape[0]):
        y = 30 + r * 19
        is_sel = (r == sel_cmd)
        is_gt = bool(has_gt and r == vis['gt_cmd'])
        cv2.putText(panel, CMD_NAMES[r], (8, y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (255, 255, 255) if is_sel else (200, 200, 200), 1)
        cv2.rectangle(panel, (78, y), (258, y + 9), (55, 55, 55), -1)
        bw = int(round(float(cmd_prob[r]) * 180))
        if bw > 0:
            cv2.rectangle(panel, (78, y), (78 + bw, y + 9),
                          COL_PRED if is_sel else COL_PRED_DIM, -1)
        cv2.putText(panel, f'{cmd_prob[r]:.2f}', (266, y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (215, 215, 215), 1)
        if is_sel:
            cv2.putText(panel, 'sel', (320, y + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, COL_PRED, 1)
        if is_gt:
            cv2.putText(panel, 'GT', (356, y + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, COL_GT, 1)

    # ego_status valid dimensions table (header aligned with value columns)
    cv2.putText(panel, 'ego_status (valid dims)', (8, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (170, 170, 170), 1)
    cv2.putText(panel, 'pred', (190, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (170, 170, 170), 1)
    cv2.putText(panel, 'gt', (315, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (170, 170, 170), 1)
    status_pred = vis['status_pred']
    status_gt = vis['status_gt'] if has_gt else None
    for i, (idx, name, unit) in enumerate(EGO_VALID_FIELDS):
        y = 118 + i * 15
        label = f'{name} ({unit})'
        cv2.putText(panel, label, (8, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.36, (165, 165, 165), 1)
        pred_val = float(status_pred[idx]) if idx < len(status_pred) else 0.0
        cv2.putText(panel, f'{pred_val:+.3f}', (190, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (225, 225, 225), 1)
        if status_gt is not None and idx < len(status_gt):
            gt_val = float(status_gt[idx])
            cv2.putText(panel, f'{gt_val:+.3f}', (315, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, COL_GT, 1)
        else:
            cv2.putText(panel, '-', (315, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, COL_TEXT_DIM, 1)

    # metrics
    if has_gt:
        metric = (f'L2@3s sel={vis["l2_3s_sel"]:.2f}m  '
                  f'best={vis["l2_3s_best"]:.2f}m  '
                  f'oracle18={vis["l2_3s_oracle18"]:.2f}m')
        cv2.putText(panel, metric, (8, 212),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.37, (210, 210, 210), 1)
        ok_txt = 'Y' if vis['cmd_ok'] else 'N'
        cmd_line = (f'cmd_ok={ok_txt}  '
                    f'(pred {CMD_NAMES[sel_cmd]} vs gt {CMD_NAMES[vis["gt_cmd"]]})')
        cv2.putText(panel, cmd_line, (8, 228),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.37,
                    COL_GT if vis['cmd_ok'] else (0, 165, 255), 1)
        tail = 'GT=non_causal_oracle'
        if note:
            tail = note + ' | ' + tail
    else:
        cv2.putText(panel, 'no GT', (8, 212),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.37, COL_TEXT_DIM, 1)
        tail = note if note else 'cmd_prob raw (balanced-train prior)'
    if tail:
        cv2.putText(panel, tail, (8, 244),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, COL_TEXT_DIM, 1)


def render_planning_canvas(vis, pc_range, panel_w=520, panel_h=260, gap=15,
                           tag='', note=''):
    """Render Planning panel row: (panel_h, 3*panel_w + 2*gap, 3) uint8 BGR."""
    panels = []
    p1 = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
    _draw_panel_traj(p1, vis, pc_range, tag)
    panels.append(p1)

    p2 = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
    _draw_panel_modes(p2, vis)
    panels.append(p2)

    p3 = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
    _draw_panel_status(p3, vis, note=note)
    panels.append(p3)

    canvas = np.zeros((panel_h, panel_w * 3 + gap * 2, 3), dtype=np.uint8)
    for i, p in enumerate(panels):
        x0 = i * (panel_w + gap)
        canvas[:, x0:x0 + panel_w] = p
    return canvas
