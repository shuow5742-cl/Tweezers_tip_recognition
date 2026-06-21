#!/usr/bin/env python3
"""Detect red/blue painted tweezer tips with distal color-end selection and metal branch fitting.

The painted red and blue regions override the metal endpoint heuristic: each
painted connected component is treated as one tweezer branch tip marker. The
actual tip is the painted region end farther from the image border, i.e. the
inner/distal end of the colored paint.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

DEFAULT_OUTPUT_DIR = Path.cwd() / 'tweezer_tip_results'


def point_dist(a, b) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def border_distance(point, w: int, h: int) -> float:
    x, y = float(point[0]), float(point[1])
    return min(x, w - 1 - x, y, h - 1 - y)


def make_color_masks(image: np.ndarray) -> dict[str, np.ndarray]:
    b, g, r = cv2.split(image)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    red = (((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 168)) & (hsv[:, :, 1] > 55) & (hsv[:, :, 2] > 70))
    blue = ((hsv[:, :, 0] > 90) & (hsv[:, :, 0] < 138) & (hsv[:, :, 1] > 120) & (hsv[:, :, 2] > 50))

    # Channel-dominance cleanup suppresses gray/metal/background pixels while
    # preserving painted tips under highlights.
    red &= ((r.astype(np.int16) > g.astype(np.int16) + 18) | (r.astype(np.int16) > b.astype(np.int16) + 18))
    blue &= ((b.astype(np.int16) > r.astype(np.int16) + 25) | (b.astype(np.int16) > g.astype(np.int16) + 15))

    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    masks = {}
    for name, raw in [('red', red), ('blue', blue)]:
        mask = raw.astype('uint8') * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
        masks[name] = mask
    return masks


def color_response_map(image: np.ndarray, color_name: str) -> np.ndarray:
    b, g, r = cv2.split(image)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1].astype(np.float32) / 255.0
    value = hsv[:, :, 2].astype(np.float32) / 255.0
    if color_name == 'blue':
        dominance = np.maximum(0.0, b.astype(np.float32) - np.maximum(r.astype(np.float32), g.astype(np.float32)))
        hue_weight = ((hsv[:, :, 0] > 80) & (hsv[:, :, 0] < 150)).astype(np.float32)
    else:
        dominance = np.maximum(0.0, r.astype(np.float32) - np.maximum(g.astype(np.float32), b.astype(np.float32)))
        hue_weight = ((hsv[:, :, 0] < 18) | (hsv[:, :, 0] > 165)).astype(np.float32)
    response = dominance * (0.35 + 0.65 * hue_weight) * saturation * value
    return cv2.GaussianBlur(response, (3, 3), 0)


def _point_at_projection(points: np.ndarray, projections: np.ndarray, target: float, axis: np.ndarray, mean: np.ndarray):
    close = np.abs(projections - target) <= 3.0
    if np.count_nonzero(close) >= 4:
        return points[close].mean(axis=0)
    order = np.argsort(np.abs(projections - target))[:max(4, min(18, len(points)))]
    if len(order):
        return points[order].mean(axis=0)
    return mean + axis * target


def _main_body_projection_range(points: np.ndarray, projections: np.ndarray, axis: np.ndarray):
    normal = np.array([-axis[1], axis[0]], dtype=float)
    perp = (points - points.mean(axis=0)) @ normal
    bin_width = 4.0
    bins = np.floor((projections - projections.min()) / bin_width).astype(int)
    rows = []
    for bin_id in range(int(bins.min()), int(bins.max()) + 1):
        mask = bins == bin_id
        count = int(np.count_nonzero(mask))
        if count == 0:
            continue
        if count >= 4:
            width = float(np.percentile(perp[mask], 90) - np.percentile(perp[mask], 10))
        else:
            width = 0.0
        rows.append((bin_id, float(projections[mask].mean()), count, width))
    if not rows:
        return None

    max_count = max(row[2] for row in rows)
    max_width = max(row[3] for row in rows)
    valid = [
        row for row in rows
        if row[2] >= max(16, max_count * 0.18) and row[3] >= max(5.0, max_width * 0.30)
    ]
    if not valid:
        return None

    best_run = []
    current = []
    previous_bin = None
    valid_by_bin = {row[0]: row for row in valid}
    for bin_id in sorted(valid_by_bin):
        if previous_bin is None or bin_id <= previous_bin + 1:
            current.append(valid_by_bin[bin_id])
        else:
            if sum(row[2] for row in current) > sum(row[2] for row in best_run):
                best_run = current
            current = [valid_by_bin[bin_id]]
        previous_bin = bin_id
    if sum(row[2] for row in current) > sum(row[2] for row in best_run):
        best_run = current
    if not best_run:
        return None
    return min(row[1] for row in best_run), max(row[1] for row in best_run)


def _extend_weak_blue_endpoint(image: np.ndarray, endpoint: np.ndarray, mean: np.ndarray) -> tuple[np.ndarray, float]:
    response = color_response_map(image, 'blue')
    h, w = response.shape[:2]
    endpoint = np.array(endpoint, dtype=float)
    direction = endpoint - mean
    norm = np.linalg.norm(direction)
    if norm < 1e-6:
        return endpoint, 0.0
    direction /= norm
    normal = np.array([-direction[1], direction[0]], dtype=float)

    last_good = 0.0
    gap = 0
    for dist in np.arange(0.0, 91.0, 3.0):
        samples = []
        for off in np.arange(-22.0, 23.0, 2.0):
            p = endpoint + direction * dist + normal * off
            x = int(round(p[0]))
            y = int(round(p[1]))
            if 0 <= x < w and 0 <= y < h:
                samples.append(float(response[y, x]))
        if not samples:
            gap += 1
            if gap >= 3:
                break
            continue
        arr = np.array(samples, dtype=float)
        good = float(np.percentile(arr, 85)) >= 5.0 and int(np.count_nonzero(arr > 4.0)) >= 8
        if good:
            last_good = float(dist)
            gap = 0
        else:
            gap += 1
            if gap >= 3 and dist > 12.0:
                break
    if last_good >= 18.0:
        return endpoint + direction * last_good, last_good
    return endpoint, 0.0


def component_candidates(mask: np.ndarray):
    num, labels, stats, centroids = cv2.connectedComponentsWithStats((mask > 0).astype('uint8'), 8)
    candidates = []
    for label in range(1, num):
        x, y, w, h, area = stats[label]
        if area < 120:
            continue
        if w < 8 or h < 8:
            continue
        # Painted tips are compact but not tiny. Area is the dominant signal;
        # very wide full-frame false positives are rejected.
        if w > mask.shape[1] * 0.45 or h > mask.shape[0] * 0.45:
            continue
        candidates.append({
            'label': label,
            'area': int(area),
            'bbox': [int(x), int(y), int(w), int(h)],
            'centroid': [float(centroids[label][0]), float(centroids[label][1])],
            'labels': labels,
        })
    return sorted(candidates, key=lambda c: c['area'], reverse=True)


def _metal_score_maps(image: np.ndarray):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (71, 71)))
    relative_dark = cv2.subtract(background, gray).astype(np.float32)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(grad_x, grad_y)
    darkness = np.maximum(0.0, 165.0 - gray.astype(np.float32))
    score = 0.80 * darkness + 0.85 * relative_dark + 0.25 * gradient
    score = cv2.GaussianBlur(score, (5, 5), 0)
    return gray, score


def _sample_branch_profile(score_map: np.ndarray, tip: np.ndarray, direction: np.ndarray, max_distance: float = 980.0):
    h, w = score_map.shape[:2]
    d = np.array(direction, dtype=float)
    d /= max(1e-6, np.linalg.norm(d))
    normal = np.array([-d[1], d[0]], dtype=float)
    distances = np.arange(28.0, max_distance + 1.0, 12.0)
    values = []
    centers = []
    widths = []
    for dist in distances:
        center = np.array(tip, dtype=float) + d * dist
        samples = []
        offsets = np.arange(-30.0, 31.0, 4.0)
        for off in offsets:
            p = center + normal * off
            x = int(round(p[0]))
            y = int(round(p[1]))
            if 0 <= x < w and 0 <= y < h:
                samples.append(float(score_map[y, x]))
            else:
                samples.append(0.0)
        arr = np.array(samples, dtype=float)
        values.append(float(np.percentile(arr, 88)))
        strong = arr >= max(18.0, np.percentile(arr, 78))
        if np.any(strong):
            idx = np.where(strong)[0]
            widths.append(float(offsets[idx[-1]] - offsets[idx[0]] + 3.0))
        else:
            widths.append(0.0)
        centers.append(center)
    return distances, np.array(values, dtype=float), np.array(widths, dtype=float), centers


def _best_supported_segment(values: np.ndarray, widths: np.ndarray):
    if len(values) == 0:
        return None
    base = float(np.percentile(values, 55))
    high = float(np.percentile(values, 82))
    threshold = max(22.0, base * 0.75, high * 0.42)
    valid = (values >= threshold) & (widths >= 6.0)
    # Bridge short gaps caused by highlights or colored paint edge.
    for i in range(1, len(valid) - 1):
        if not valid[i] and valid[i - 1] and valid[i + 1]:
            valid[i] = True
    best = None
    i = 0
    while i < len(valid):
        if not valid[i]:
            i += 1
            continue
        j = i
        while j < len(valid) and valid[j]:
            j += 1
        seg_len = j - i
        if seg_len >= 4:
            strength = float(values[i:j].mean())
            width = float(widths[i:j].mean())
            # Prefer segments that begin close behind the colored tip and extend far.
            score = strength * seg_len + 18.0 * seg_len - 2.5 * i + 0.6 * width
            if best is None or score > best[0]:
                best = (score, i, j, strength, width)
        i = j
    return best




def clip_point_to_image(point, w: int, h: int):
    return np.array([
        min(max(float(point[0]), 0.0), float(w - 1)),
        min(max(float(point[1]), 0.0), float(h - 1)),
    ], dtype=float)


def local_color_axis_entry(tip: np.ndarray, base: np.ndarray, w: int, h: int, length: float = 180.0):
    direction = np.array(base, dtype=float) - np.array(tip, dtype=float)
    norm = np.linalg.norm(direction)
    if norm < 1e-6:
        return clip_point_to_image(base, w, h)
    direction /= norm
    # The drawn line must start on the metal side of the painted region. If the
    # painted region is long or has been weak-color-extended, a fixed short
    # length can stop inside the color, which violates entry -> base -> tip.
    draw_length = max(float(length), float(norm) + 45.0)
    return clip_point_to_image(np.array(tip, dtype=float) + direction * draw_length, w, h)

def candidate_search_angles(color_axis_angle: float | None, fallback_full: bool = False):
    if color_axis_angle is None or fallback_full:
        return np.arange(0.0, 180.0, 3.0)

    # The painted region axis is already aligned with its metal branch. Search
    # locally first for batch speed; opposite direction is covered by sign below.
    raw = []
    for delta in np.arange(-34.0, 34.01, 2.0):
        raw.append((color_axis_angle + delta) % 180.0)
    return np.array(sorted(set(round(float(a), 2) for a in raw)), dtype=float)


def _fit_metal_branch_line_with_angles(
    score_map: np.ndarray,
    tip,
    color_axis_angle: float | None,
    angles: np.ndarray,
    direction_hint=None,
):
    h, w = score_map.shape[:2]
    tip = np.array(tip, dtype=float)

    hint = None
    if direction_hint is not None:
        hint = np.array(direction_hint, dtype=float)
        if np.linalg.norm(hint) >= 1e-6:
            hint /= np.linalg.norm(hint)
        else:
            hint = None

    options = []
    for angle in angles:
        theta = math.radians(float(angle))
        base_dir = np.array([math.cos(theta), math.sin(theta)], dtype=float)
        for sign in (1.0, -1.0):
            direction = base_dir * sign
            if hint is not None and float(direction @ hint) < 0.25:
                continue
            distances, values, widths, centers = _sample_branch_profile(score_map, tip, direction)
            seg = _best_supported_segment(values, widths)
            if seg is None:
                continue
            score, i, j, strength, width = seg
            if color_axis_angle is not None:
                diff = abs(((angle - color_axis_angle + 90.0) % 180.0) - 90.0)
                score -= 1.6 * min(diff, 45.0)
            # Penalize going immediately out of frame.
            far = centers[j - 1]
            if not (-10 <= far[0] <= w + 10 and -10 <= far[1] <= h + 10):
                score -= 120.0
            options.append((score, direction, distances, values, widths, centers, i, j, strength, width, angle))
    if not options:
        return None
    options.sort(key=lambda item: item[0], reverse=True)
    score, direction, distances, values, widths, centers, i, j, strength, width, angle = options[0]

    # Start the drawn line at the farthest supported metal point, not at the image border.
    entry = centers[j - 1]
    # If support continues to the frame edge, use the last in-frame point on the same line.
    k = j
    gap = 0
    while k < len(centers):
        p = centers[k]
        if not (0 <= p[0] < w and 0 <= p[1] < h):
            break
        local_ok = values[k] >= max(20.0, strength * 0.36) and widths[k] >= 5.0
        if local_ok:
            entry = p
            gap = 0
        else:
            gap += 1
            if gap >= 3:
                break
        k += 1

    entry = clip_point_to_image(entry, w, h)

    return {
        'entry': [round(float(entry[0]), 2), round(float(entry[1]), 2)],
        'metal_angle': round(float((math.degrees(math.atan2(-direction[1], -direction[0])) + 180.0) % 180.0), 2),
        'support_score': round(float(score), 2),
        'support_strength': round(float(strength), 2),
        'support_width': round(float(width), 2),
        'support_samples': int(j - i),
        'search_angle': round(float(angle), 2),
    }


def fit_metal_branch_line(score_map: np.ndarray, tip, color_axis_angle: float | None = None, direction_hint=None):
    fit = _fit_metal_branch_line_with_angles(score_map, tip, color_axis_angle, candidate_search_angles(color_axis_angle), direction_hint)
    if fit is not None:
        fit['angle_search'] = 'local'
        return fit
    fit = _fit_metal_branch_line_with_angles(
        score_map,
        tip,
        color_axis_angle,
        candidate_search_angles(color_axis_angle, fallback_full=True),
        direction_hint,
    )
    if fit is not None:
        fit['angle_search'] = 'full_fallback'
    return fit



def endpoint_extension_score(score_map: np.ndarray, endpoint: np.ndarray, outward_dir: np.ndarray) -> float:
    d = np.array(outward_dir, dtype=float)
    if np.linalg.norm(d) < 1e-6:
        return -1e9
    d /= np.linalg.norm(d)
    distances, values, widths, _centers = _sample_branch_profile(score_map, endpoint, d, max_distance=340.0)
    if len(values) == 0:
        return -1e9
    seg = _best_supported_segment(values, widths)
    if seg is None:
        return -1e9
    score, i, j, strength, width = seg
    # Shaft-side paint end has metal support immediately beyond the color.
    # Distal tip end should have little or delayed support beyond it.
    near = values[:min(10, len(values))]
    near_width = widths[:min(10, len(widths))]
    near_score = float(np.mean(near) + 3.0 * np.mean(near_width)) if len(near) else 0.0
    return float(score + 1.6 * near_score - 4.0 * i + 0.4 * width + 0.2 * strength)


def entry_order_dot(entry, base, tip) -> float:
    entry = np.array(entry, dtype=float)
    base = np.array(base, dtype=float)
    tip = np.array(tip, dtype=float)
    return float((entry - base) @ (tip - base))


def boundary_inward_penalty(entry, base, tip, w: int, h: int, metal_fit: dict) -> tuple[float, dict]:
    entry_bd = border_distance(entry, w, h)
    base_bd = border_distance(base, w, h)
    tip_bd = border_distance(tip, w, h)
    low_confidence = bool(metal_fit.get('fallback')) or metal_fit.get('support_samples', 99) < 32 or metal_fit.get('support_score', 99999.0) < 3600.0
    near_boundary = min(entry_bd, base_bd, tip_bd) < 100.0
    tip_points_outward = tip_bd < base_bd
    penalty = 0.0
    if low_confidence and near_boundary and tip_points_outward:
        penalty = 12000.0 + 80.0 * (base_bd - tip_bd)
    debug = {
        'entry_border_distance': round(float(entry_bd), 2),
        'base_border_distance': round(float(base_bd), 2),
        'tip_border_distance': round(float(tip_bd), 2),
        'boundary_low_confidence': bool(low_confidence),
        'boundary_inward_penalty': round(float(penalty), 2),
    }
    return penalty, debug


def maybe_force_inward_endpoint_order(base: np.ndarray, tip: np.ndarray, entry: np.ndarray, w: int, h: int, metal_fit: dict):
    base_bd = border_distance(base, w, h)
    tip_bd = border_distance(tip, w, h)
    low_confidence = bool(metal_fit.get('fallback')) or metal_fit.get('support_samples', 99) < 32 or metal_fit.get('support_score', 99999.0) < 3600.0
    if not low_confidence:
        return base, tip, entry, None
    # In blurry edge cases the true tip is the inward end of the branch; the
    # handle/entry side is the outward end near the frame border.
    if tip_bd >= base_bd:
        return base, tip, entry, None
    forced_base = tip
    forced_tip = base
    forced_entry = local_color_axis_entry(forced_tip, forced_base, w, h)
    return forced_base, forced_tip, forced_entry, 'forced_inward_order'


def build_branch_candidate(
    image_score_map: np.ndarray,
    base: np.ndarray,
    tip: np.ndarray,
    shaft_end_score: float,
    tip_end_score: float,
    color_name: str,
    comp: dict,
    h: int,
    w: int,
    endpoint_label: str,
):
    base = np.array(base, dtype=float)
    tip = np.array(tip, dtype=float)
    direction = tip - base
    if np.linalg.norm(direction) < 1.0:
        direction = np.array([1.0, 0.0], dtype=float)
    direction = direction / max(1e-6, np.linalg.norm(direction))
    color_axis_angle = float((math.degrees(math.atan2(direction[1], direction[0])) + 180.0) % 180.0)

    metal_fit = fit_metal_branch_line(image_score_map, tip, color_axis_angle, direction_hint=base - tip)
    if metal_fit is None:
        entry = local_color_axis_entry(tip, base, w, h)
        metal_fit = {'entry': [round(float(entry[0]), 2), round(float(entry[1]), 2)], 'fallback': 'color_axis_no_metal_fit'}
    elif metal_fit.get('support_samples', 0) < 28 or metal_fit.get('support_score', 0.0) < 3000.0:
        entry = local_color_axis_entry(tip, base, w, h)
        metal_fit = dict(metal_fit)
        metal_fit['entry_before_weak_fit_fallback'] = metal_fit['entry']
        metal_fit['entry'] = [round(float(entry[0]), 2), round(float(entry[1]), 2)]
        metal_fit['fallback'] = 'short_color_axis_for_weak_metal_fit'
    entry = metal_fit['entry']

    base, tip, entry, forced_order_note = maybe_force_inward_endpoint_order(base, tip, entry, w, h, metal_fit)
    if forced_order_note is not None:
        metal_fit = dict(metal_fit)
        metal_fit['forced_order_note'] = forced_order_note
        metal_fit['entry'] = [round(float(entry[0]), 2), round(float(entry[1]), 2)]

    order_dot = entry_order_dot(entry, base, tip)
    support_score = float(metal_fit.get('support_score', 0.0))
    support_samples = float(metal_fit.get('support_samples', 0.0))
    raw_endpoint_margin = float(shaft_end_score - tip_end_score)
    endpoint_margin = float(np.clip(raw_endpoint_margin, -6000.0, 6000.0))
    quality = support_score + 55.0 * support_samples + 0.35 * endpoint_margin
    if metal_fit.get('fallback'):
        quality -= 1800.0
    if order_dot > 0:
        quality -= 5000.0 + 0.01 * order_dot
    boundary_penalty, boundary_debug = boundary_inward_penalty(entry, base, tip, w, h, metal_fit)
    quality -= boundary_penalty

    return {
        'color': color_name,
        'area': comp['area'],
        'bbox': comp['bbox'],
        'centroid': [round(float(v), 2) for v in comp['centroid']],
        'entry': [round(float(entry[0]), 2), round(float(entry[1]), 2)],
        'tip': [round(float(tip[0]), 2), round(float(tip[1]), 2)],
        'base_end': [round(float(base[0]), 2), round(float(base[1]), 2)],
        'angle': round(color_axis_angle, 2),
        'metal_fit': metal_fit,
        'endpoint_scores': {'shaft_end_score': round(float(shaft_end_score), 2), 'tip_end_score': round(float(tip_end_score), 2)},
        'endpoint_margin': round(endpoint_margin, 2),
        'raw_endpoint_margin': round(raw_endpoint_margin, 2),
        'entry_order_dot': round(float(order_dot), 2),
        'boundary_direction': boundary_debug,
        'candidate_quality': round(float(quality), 2),
        'endpoint_label': endpoint_label,
        'tip_border_distance': round(float(border_distance(tip, w, h)), 2),
        'method': 'painted_color_endpoint_constrained',
    }


def _orient(a, b, c) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def segments_cross(a, b, c, d) -> bool:
    o1 = _orient(a, b, c)
    o2 = _orient(a, b, d)
    o3 = _orient(c, d, a)
    o4 = _orient(c, d, b)
    eps = 1e-6
    if abs(o1) < eps or abs(o2) < eps or abs(o3) < eps or abs(o4) < eps:
        return False
    return (o1 * o2 < 0) and (o3 * o4 < 0)


def branches_cross(branches) -> bool:
    if len(branches) != 2:
        return False
    return segments_cross(branches[0]['entry'], branches[0]['tip'], branches[1]['entry'], branches[1]['tip'])


def _copy_with_entry(branch: dict, entry, note: str):
    updated = dict(branch)
    updated['entry'] = [round(float(entry[0]), 2), round(float(entry[1]), 2)]
    fit = dict(updated.get('metal_fit', {}))
    fit['entry_before_pair_constraint'] = branch.get('entry')
    fit['entry'] = updated['entry']
    fit['pair_constraint'] = note
    updated['metal_fit'] = fit
    updated['entry_order_dot'] = round(entry_order_dot(updated['entry'], updated['base_end'], updated['tip']), 2)
    return updated


def enforce_non_crossing_pair(branches, image_shape):
    if len(branches) != 2 or not branches_cross(branches):
        return branches

    h, w = image_shape[:2]
    first, second = branches

    swapped = [
        _copy_with_entry(first, second['entry'], 'swapped_entries_to_avoid_crossing'),
        _copy_with_entry(second, first['entry'], 'swapped_entries_to_avoid_crossing'),
    ]
    if not branches_cross(swapped) and all(b.get('entry_order_dot', 0.0) <= 0.0 for b in swapped):
        return swapped

    local = [
        _copy_with_entry(
            first,
            local_color_axis_entry(np.array(first['tip'], dtype=float), np.array(first['base_end'], dtype=float), w, h),
            'short_color_axis_to_avoid_crossing',
        ),
        _copy_with_entry(
            second,
            local_color_axis_entry(np.array(second['tip'], dtype=float), np.array(second['base_end'], dtype=float), w, h),
            'short_color_axis_to_avoid_crossing',
        ),
    ]
    if not branches_cross(local):
        return local

    color_only = [
        _copy_with_entry(first, first['base_end'], 'color_segment_only_to_avoid_crossing'),
        _copy_with_entry(second, second['base_end'], 'color_segment_only_to_avoid_crossing'),
    ]
    return color_only


def analyze_component(image: np.ndarray, mask: np.ndarray, comp: dict, color_name: str, image_score_map: np.ndarray):
    h, w = mask.shape[:2]
    ys, xs = np.where(comp['labels'] == comp['label'])
    points = np.column_stack([xs.astype(float), ys.astype(float)])
    if len(points) < 20:
        return None

    mean = points.mean(axis=0)
    centered = points - mean
    _u, _s, vh = np.linalg.svd(centered, full_matrices=False)
    axis = vh[0]
    axis /= max(1e-6, np.linalg.norm(axis))
    projections = centered @ axis

    lo = np.percentile(projections, 1.0)
    hi = np.percentile(projections, 99.0)
    lo_pts = points[projections <= lo + 2.0]
    hi_pts = points[projections >= hi - 2.0]
    p_lo = lo_pts.mean(axis=0) if len(lo_pts) else mean + axis * projections.min()
    p_hi = hi_pts.mean(axis=0) if len(hi_pts) else mean + axis * projections.max()
    endpoint_refinement = {'initial_lo': [round(float(v), 2) for v in p_lo], 'initial_hi': [round(float(v), 2) for v in p_hi]}

    if color_name == 'red':
        body_range = _main_body_projection_range(points, projections, axis)
        if body_range is not None:
            body_lo, body_hi = body_range
            # Red/brown fibers can create a thin axial tail. Clamp only when the
            # tail is long enough to matter; normal rounded paint ends move only
            # by a few pixels.
            if lo < body_lo - 12.0:
                p_lo = _point_at_projection(points, projections, body_lo, axis, mean)
                endpoint_refinement['red_lo_tail_trim_px'] = round(float(body_lo - lo), 2)
            if hi > body_hi + 12.0:
                p_hi = _point_at_projection(points, projections, body_hi, axis, mean)
                endpoint_refinement['red_hi_tail_trim_px'] = round(float(hi - body_hi), 2)
            endpoint_refinement['red_body_projection_range'] = [round(float(body_lo), 2), round(float(body_hi), 2)]
    elif color_name == 'blue':
        painted_span = float(hi - lo)
        endpoint_refinement['blue_painted_span_px'] = round(painted_span, 2)
        # Weak-blue extension is only for under-segmented blurry blue tips. On
        # normal, well-covered blue paint it can pull the endpoint along faint
        # reflections, so keep it deliberately narrow.
        if comp['area'] < 2600 and painted_span < 125.0:
            extended_lo, lo_extension = _extend_weak_blue_endpoint(image, p_lo, mean)
            extended_hi, hi_extension = _extend_weak_blue_endpoint(image, p_hi, mean)
            if lo_extension > 0.0:
                p_lo = extended_lo
                endpoint_refinement['blue_lo_weak_extension_px'] = round(float(lo_extension), 2)
            if hi_extension > 0.0:
                p_hi = extended_hi
                endpoint_refinement['blue_hi_weak_extension_px'] = round(float(hi_extension), 2)

    # The tweezer shaft enters the painted region from one end; the actual tip
    # is the opposite painted end after passing through the color. Decide this
    # from metal continuation beyond each colored endpoint, not from image-border
    # distance.
    score_lo = endpoint_extension_score(image_score_map, p_lo, p_lo - mean)
    score_hi = endpoint_extension_score(image_score_map, p_hi, p_hi - mean)
    candidates = [
        build_branch_candidate(image_score_map, p_lo, p_hi, score_lo, score_hi, color_name, comp, h, w, 'lo_base_hi_tip'),
        build_branch_candidate(image_score_map, p_hi, p_lo, score_hi, score_lo, color_name, comp, h, w, 'hi_base_lo_tip'),
    ]
    candidates.sort(key=lambda c: c['candidate_quality'], reverse=True)
    best = candidates[0]
    best['alternate_candidates'] = [
        {
            'endpoint_label': c['endpoint_label'],
            'tip': c['tip'],
            'base_end': c['base_end'],
            'entry': c['entry'],
            'candidate_quality': c['candidate_quality'],
            'endpoint_margin': c['endpoint_margin'],
            'entry_order_dot': c['entry_order_dot'],
            'fallback': c.get('metal_fit', {}).get('fallback'),
        }
        for c in candidates[1:]
    ]
    best['endpoint_refinement'] = endpoint_refinement
    return best


def detect_colored_tips(image: np.ndarray):
    masks = make_color_masks(image)
    _gray, image_score_map = _metal_score_maps(image)
    branches = []
    debug = {}
    for color in ('red', 'blue'):
        comps = component_candidates(masks[color])
        debug[color] = [{'area': c['area'], 'bbox': c['bbox'], 'centroid': [round(v, 2) for v in c['centroid']]} for c in comps[:8]]
        if not comps:
            continue
        analyzed = analyze_component(image, masks[color], comps[0], color, image_score_map)
        if analyzed is not None:
            branches.append(analyzed)
    # Stable order for reports: red branch first, then blue.
    branches.sort(key=lambda b: 0 if b['color'] == 'red' else 1)
    branches = enforce_non_crossing_pair(branches, image.shape)
    missing_colors = [color for color in ('red', 'blue') if not any(b['color'] == color for b in branches)]
    return branches, debug, masks, missing_colors


def draw_tip_marker(image, point, color_bgr):
    x, y = int(round(point[0])), int(round(point[1]))
    cv2.circle(image, (x, y), 12, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.circle(image, (x, y), 10, color_bgr, 2, cv2.LINE_AA)
    cv2.circle(image, (x, y), 3, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(image, (x, y), 2, color_bgr, -1, cv2.LINE_AA)


def draw_result(image: np.ndarray, branches):
    out = image.copy()
    palette = {'red': (30, 30, 255), 'blue': (255, 80, 20)}
    for branch in branches:
        color = palette.get(branch['color'], (80, 255, 0))
        entry = tuple(int(round(v)) for v in branch['entry'])
        tip = tuple(int(round(v)) for v in branch['tip'])
        cv2.line(out, entry, tip, color, 5, cv2.LINE_AA)
        draw_tip_marker(out, branch['tip'], color)
    return out


def image_paths(input_dir: Path):
    patterns = ['*.bmp', '*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff']
    paths = []
    for pattern in patterns:
        paths.extend(input_dir.glob(pattern))
    return sorted(paths)


def make_contact_sheet(output_dir: Path):
    paths = sorted(output_dir.glob('*_tips_color_v3.png'))
    if not paths:
        return None
    thumbs = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        thumb = cv2.resize(image, (256, 192), interpolation=cv2.INTER_AREA)
        cv2.putText(thumb, path.name.replace('_tips_color_v3.png', ''), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(thumb, path.name.replace('_tips_color_v3.png', ''), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        thumbs.append(thumb)
    cols = 5
    rows = math.ceil(len(thumbs) / cols)
    sheet = np.full((rows * 192, cols * 256, 3), 255, dtype=np.uint8)
    for i, thumb in enumerate(thumbs):
        r, c = divmod(i, cols)
        sheet[r * 192:(r + 1) * 192, c * 256:(c + 1) * 256] = thumb
    sheet_path = output_dir / 'contact_sheet.jpg'
    cv2.imwrite(str(sheet_path), sheet)
    return str(sheet_path)


def process_image(path: Path, output_dir: Path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f'cannot read image: {path}')
    branches, debug, _masks, missing_colors = detect_colored_tips(image)
    annotated = draw_result(image, branches)
    out_path = output_dir / f'{path.stem}_tips_color_v3.png'
    cv2.imwrite(str(out_path), annotated)
    return {
        'image': str(path),
        'output': str(out_path),
        'status': 'ok',
        'branches': branches,
        'branch_count': len(branches),
        'missing_colors': missing_colors,
        'color_components': debug,
    }


def parse_args():
    parser = argparse.ArgumentParser(description='Detect red/blue painted tweezer tips.')
    parser.add_argument('--input-dir', required=True, help='Directory containing input images.')
    parser.add_argument('--output-dir', default=str(DEFAULT_OUTPUT_DIR), help='Directory for annotated images and report.json.')
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    failures = []
    paths = image_paths(input_dir)
    for idx, path in enumerate(paths, 1):
        try:
            result = process_image(path, output_dir)
            results.append(result)
            print(f'OK {idx}/{len(paths)}', path.name, 'tips=', [(b['color'], b['tip']) for b in result['branches']], 'missing=', result['missing_colors'], flush=True)
        except Exception as exc:
            failures.append({'image': str(path), 'status': 'failed', 'error': str(exc)})
            print(f'FAILED {idx}/{len(paths)}', path.name, exc, flush=True)
    contact_sheet = make_contact_sheet(output_dir)
    branch_count_histogram = {
        str(count): sum(1 for result in results if result.get('branch_count') == count)
        for count in range(3)
    }
    missing_color_images = [
        {
            'image': Path(result['image']).name,
            'missing_colors': result.get('missing_colors', []),
            'branch_count': result.get('branch_count', 0),
        }
        for result in results
        if result.get('missing_colors')
    ]
    report = {
        'strategy': 'color-painted tips: metal support identifies shaft-side color end; opposite color end is tip; metal support defines branch line',
        'input_dir': str(input_dir),
        'output_dir': str(output_dir),
        'total': len(results) + len(failures),
        'ok': len(results),
        'failed': len(failures),
        'branch_count_histogram': branch_count_histogram,
        'missing_color_images': missing_color_images,
        'contact_sheet': contact_sheet,
        'results': results,
        'failures': failures,
    }
    report_path = output_dir / 'report.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Report:', report_path)
    print('Contact sheet:', contact_sheet)
    return 0 if not failures else 2


if __name__ == '__main__':
    raise SystemExit(main())
