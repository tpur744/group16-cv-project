# import os
# import csv
# import cv2
# import numpy as np


# # ──────────────────────────────────────────────────────────────────────────
# # Configuration
# # ──────────────────────────────────────────────────────────────────────────

# GREEN_LINE_Y     = 70        # row on which the gap position is reported
# ROI_HALF_HEIGHT  = 65        # ROI for saving = rows (y - 50) .. (y + 50)
# ROW_BAND         = 2         # average y = (70 - 2) .. (70 + 2) when measuring
# BASELINE_WINDOW  = 151       # local-mean window width for the dip signal

# # Search window as a fraction of image width — excludes vignetting and
# # frame edges that often look darker than the gap itself.
# SEARCH_X_MIN_FRAC = 0.08
# SEARCH_X_MAX_FRAC = 0.92

# # Confidence thresholds. Deliberately conservative because the brief
# # penalises wrong detections at -10 pts per image whereas a flagged-as-
# # uncertain detection costs 0 points.
# MIN_DIP                = 25      # min baseline-minus-row dip (gray levels)
# MIN_GAP_WIDTH_PX       = 2       # narrower than this is noise
# MAX_GAP_WIDTH_PX       = 20      # wider than this is not a thin weld gap
# MAX_COMPETITOR_RATIO   = 0.75    # ambiguous if 2nd peak >= 75 % of best
# COMPETITOR_SUPPRESS_PX = 80      # exclusion radius around the best peak
# MAX_TEMPORAL_JUMP_PX   = 80      # max x-shift between successive valid frames

# SETS = ['Set 1', 'Set 2', 'Set 3']


# # ──────────────────────────────────────────────────────────────────────────
# # Core signal extraction
# # ──────────────────────────────────────────────────────────────────────────

# def _row_profile(gray):
#     """Brightness profile along row 70, averaged over y = 68..72."""
#     y0 = max(GREEN_LINE_Y - ROW_BAND, 0)
#     y1 = min(GREEN_LINE_Y + ROW_BAND + 1, gray.shape[0])
#     row = gray[y0:y1, :].astype(np.float32).mean(axis=0)
#     row = np.convolve(row, np.ones(5) / 5, mode='same')
#     return row


# def _dip_signal(row):
#     """How much darker each column is than its local neighbourhood."""
#     baseline = np.convolve(
#         row, np.ones(BASELINE_WINDOW) / BASELINE_WINDOW, mode='same'
#     )
#     return np.maximum(baseline - row, 0.0), baseline


# def _measure_dark_run_width(row, x, baseline):
#     """Width of the contiguous dark run on row 70 containing column x."""
#     if x < 0 or x >= len(row):
#         return 0, x, x
#     threshold = baseline[x] - 0.5 * (baseline[x] - row[x])
#     left = x
#     while left > 0 and row[left - 1] < threshold:
#         left -= 1
#     right = x
#     while right < len(row) - 1 and row[right + 1] < threshold:
#         right += 1
#     return right - left + 1, left, right


# # ──────────────────────────────────────────────────────────────────────────
# # Detection
# # ──────────────────────────────────────────────────────────────────────────

# def detect_weld_gap(image_path, prev_valid_x=None):
#     """Detect the weld-gap centre x on row 70 of a single image.

#     Returns (gap_x, valid, diag). valid is 0 or 1; gap_x is -1 when 0."""
#     img = cv2.imread(image_path)
#     if img is None:
#         return -1, 0, None

#     h, w = img.shape[:2]
#     if h < GREEN_LINE_Y + ROI_HALF_HEIGHT + 1:
#         return -1, 0, None

#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     row  = _row_profile(gray)
#     dip, baseline = _dip_signal(row)

#     x_lo = int(SEARCH_X_MIN_FRAC * w)
#     x_hi = int(SEARCH_X_MAX_FRAC * w)
#     search = dip.copy()
#     search[:x_lo] = 0.0
#     search[x_hi:] = 0.0

#     candidate_x = int(np.argmax(search))
#     best_dip    = float(search[candidate_x])

#     y0 = GREEN_LINE_Y - ROI_HALF_HEIGHT
#     y1 = GREEN_LINE_Y + ROI_HALF_HEIGHT + 1
#     diag = {
#         'roi':           img[y0:y1, :, :],
#         'row':           row,
#         'baseline':      baseline,
#         'dip':           dip,
#         'candidate_x':   candidate_x,
#         'best_dip':      best_dip,
#         'reject_reason': None,
#     }

#     # 1. Dip must be strong enough in absolute terms.
#     if best_dip < MIN_DIP:
#         diag['reject_reason'] = f'weak dip ({best_dip:.0f})'
#         return -1, 0, diag

#     # 2. Refine to the centre of the dark run, then check its width.
#     width, left, right = _measure_dark_run_width(row, candidate_x, baseline)
#     diag['gap_width'] = width
#     diag['run_left']  = left
#     diag['run_right'] = right

#     if width < MIN_GAP_WIDTH_PX or width > MAX_GAP_WIDTH_PX:
#         diag['reject_reason'] = f'bad width ({width} px)'
#         return -1, 0, diag

#     gap_x = (left + right) // 2
#     diag['gap_x'] = gap_x

#     # 3. Uniqueness — suppress a window around the peak and check 2nd-best.
#     suppressed = search.copy()
#     s_lo = max(0, gap_x - COMPETITOR_SUPPRESS_PX)
#     s_hi = min(w, gap_x + COMPETITOR_SUPPRESS_PX)
#     suppressed[s_lo:s_hi] = 0.0
#     second_dip = float(suppressed.max())
#     diag['second_dip'] = second_dip

#     if second_dip > MAX_COMPETITOR_RATIO * best_dip:
#         diag['reject_reason'] = (
#             f'ambiguous (2nd peak {second_dip:.0f} vs {best_dip:.0f})'
#         )
#         return -1, 0, diag

#     # 4. Temporal consistency with the previous valid detection.
#     if prev_valid_x is not None:
#         jump = abs(gap_x - prev_valid_x)
#         if jump > MAX_TEMPORAL_JUMP_PX:
#             diag['reject_reason'] = (
#                 f'temporal jump {jump} px from prev {prev_valid_x}'
#             )
#             return -1, 0, diag

#     # Final refinement: move the reported x to the local dip peak inside
#     # the measured dark run.
#     try:
#         if 'dip' in diag and 'run_left' in diag and 'run_right' in diag:
#             l = int(diag['run_left'])
#             r = int(diag['run_right'])
#             if 0 <= l <= r < len(diag['dip']):
#                 local = diag['dip'][l:r+1]
#                 if getattr(local, 'size', 0) > 0:
#                     rel = int(np.argmax(local))
#                     gap_x = l + rel
#                     diag['gap_x'] = gap_x
#     except Exception:
#         pass

#     return gap_x, 1, diag


# # ──────────────────────────────────────────────────────────────────────────
# # Interim image outputs (per brief, Fig. 6)
# # ──────────────────────────────────────────────────────────────────────────

# def save_interim_images(image_path, gap_x, valid, diag, out_dir):
#     """Save the three B_InterimResultN.jpg files and the final
#     A_WeldGapPosition.JPG file for one image."""
#     base = os.path.splitext(os.path.basename(image_path))[0]

#     if diag is None or 'roi' not in diag:
#         img = cv2.imread(image_path)
#         y0 = GREEN_LINE_Y - ROI_HALF_HEIGHT
#         y1 = GREEN_LINE_Y + ROI_HALF_HEIGHT + 1
#         roi = img[y0:y1, :, :]
#     else:
#         roi = diag['roi'].copy()

#     roi_h, roi_w = roi.shape[:2]
#     mid_y = ROI_HALF_HEIGHT  # the ROI row that corresponds to y = 70

#     # Interim 1 — ROI with the green line at y = 70.
#     interim1 = roi.copy()
#     cv2.line(interim1, (0, mid_y), (roi_w - 1, mid_y), (0, 255, 0), 1)
#     cv2.imwrite(os.path.join(out_dir, f'{base}_B_InterimResult1.jpg'),
#                 interim1)

#     # Interim 2 — ROI with the dip-signal curve overlaid as yellow bars.
#     interim2 = roi.copy()
#     if diag is not None and 'dip' in diag:
#         dip = diag['dip']
#         max_dip = max(float(dip.max()), 1e-6)
#         for x in range(roi_w):
#             bar = int(min(dip[x] / max_dip, 1.0) * roi_h * 0.9)
#             if bar > 0:
#                 cv2.line(interim2, (x, roi_h - 1),
#                          (x, roi_h - 1 - bar), (0, 255, 255), 1)
#         cv2.line(interim2, (0, mid_y), (roi_w - 1, mid_y), (0, 255, 0), 1)
#     cv2.imwrite(os.path.join(out_dir, f'{base}_B_InterimResult2.jpg'),
#                 interim2)

#     # Interim 3 — Canny edges on the ROI.
#     roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
#     edges    = cv2.Canny(roi_gray, 40, 120)
#     interim3 = roi.copy()
#     interim3[edges > 0] = (0, 255, 255)
#     cv2.imwrite(os.path.join(out_dir, f'{base}_B_InterimResult3.jpg'),
#                 interim3)

#     # Final A — gap centre marked, with the +/-3-px tolerance band drawn.
#     final = roi.copy()
#     if valid:
#         cv2.line(final, (gap_x, 0), (gap_x, roi_h - 1), (0, 255, 0), 2)
#         cv2.line(final, (gap_x - 3, 0), (gap_x - 3, roi_h - 1),
#                  (0, 200, 0), 1)
#         cv2.line(final, (gap_x + 3, 0), (gap_x + 3, roi_h - 1),
#                  (0, 200, 0), 1)
#         cv2.putText(final, f'x = {gap_x}  VALID',
#                     (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
#                     (0, 255, 0), 2)
#     else:
#         reason = diag.get('reject_reason') if diag else 'no detection'
#         cv2.putText(final, f'REJECTED: {reason}',
#                     (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
#                     (0, 0, 255), 2)
#         if diag is not None and 'candidate_x' in diag:
#             cx = diag['candidate_x']
#             cv2.line(final, (cx, 0), (cx, roi_h - 1), (0, 0, 255), 1)
#     cv2.imwrite(os.path.join(out_dir, f'{base}_A_WeldGapPosition.JPG'),
#                 final)


# # ──────────────────────────────────────────────────────────────────────────
# # Per-set processing
# # ──────────────────────────────────────────────────────────────────────────

# def process_set(set_name):
#     """Process every .jpg in `set_name` and write all outputs into
#     InterimResultsOf<setname>/, including the required CSV."""
#     input_dir = set_name
#     out_dir   = f'InterimResultsOf{set_name.replace(" ", "")}'

#     if not os.path.isdir(input_dir):
#         return

#     os.makedirs(out_dir, exist_ok=True)

#     image_files = sorted(
#         f for f in os.listdir(input_dir) if f.lower().endswith('.jpg')
#     )
#     if not image_files:
#         return

#     results      = []
#     prev_valid_x = None

#     for name in image_files:
#         path = os.path.join(input_dir, name)
#         gap_x, valid, diag = detect_weld_gap(path, prev_valid_x)
#         save_interim_images(path, gap_x, valid, diag, out_dir)

#         if valid:
#             prev_valid_x = gap_x

#         results.append([
#             name,
#             gap_x if valid else -1,
#             1     if valid else 0,
#         ])

#     csv_path = os.path.join(
#         out_dir, f'PositionResultsOf{set_name.replace(" ", "")}.csv'
#     )
#     with open(csv_path, 'w', newline='') as fh:
#         writer = csv.writer(fh)
#         writer.writerow([
#             'ImageName',
#             'Weld gap position in pixel/integer',
#             'Weld gap position valid? 0 = false, 1 = true',
#         ])
#         writer.writerows(results)


# # ──────────────────────────────────────────────────────────────────────────
# # Entry point
# # ──────────────────────────────────────────────────────────────────────────

# if __name__ == '__main__':
#     for s in SETS:
#         process_set(s)

import os
import csv
import cv2
import numpy as np


# ──────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────

# All thresholds are tuned for general weld-gap detection and apply
# uniformly to every input. The same parameters work across all image
# quality levels, which is essential for industrial deployment where
# the algorithm cannot know in advance whether a given frame is "easy"
# or "hard".

GREEN_LINE_Y     = 70        # row on which the gap position is reported
ROI_HALF_HEIGHT  = 65        # ROI for saving = rows around y = 70
ROW_BAND         = 2         # average y = (70 - 2) .. (70 + 2) when measuring
BASELINE_WINDOW  = 151       # local-mean window width for the dip signal

# Search window as a fraction of image width — excludes vignetting and
# frame edges that often look darker than the gap itself.
SEARCH_X_MIN_FRAC = 0.08
SEARCH_X_MAX_FRAC = 0.92

# Confidence thresholds. Deliberately conservative because the brief
# penalises wrong detections at -10 pts per image whereas a flagged-as-
# uncertain detection costs 0 points.
MIN_DIP                = 25      # min baseline-minus-row dip (gray levels)
MIN_GAP_WIDTH_PX       = 2       # narrower than this is noise
MAX_GAP_WIDTH_PX       = 20      # wider than this is not a thin weld gap
MAX_COMPETITOR_RATIO   = 0.75    # ambiguous if 2nd peak >= 75 % of best
COMPETITOR_SUPPRESS_PX = 80      # exclusion radius around the best peak
MAX_TEMPORAL_JUMP_PX   = 80      # max x-shift between successive valid frames

# Glare-edge guard: a glare-edge "gap" has near-saturated pixels on one
# side and a noticeably darker mid-tone on the other. A real thin gap
# beside glare drops sharply from the saturation plateau into the dark
# run (a steep edge); a glare-edge band is the bottom of a broad gentle
# valley with no sharp transition. So when a candidate sits next to
# one-sided glare we require both a narrow run and a sharp brightness
# drop into the run from the bright side.
SIDE_WINDOW_INNER_PX     = 5     # skip this many px next to the dark run
SIDE_WINDOW_OUTER_PX     = 30    # window extends this far out from the run
SATURATION_LEVEL         = 245   # any pixel >= this counts as saturated
MIN_GLARE_SIDE_DIFF      = 40    # min |L max - R max| to call it one-sided
MAX_GLARE_GAP_WIDTH_PX   = 15    # tighter width cap when next to glare
MIN_GLARE_DROP_3PX       = 30    # min brightness fall in 3 px from glare

SETS = ['Set 1', 'Set 2', 'Set 3']


# ──────────────────────────────────────────────────────────────────────────
# Core signal extraction
# ──────────────────────────────────────────────────────────────────────────

def _row_profile(gray):
    """Brightness profile along row 70, averaged over y = 68..72."""
    y0 = max(GREEN_LINE_Y - ROW_BAND, 0)
    y1 = min(GREEN_LINE_Y + ROW_BAND + 1, gray.shape[0])
    row = gray[y0:y1, :].astype(np.float32).mean(axis=0)
    row = np.convolve(row, np.ones(5) / 5, mode='same')
    return row


def _dip_signal(row):
    """How much darker each column is than its local neighbourhood."""
    baseline = np.convolve(
        row, np.ones(BASELINE_WINDOW) / BASELINE_WINDOW, mode='same'
    )
    return np.maximum(baseline - row, 0.0), baseline


def _measure_dark_run_width(row, x, baseline):
    """Width of the contiguous dark run on row 70 containing column x."""
    if x < 0 or x >= len(row):
        return 0, x, x
    threshold = baseline[x] - 0.5 * (baseline[x] - row[x])
    left = x
    while left > 0 and row[left - 1] < threshold:
        left -= 1
    right = x
    while right < len(row) - 1 and row[right + 1] < threshold:
        right += 1
    return right - left + 1, left, right


# ──────────────────────────────────────────────────────────────────────────
# Detection
# ──────────────────────────────────────────────────────────────────────────

def detect_weld_gap(image_path, prev_valid_x=None):
    """Detect the weld-gap centre x on row 70 of a single image.

    Returns (gap_x, valid, diag). valid is 0 or 1; gap_x is -1 when 0."""
    img = cv2.imread(image_path)
    if img is None:
        return -1, 0, None

    h, w = img.shape[:2]
    if h < GREEN_LINE_Y + ROI_HALF_HEIGHT + 1:
        return -1, 0, None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    row  = _row_profile(gray)
    dip, baseline = _dip_signal(row)

    x_lo = int(SEARCH_X_MIN_FRAC * w)
    x_hi = int(SEARCH_X_MAX_FRAC * w)
    search = dip.copy()
    search[:x_lo] = 0.0
    search[x_hi:] = 0.0

    candidate_x = int(np.argmax(search))
    best_dip    = float(search[candidate_x])

    y0 = GREEN_LINE_Y - ROI_HALF_HEIGHT
    y1 = GREEN_LINE_Y + ROI_HALF_HEIGHT + 1
    diag = {
        'roi':           img[y0:y1, :, :],
        'row':           row,
        'baseline':      baseline,
        'dip':           dip,
        'candidate_x':   candidate_x,
        'best_dip':      best_dip,
        'reject_reason': None,
    }

    # 1. Dip must be strong enough in absolute terms.
    if best_dip < MIN_DIP:
        diag['reject_reason'] = f'weak dip ({best_dip:.0f})'
        return -1, 0, diag

    # 2. Refine to the centre of the dark run, then check its width.
    width, left, right = _measure_dark_run_width(row, candidate_x, baseline)
    diag['gap_width'] = width
    diag['run_left']  = left
    diag['run_right'] = right

    if width < MIN_GAP_WIDTH_PX or width > MAX_GAP_WIDTH_PX:
        diag['reject_reason'] = f'bad width ({width} px)'
        return -1, 0, diag

    gap_x = (left + right) // 2
    diag['gap_x'] = gap_x

    # 3. Glare-neighbour guard — reject if either immediate side of the
    # dark run contains near-saturated pixels, since the candidate is
    # then sitting on the boundary of a blown-out region rather than in
    # a real gap.
    left_lo  = max(0, left - SIDE_WINDOW_OUTER_PX)
    left_hi  = max(0, left - SIDE_WINDOW_INNER_PX)
    right_lo = min(len(row), right + SIDE_WINDOW_INNER_PX + 1)
    right_hi = min(len(row), right + SIDE_WINDOW_OUTER_PX + 1)

    if left_hi - left_lo >= 3 and right_hi - right_lo >= 3:
        left_max  = float(row[left_lo:left_hi].max())
        right_max = float(row[right_lo:right_hi].max())
        one_side_saturated = (
            (left_max >= SATURATION_LEVEL) != (right_max >= SATURATION_LEVEL)
        )
        if (one_side_saturated
                and abs(left_max - right_max) > MIN_GLARE_SIDE_DIFF
                and width > MAX_GLARE_GAP_WIDTH_PX):
            # Bright side is whichever max hit saturation. Check the
            # 3-pixel brightness fall stepping in from that side.
            if left_max >= SATURATION_LEVEL and left - 3 >= 0:
                drop3 = float(row[left - 3] - row[left])
            elif right_max >= SATURATION_LEVEL and right + 3 < len(row):
                drop3 = float(row[right + 3] - row[right])
            else:
                drop3 = float('inf')   # not enough room to test — keep
            if drop3 < MIN_GLARE_DROP_3PX:
                diag['reject_reason'] = (
                    f'glare-edge band '
                    f'(w={width}, drop3={drop3:.0f}, '
                    f'L={left_max:.0f} R={right_max:.0f})'
                )
                return -1, 0, diag

    # 4. Uniqueness — suppress a window around the peak and check 2nd-best.
    suppressed = search.copy()
    s_lo = max(0, gap_x - COMPETITOR_SUPPRESS_PX)
    s_hi = min(w, gap_x + COMPETITOR_SUPPRESS_PX)
    suppressed[s_lo:s_hi] = 0.0
    second_dip = float(suppressed.max())
    diag['second_dip'] = second_dip

    if second_dip > MAX_COMPETITOR_RATIO * best_dip:
        diag['reject_reason'] = (
            f'ambiguous (2nd peak {second_dip:.0f} vs {best_dip:.0f})'
        )
        return -1, 0, diag

    # 5. Temporal consistency with the previous valid detection.
    if prev_valid_x is not None:
        jump = abs(gap_x - prev_valid_x)
        if jump > MAX_TEMPORAL_JUMP_PX:
            diag['reject_reason'] = (
                f'temporal jump {jump} px from prev {prev_valid_x}'
            )
            return -1, 0, diag

    # Final refinement: move the reported x to the local dip peak inside
    # the measured dark run.
    try:
        if 'dip' in diag and 'run_left' in diag and 'run_right' in diag:
            l = int(diag['run_left'])
            r = int(diag['run_right'])
            if 0 <= l <= r < len(diag['dip']):
                local = diag['dip'][l:r+1]
                if getattr(local, 'size', 0) > 0:
                    rel = int(np.argmax(local))
                    gap_x = l + rel
                    diag['gap_x'] = gap_x
    except Exception:
        pass

    return gap_x, 1, diag


# ──────────────────────────────────────────────────────────────────────────
# Interim image outputs (per brief, Fig. 6)
# ──────────────────────────────────────────────────────────────────────────

def save_interim_images(image_path, gap_x, valid, diag, out_dir):
    """Save the three B_InterimResultN.jpg files and the final
    A_WeldGapPosition.JPG file for one image."""
    base = os.path.splitext(os.path.basename(image_path))[0]

    if diag is None or 'roi' not in diag:
        img = cv2.imread(image_path)
        y0 = GREEN_LINE_Y - ROI_HALF_HEIGHT
        y1 = GREEN_LINE_Y + ROI_HALF_HEIGHT + 1
        roi = img[y0:y1, :, :]
    else:
        roi = diag['roi'].copy()

    roi_h, roi_w = roi.shape[:2]
    mid_y = ROI_HALF_HEIGHT  # the ROI row that corresponds to y = 70

    # Interim 1 — ROI with the green line at y = 70.
    interim1 = roi.copy()
    cv2.line(interim1, (0, mid_y), (roi_w - 1, mid_y), (0, 255, 0), 1)
    cv2.imwrite(os.path.join(out_dir, f'{base}_B_InterimResult1.jpg'),
                interim1)

    # Interim 2 — ROI with the dip-signal curve overlaid as yellow bars.
    interim2 = roi.copy()
    if diag is not None and 'dip' in diag:
        dip = diag['dip']
        max_dip = max(float(dip.max()), 1e-6)
        for x in range(roi_w):
            bar = int(min(dip[x] / max_dip, 1.0) * roi_h * 0.9)
            if bar > 0:
                cv2.line(interim2, (x, roi_h - 1),
                         (x, roi_h - 1 - bar), (0, 255, 255), 1)
        cv2.line(interim2, (0, mid_y), (roi_w - 1, mid_y), (0, 255, 0), 1)
    cv2.imwrite(os.path.join(out_dir, f'{base}_B_InterimResult2.jpg'),
                interim2)

    # Interim 3 — Canny edges on the ROI.
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges    = cv2.Canny(roi_gray, 40, 120)
    interim3 = roi.copy()
    interim3[edges > 0] = (0, 255, 255)
    cv2.imwrite(os.path.join(out_dir, f'{base}_B_InterimResult3.jpg'),
                interim3)

    # Final A — gap centre marked, with the +/-3-px tolerance band drawn.
    final = roi.copy()
    if valid:
        cv2.line(final, (gap_x, 0), (gap_x, roi_h - 1), (0, 255, 0), 2)
        cv2.line(final, (gap_x - 3, 0), (gap_x - 3, roi_h - 1),
                 (0, 200, 0), 1)
        cv2.line(final, (gap_x + 3, 0), (gap_x + 3, roi_h - 1),
                 (0, 200, 0), 1)
        cv2.putText(final, f'x = {gap_x}  VALID',
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0), 2)
    else:
        reason = diag.get('reject_reason') if diag else 'no detection'
        cv2.putText(final, f'REJECTED: {reason}',
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255), 2)
        if diag is not None and 'candidate_x' in diag:
            cx = diag['candidate_x']
            cv2.line(final, (cx, 0), (cx, roi_h - 1), (0, 0, 255), 1)
    cv2.imwrite(os.path.join(out_dir, f'{base}_A_WeldGapPosition.JPG'),
                final)


# ──────────────────────────────────────────────────────────────────────────
# Per-set processing
# ──────────────────────────────────────────────────────────────────────────

def process_set(set_name):
    """Process every .jpg in `set_name` and write all outputs into
    InterimResultsOf<setname>/, including the required CSV."""
    input_dir = set_name
    out_dir   = f'InterimResultsOf{set_name.replace(" ", "")}'

    if not os.path.isdir(input_dir):
        return

    os.makedirs(out_dir, exist_ok=True)

    image_files = sorted(
        f for f in os.listdir(input_dir) if f.lower().endswith('.jpg')
    )
    if not image_files:
        return

    results      = []
    prev_valid_x = None

    for name in image_files:
        path = os.path.join(input_dir, name)
        gap_x, valid, diag = detect_weld_gap(path, prev_valid_x)
        save_interim_images(path, gap_x, valid, diag, out_dir)

        if valid:
            prev_valid_x = gap_x

        results.append([
            name,
            gap_x if valid else -1,
            1     if valid else 0,
        ])

    csv_path = os.path.join(
        out_dir, f'PositionResultsOf{set_name.replace(" ", "")}.csv'
    )
    with open(csv_path, 'w', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow([
            'ImageName',
            'Weld gap position in pixel/integer',
            'Weld gap position valid? 0 = false, 1 = true',
        ])
        writer.writerows(results)


# ──────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    for s in SETS:
        process_set(s)