"""
MECHENG 709/710 Computer Vision Project - Weld Gap Detection
=============================================================

Detects the horizontal position of the weld gap on the green-line row
(y = 70) of each input image, following the project brief.

Folder layout (relative paths, per Fig. 6 of the brief):

    Group_XX_CVProject.py
    Set 1/                       Set 2/                Set 3/
    InterimResultsOfSet1/        InterimResultsOfSet2/ InterimResultsOfSet3/

For every processed image, the script writes:

    ImageXXXX_B_InterimResult1.jpg   ROI with the green line drawn at y = 70
    ImageXXXX_B_InterimResult2.jpg   ROI with the column "dip" signal overlaid
    ImageXXXX_B_InterimResult3.jpg   ROI with Canny edges (shows gap-edge structure)
    ImageXXXX_A_WeldGapPosition.JPG  ROI with the chosen gap centre marked

For every set it writes the required CSV inside the InterimResults folder:

    PositionResultsOfSet1.csv
    PositionResultsOfSet2.csv
    PositionResultsOfSet3.csv

with columns:
    ImageName, Weld gap position in pixel/integer,
    Weld gap position valid? 0 = false, 1 = true


Algorithm overview
------------------
The weld gap appears as a thin dark vertical line on a pink pipe surface.
A naive "darkest column in the whole row" detector fails because the same
row can contain darker non-gap features: vignetting on frame edges, deep
shadows on the curved pipe, the back of the machine in the frame, etc.

The gap is reliably the *local* darkness minimum on row 70 - darker than
its own immediate neighbourhood - rather than the *global* darkest column.
That distinction is what this script is built on.

Pipeline:
  1. Read row 70 of the grayscale image, averaged over y = 68 .. 72 to
     suppress sensor noise without blurring the gap horizontally.
  2. Build a wide local baseline (151-pixel moving average of the row).
     The "dip" signal is baseline minus row, clipped to be non-negative -
     positive only where a column is darker than its surroundings.
  3. Restrict the search to the central 84 % of image width (8 % .. 92 %)
     to ignore vignetting and frame edges.
  4. The argmax of the dip is the candidate column. Refine it to the
     centre of the dark run on row 70 specifically.
  5. Validate the candidate against four confidence checks (below). If any
     fails, return (-1, 0). The brief penalises wrong detections at
     -10 pts per image whereas an honest "uncertain" costs 0 points, so
     the algorithm is intentionally conservative - especially for Set 3.

Confidence checks:
  * Absolute dip exceeds a threshold (filters out very faint candidates).
  * Dark run width is plausible (filters out broad shadows).
  * No competing peak nearby is >= 75 % as strong (filters out ambiguous
    images with several gap-like features).
  * If a previous valid detection exists in the same set, the new one is
    within MAX_TEMPORAL_JUMP_PX of it. The brief states horizontal strip
    motion is bounded at 2 mm/s, and the camera resolution is
    0.04607 mm/pixel, so successive frames cannot be far apart.
"""

import os
import csv
import cv2
import numpy as np


# ──────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────

GREEN_LINE_Y     = 70        # row on which the gap position is reported
ROI_HALF_HEIGHT  = 15        # ROI for saving = rows (y - 15) .. (y + 15)
ROW_BAND         = 2         # average y = (70 - 2) .. (70 + 2) when measuring
BASELINE_WINDOW  = 151       # local-mean window width for the dip signal

# Search window as a fraction of image width — excludes vignetting and
# frame edges that often look darker than the gap itself.
SEARCH_X_MIN_FRAC = 0.08
SEARCH_X_MAX_FRAC = 0.92

# Confidence thresholds. Deliberately conservative because the brief
# penalises wrong detections at -10 pts per image whereas a flagged-as-
# uncertain detection costs 0 points.
#
# Per-set thresholds. Sets 1 & 2 are "good weld gap quality" (+1 / -10),
# so the optimal policy is "detect everything you can". Set 3 is "bad
# weld gap quality" — the brief explicitly says it is unlikely many gaps
# can be detected, and a wrong call (-10) only breaks even against a
# correct call (+7) at p ≈ 0.588. The Set-3 row is therefore much
# stricter, the assessor caps Set 3 at 28 points (~4 detections), so
# there is no upside to being aggressive.
#
# Notes on the Set-3 numbers:
#   MAX_GAP_WIDTH_PX = 12 — brief states max gap width is 0.5 mm and
#     0.04607 mm/pixel ⇒ ~10.85 px. Anything wider on row 70 is a
#     shadow / join / debris, not a thin weld gap.
#   MAX_COMPETITOR_RATIO = 0.55 — Set 3 images frequently contain
#     multiple gap-like dark features; only accept a clearly dominant
#     peak.
#   use_temporal_seed = False — with ~4 expected valid frames in 50,
#     a wrong "first valid" would silently filter subsequent correct
#     detections via the jump check; each Set-3 image must stand alone.
#   col_continuity_rows / col_continuity_min_count — new gate that
#     requires the candidate column to also be dark on several rows
#     around y = 70. A real weld gap is a tall thin vertical feature;
#     this rejects single-row artefacts that the row-only dip cannot
#     distinguish.

DEFAULT_PARAMS = {
    'MIN_DIP':                25,
    'MIN_GAP_WIDTH_PX':        2,
    'MAX_GAP_WIDTH_PX':       20,
    'MAX_COMPETITOR_RATIO':    0.75,
    'COMPETITOR_SUPPRESS_PX': 80,
    'MAX_TEMPORAL_JUMP_PX':   80,
    'use_temporal_seed':      True,
    'col_continuity_rows':    None,   # disabled for Sets 1 & 2
    'col_continuity_min_count': 0,
}

SET3_PARAMS = {
    **DEFAULT_PARAMS,
    'MIN_DIP':                35,
    'MAX_GAP_WIDTH_PX':       12,
    'MAX_COMPETITOR_RATIO':    0.55,
    'use_temporal_seed':      False,
    'col_continuity_rows':    (60, 81),   # inspect rows y = 60..80
    'col_continuity_min_count': 5,        # ≥ 5 of those rows must also dip
}

SET_PARAMS = {
    'Set 1': DEFAULT_PARAMS,
    'Set 2': DEFAULT_PARAMS,
    'Set 3': SET3_PARAMS,
}

SETS = ['Set 1', 'Set 2', 'Set 3']


# ──────────────────────────────────────────────────────────────────────────
# Core signal extraction
# ──────────────────────────────────────────────────────────────────────────

def _row_profile(gray):
    """Return the brightness profile along row 70, averaged over a small
    vertical band (y = 68 .. 72) to suppress per-pixel noise."""
    y0 = max(GREEN_LINE_Y - ROW_BAND, 0)
    y1 = min(GREEN_LINE_Y + ROW_BAND + 1, gray.shape[0])
    row = gray[y0:y1, :].astype(np.float32).mean(axis=0)
    # 5-px box smoothing — light enough not to wash out a thin gap.
    row = np.convolve(row, np.ones(5) / 5, mode='same')
    return row


def _dip_signal(row):
    """Compute how much darker each column is than its local neighbourhood.

    The wide moving-average baseline represents 'typical brightness here';
    a real weld gap stands out as a positive dip below that baseline,
    regardless of the global brightness of this particular image."""
    baseline = np.convolve(
        row, np.ones(BASELINE_WINDOW) / BASELINE_WINDOW, mode='same'
    )
    return np.maximum(baseline - row, 0.0), baseline


def _measure_dark_run_width(row, x, baseline):
    """Width of the contiguous dark run on row 70 that contains column x.
    A pixel belongs to the run if it lies below the midpoint between the
    local baseline and the depth of the dip at x. Returns (width, left,
    right)."""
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

def detect_weld_gap(image_path, prev_valid_x=None, params=DEFAULT_PARAMS):
    """Detect the weld-gap centre x on row 70 of a single image.

    Returns (gap_x, valid, diag).
      valid is 0 or 1; gap_x is -1 whenever valid is 0.
      diag is a dict used for rendering interim images.
    prev_valid_x is the most recent confirmed x in the same set, or None
    if no valid detection has occurred yet.
    params is the per-set threshold dict (see SET_PARAMS)."""
    img = cv2.imread(image_path)
    if img is None:
        return -1, 0, None

    h, w = img.shape[:2]
    if h < GREEN_LINE_Y + ROI_HALF_HEIGHT + 1:
        return -1, 0, None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    row  = _row_profile(gray)
    dip, baseline = _dip_signal(row)

    # Restrict search to the central band.
    x_lo = int(SEARCH_X_MIN_FRAC * w)
    x_hi = int(SEARCH_X_MAX_FRAC * w)
    search = dip.copy()
    search[:x_lo] = 0.0
    search[x_hi:] = 0.0

    candidate_x = int(np.argmax(search))
    best_dip    = float(search[candidate_x])

    # Build diagnostics for rendering interim images.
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

    # ── Confidence checks ────────────────────────────────────────────

    # 1. Dip must be strong enough in absolute terms.
    if best_dip < params['MIN_DIP']:
        diag['reject_reason'] = f'weak dip ({best_dip:.0f})'
        return -1, 0, diag

    # 2. Refine to the centre of the dark run, then check its width.
    width, left, right = _measure_dark_run_width(row, candidate_x, baseline)
    diag['gap_width'] = width
    diag['run_left']  = left
    diag['run_right'] = right

    if (width < params['MIN_GAP_WIDTH_PX']
            or width > params['MAX_GAP_WIDTH_PX']):
        diag['reject_reason'] = f'bad width ({width} px)'
        return -1, 0, diag

    gap_x = (left + right) // 2
    diag['gap_x'] = gap_x

    # 3. Uniqueness — suppress a window around the peak and check 2nd-best.
    suppressed = search.copy()
    s_lo = max(0, gap_x - params['COMPETITOR_SUPPRESS_PX'])
    s_hi = min(w, gap_x + params['COMPETITOR_SUPPRESS_PX'])
    suppressed[s_lo:s_hi] = 0.0
    second_dip = float(suppressed.max())
    diag['second_dip'] = second_dip

    if second_dip > params['MAX_COMPETITOR_RATIO'] * best_dip:
        diag['reject_reason'] = (
            f'ambiguous (2nd peak {second_dip:.0f} vs {best_dip:.0f})'
        )
        return -1, 0, diag

    # 4. Temporal consistency with the previous valid detection.
    if prev_valid_x is not None:
        jump = abs(gap_x - prev_valid_x)
        if jump > params['MAX_TEMPORAL_JUMP_PX']:
            diag['reject_reason'] = (
                f'temporal jump {jump} px from prev {prev_valid_x}'
            )
            return -1, 0, diag

    # 5. Column-continuity (Set 3 only). A real weld gap is a tall thin
    #    vertical structure: the dark column extends through many rows,
    #    not just row 70. For each row in the configured band, compute a
    #    per-row dip at the candidate column using a local baseline of
    #    the same row, and require that several rows agree the column is
    #    locally darker than its neighbourhood. This rejects one-row
    #    specularities and isolated dark debris that pass the row-70
    #    test by coincidence.
    if params['col_continuity_rows'] is not None:
        y_lo, y_hi = params['col_continuity_rows']
        y_lo = max(0, y_lo)
        y_hi = min(h, y_hi)
        min_count = params['col_continuity_min_count']
        per_row_threshold = 0.5 * params['MIN_DIP']

        cb_half = max(1, params['COMPETITOR_SUPPRESS_PX'] // 2)
        c_lo = max(0, gap_x - cb_half)
        c_hi = min(w, gap_x + cb_half + 1)

        agreeing = 0
        for y in range(y_lo, y_hi):
            row_y = gray[y, c_lo:c_hi].astype(np.float32)
            local_baseline = float(np.median(row_y))
            col_value      = float(gray[y, gap_x])
            if local_baseline - col_value >= per_row_threshold:
                agreeing += 1

        diag['col_continuity_rows_agree'] = agreeing
        if agreeing < min_count:
            diag['reject_reason'] = (
                f'no vertical continuity ({agreeing} rows agree)'
            )
            return -1, 0, diag

    # Final refinement (post-validation): move the reported x to the
    # local dip peak inside the measured dark run. This does not
    # re-check width or other validations; those have already passed.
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

    # Interim 3 — Canny edges on the ROI, helpful for visualising the
    # narrow vertical gap edges.
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges    = cv2.Canny(roi_gray, 40, 120)
    interim3 = roi.copy()
    interim3[edges > 0] = (0, 255, 255)
    cv2.imwrite(os.path.join(out_dir, f'{base}_B_InterimResult3.jpg'),
                interim3)

    # Final A — gap centre marked, with the ±3-px tolerance band drawn.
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
        # Show in red where the (rejected) candidate was, for debugging.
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
        print(f'[skip] {input_dir} not found')
        return

    os.makedirs(out_dir, exist_ok=True)

    image_files = sorted(
        f for f in os.listdir(input_dir) if f.lower().endswith('.jpg')
    )
    if not image_files:
        print(f'[skip] {input_dir} contains no .jpg files')
        return

    params       = SET_PARAMS.get(set_name, DEFAULT_PARAMS)
    results      = []
    prev_valid_x = None

    for name in image_files:
        path = os.path.join(input_dir, name)
        seed = prev_valid_x if params['use_temporal_seed'] else None
        gap_x, valid, diag = detect_weld_gap(path, seed, params)
        save_interim_images(path, gap_x, valid, diag, out_dir)

        if valid and params['use_temporal_seed']:
            prev_valid_x = gap_x

        results.append([
            name,
            gap_x if valid else -1,
            1     if valid else 0,
        ])

        note = ''
        if not valid and diag is not None:
            note = f' ({diag.get("reject_reason", "")})'
        print(f'  {name}: x={gap_x if valid else -1}, '
              f'valid={valid}{note}')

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

    valids = sum(1 for r in results if r[2] == 1)
    print(f'[{set_name}] {valids}/{len(results)} reported valid '
          f'-> {csv_path}')


# ──────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    for s in SETS:
        process_set(s)