import cv2
import numpy as np
import os
import csv

# ── Config ───────────────────────────────────────────────────────────────
GREEN_LINE_Y = 70          # y-coordinate where gap is measured
ROI_HALF_HEIGHT = 15       # crop ROI from y=55 to y=85
SETS = ['Set 1', 'Set 2', 'Set 3']
BASE_DIR = 'WeldGapImages'  # relative path — do NOT use absolute paths

# ── Core detection function ───────────────────────────────────────────────
def detect_weld_gap(image_path):
    """
    Returns (gap_x, valid) where:
      gap_x = integer x-coordinate of weld gap middle in original image
      valid = 1 if confident, 0 if not (output -1 for gap_x when valid=0)
    """
    img = cv2.imread(image_path)
    if img is None:
        return -1, 0

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Crop a horizontal strip around the green line
    roi = gray[GREEN_LINE_Y - ROI_HALF_HEIGHT : GREEN_LINE_Y + ROI_HALF_HEIGHT, :]

    # Blur to reduce noise, then find the darkest column (weld gap = dark line)
    blurred = cv2.GaussianBlur(roi, (5, 5), 0)
    col_means = np.mean(blurred, axis=0)   # average brightness per column
    gap_x = int(np.argmin(col_means))      # darkest column = weld gap

    # Confidence check: gap should be significantly darker than surroundings
    min_val = col_means[gap_x]
    mean_val = np.mean(col_means)
    contrast = mean_val - min_val

    CONFIDENCE_THRESHOLD = 15   # tune this on your training images
    if contrast < CONFIDENCE_THRESHOLD:
        return -1, 0             # not confident → report invalid

    return gap_x, 1

# ── Export / output functions ─────────────────────────────────────────────
def save_interim_images(img, roi, gap_x, image_name, output_dir):
    """Save 2-3 interim result images and the final annotated ROI."""
    base = os.path.splitext(image_name)[0]

    # Interim 1: grayscale ROI
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
    cv2.imwrite(os.path.join(output_dir, f"{base}_B_InterimResult1.jpg"), gray_roi)

    # Interim 2: edge-detected ROI
    edges = cv2.Canny(gray_roi, 50, 150)
    cv2.imwrite(os.path.join(output_dir, f"{base}_B_InterimResult2.jpg"), edges)

    # Final: annotated weld gap position drawn on ROI
    roi_color = cv2.cvtColor(gray_roi, cv2.COLOR_GRAY2BGR)
    cv2.line(roi_color, (gap_x, 0), (gap_x, roi_color.shape[0]), (0, 255, 0), 2)
    cv2.imwrite(os.path.join(output_dir, f"{base}_A_WeldGapPosition.JPG"), roi_color)

def save_csv(results, set_name, output_dir):
    """Write the CSV results file for a set."""
    csv_path = os.path.join(output_dir, f'PositionResultsOf{set_name}.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['ImageName', 'Weld gap position in pixel/integer',
                         'Weld gap position valid? 0 = false, 1 = true'])
        for row in results:
            writer.writerow(row)

# ── Main processing loop ──────────────────────────────────────────────────
def process_set(set_name):
    input_dir  = os.path.join(BASE_DIR, set_name)
    output_dir = os.path.join(BASE_DIR, f'InterimResultsOf{set_name.replace(" ", "")}')
    os.makedirs(output_dir, exist_ok=True)

    image_files = sorted([f for f in os.listdir(input_dir)
                           if f.lower().endswith('.jpg')])
    results = []

    for image_name in image_files:
        image_path = os.path.join(input_dir, image_name)
        img = cv2.imread(image_path)

        gap_x, valid = detect_weld_gap(image_path)

        # Crop ROI for saving interim images
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        roi  = gray[GREEN_LINE_Y - ROI_HALF_HEIGHT : GREEN_LINE_Y + ROI_HALF_HEIGHT, :]

        save_interim_images(img, roi, gap_x if valid else img.shape[1]//2,
                            image_name, output_dir)

        results.append([image_name, gap_x, valid])
        print(f"{image_name} → x={gap_x}, valid={valid}")

    save_csv(results, set_name, BASE_DIR)

if __name__ == '__main__':
    for s in SETS:
        process_set(s)