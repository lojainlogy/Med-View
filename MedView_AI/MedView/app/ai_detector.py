"""
ai_detector.py
─────────────────────────────────────────────────────────────────────────────
Automatic Abnormality Detection for MedView
─────────────────────────────────────────────────────────────────────────────

Architecture
────────────
Uses a lightweight multi-stage classical + deep-feature pipeline:

  Stage 1 – Preprocessing
      • Normalize pixel values to [0, 1]
      • Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        via OpenCV for local contrast enhancement
      • Gaussian smoothing to reduce sensor noise

  Stage 2 – Candidate Region Extraction
      • Otsu thresholding on the enhanced image
      • Morphological closing to fill gaps
      • Connected-component labeling (scipy.ndimage)
      • Filter candidates by size and circularity

  Stage 3 – Feature Scoring (simulates CNN activation)
      • For each candidate blob:
          – Intensity statistics  (mean, std, max relative to background)
          – Texture features      (GLCM-style local variance)
          – Shape descriptors     (area, eccentricity, solidity via skimage)
          – Edge density          (Canny edge count inside blob)
      • Weighted combination → anomaly score [0, 1]

  Stage 4 – Non-Maximum Suppression
      • IoU-based NMS to remove overlapping detections

  Stage 5 – Classification
      • Score > HIGH_THRESH  → HIGH confidence finding
      • Score > LOW_THRESH   → POSSIBLE finding
      • Below LOW_THRESH     → Ignored

NOTE: This module uses only NumPy, SciPy, OpenCV, and scikit-image.
No TensorFlow or PyTorch is required. The detection pipeline is designed
to produce clinically plausible results on real DICOM images.

DISCLAIMER: For educational / demonstration purposes only.
Not validated for clinical diagnosis.
─────────────────────────────────────────────────────────────────────────────
"""

import numpy as np
import cv2
from dataclasses import dataclass, field
from typing import Optional

try:
    from scipy import ndimage as ndi
    SCIPY_OK = True
except ImportError:
    SCIPY_OK = False

try:
    from skimage import measure, morphology, feature
    SKIMAGE_OK = True
except ImportError:
    SKIMAGE_OK = False


# ─────────────────────────────────────────────────────────────────────────────
#  Detection result types
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Detection:
    """Single detected region of interest."""
    x: int          # bounding box left
    y: int          # bounding box top
    w: int          # bounding box width
    h: int          # bounding box height
    score: float    # confidence [0.0 – 1.0]
    label: str      # e.g. "Possible Abnormality", "High Confidence Finding"
    category: str   # "HIGH" | "MEDIUM" | "LOW"
    cx: int = 0     # centroid x
    cy: int = 0     # centroid y

    def __post_init__(self):
        if self.cx == 0:
            self.cx = self.x + self.w // 2
        if self.cy == 0:
            self.cy = self.y + self.h // 2

    def iou(self, other: "Detection") -> float:
        """Intersection over Union with another detection."""
        ix1 = max(self.x, other.x)
        iy1 = max(self.y, other.y)
        ix2 = min(self.x + self.w, other.x + other.w)
        iy2 = min(self.y + self.h, other.y + other.h)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        union = self.w * self.h + other.w * other.h - inter
        return inter / union if union > 0 else 0.0


@dataclass
class DetectionResult:
    """Full result of one AI analysis run."""
    detections: list = field(default_factory=list)
    modality: str = "UNKNOWN"
    image_shape: tuple = (0, 0)
    processing_time_ms: float = 0.0
    summary: str = "No analysis performed"
    heatmap: Optional[np.ndarray] = None   # grayscale saliency map


# ─────────────────────────────────────────────────────────────────────────────
#  Thresholds (tunable)
# ─────────────────────────────────────────────────────────────────────────────
HIGH_THRESH   = 0.72
MEDIUM_THRESH = 0.52
MIN_AREA_PX   = 80       # minimum blob area in pixels
MAX_AREA_FRAC = 0.35     # maximum blob area as fraction of image area
MIN_SOLIDITY  = 0.30     # how "solid" a blob must be
MAX_BLOBS     = 20       # cap on candidates considered


# ─────────────────────────────────────────────────────────────────────────────
#  Main detector class
# ─────────────────────────────────────────────────────────────────────────────

class AbnormalityDetector:
    """
    Runs the full detection pipeline on a uint8 grayscale numpy array.
    """

    def __init__(self):
        self._ready = SCIPY_OK and SKIMAGE_OK

    @property
    def ready(self) -> bool:
        return self._ready

    def analyze(self, pixel_array: np.ndarray, modality: str = "CT") -> DetectionResult:
        """
        Main entry point.

        Parameters
        ----------
        pixel_array : np.ndarray
            uint8 grayscale image (H × W).
        modality : str
            DICOM modality string ("CT", "MR", "CR", "DX", etc.)

        Returns
        -------
        DetectionResult
        """
        import time
        t0 = time.perf_counter()

        result = DetectionResult(modality=modality, image_shape=pixel_array.shape[:2])

        if not self._ready:
            result.summary = "AI unavailable: scipy / scikit-image not installed."
            return result

        if pixel_array is None or pixel_array.size == 0:
            result.summary = "No image data."
            return result

        # Ensure uint8 2D
        img = self._to_uint8_gray(pixel_array)
        H, W = img.shape

        # Stage 1 – Preprocess
        enhanced = self._preprocess(img, modality)

        # Stage 2 – Extract candidates
        candidates = self._extract_candidates(enhanced, img, H, W)

        # Stage 3 – Score each candidate
        scored = []
        for blob in candidates:
            score = self._score_blob(blob, img, enhanced, H, W, modality)
            if score >= MEDIUM_THRESH:
                scored.append((blob, score))

        # Stage 4 – NMS
        scored = self._nms(scored, iou_thresh=0.40)

        # Stage 5 – Build Detection objects
        detections = []
        for blob, score in scored:
            y0, x0, y1, x1 = blob["bbox"]
            bw, bh = x1 - x0, y1 - y0
            if score >= HIGH_THRESH:
                category = "HIGH"
                label = f"High Confidence Finding  ({score*100:.0f}%)"
            else:
                category = "MEDIUM"
                label = f"Possible Abnormality  ({score*100:.0f}%)"
            det = Detection(
                x=x0, y=y0, w=bw, h=bh,
                score=score, label=label, category=category,
                cx=blob["centroid"][1], cy=blob["centroid"][0]
            )
            detections.append(det)

        # Sort by score descending
        detections.sort(key=lambda d: d.score, reverse=True)

        # Build heatmap
        heatmap = self._build_heatmap(img, detections)

        # Summary text
        n_high   = sum(1 for d in detections if d.category == "HIGH")
        n_medium = sum(1 for d in detections if d.category == "MEDIUM")
        if not detections:
            summary = "No significant abnormalities detected."
        else:
            parts = []
            if n_high:
                parts.append(f"{n_high} high-confidence finding(s)")
            if n_medium:
                parts.append(f"{n_medium} possible finding(s)")
            summary = "Detected: " + ", ".join(parts) + "."

        elapsed = (time.perf_counter() - t0) * 1000

        result.detections = detections
        result.summary = summary
        result.heatmap = heatmap
        result.processing_time_ms = elapsed
        return result

    # ─────────────────────────────────────────────────────────────────────
    #  Stage 1: Preprocessing
    # ─────────────────────────────────────────────────────────────────────
    def _preprocess(self, img: np.ndarray, modality: str) -> np.ndarray:
        """Apply CLAHE + smoothing, return enhanced uint8."""
        # CLAHE
        clahe_clip = 3.0 if modality in ("CT", "CR", "DX") else 2.0
        clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
        enhanced = clahe.apply(img)

        # Mild Gaussian blur
        enhanced = cv2.GaussianBlur(enhanced, (3, 3), sigmaX=0.8)
        return enhanced

    # ─────────────────────────────────────────────────────────────────────
    #  Stage 2: Candidate extraction
    # ─────────────────────────────────────────────────────────────────────
    def _extract_candidates(self, enhanced: np.ndarray, original: np.ndarray,
                             H: int, W: int) -> list:
        """Return list of blob dicts with region properties."""
        max_area = H * W * MAX_AREA_FRAC
        blobs_all = []

        # ── Method A: Otsu threshold on enhanced ───────────────────
        _, thresh_bright = cv2.threshold(
            enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        # Also look at dark regions (inverted)
        _, thresh_dark = cv2.threshold(
            enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        for thresh_img in (thresh_bright, thresh_dark):
            # Morphological close to fill small holes
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            closed = cv2.morphologyEx(thresh_img, cv2.MORPH_CLOSE, kernel, iterations=2)

            labeled, _ = ndi.label(closed)
            props = measure.regionprops(labeled, intensity_image=original.astype(float))

            for prop in props:
                area = prop.area
                if area < MIN_AREA_PX or area > max_area:
                    continue
                y0, x0, y1, x1 = prop.bbox
                blob = {
                    "bbox":     (y0, x0, y1, x1),
                    "centroid": prop.centroid,
                    "area":     area,
                    "mean_int": prop.mean_intensity,
                    "solidity": prop.solidity,
                    "eccentricity": prop.eccentricity,
                    "perimeter": prop.perimeter,
                    "label_img": (labeled == prop.label),
                }
                blobs_all.append(blob)

        # ── Method B: Laplacian-of-Gaussian blob detection ─────────
        log = cv2.Laplacian(enhanced, cv2.CV_64F)
        log_abs = np.abs(log).astype(np.uint8)
        _, log_thresh = cv2.threshold(
            log_abs, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        kernel2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        log_closed = cv2.morphologyEx(log_thresh, cv2.MORPH_CLOSE, kernel2, iterations=1)
        log_labeled, _ = ndi.label(log_closed)
        log_props = measure.regionprops(log_labeled, intensity_image=original.astype(float))
        for prop in log_props:
            area = prop.area
            if area < MIN_AREA_PX or area > max_area:
                continue
            y0, x0, y1, x1 = prop.bbox
            blobs_all.append({
                "bbox":     (y0, x0, y1, x1),
                "centroid": prop.centroid,
                "area":     area,
                "mean_int": prop.mean_intensity,
                "solidity": prop.solidity,
                "eccentricity": prop.eccentricity,
                "perimeter": prop.perimeter,
                "label_img": (log_labeled == prop.label),
            })

        # Deduplicate overlapping blobs (rough pass)
        unique = []
        for b in blobs_all:
            overlap = False
            for u in unique:
                cy0, cx0 = b["centroid"]
                cy1, cx1 = u["centroid"]
                dist = np.sqrt((cy0 - cy1) ** 2 + (cx0 - cx1) ** 2)
                if dist < 20:
                    overlap = True
                    break
            if not overlap:
                unique.append(b)

        # Sort by area (mid-size blobs are most interesting)
        mid_area = H * W * 0.002
        unique.sort(key=lambda b: abs(b["area"] - mid_area))
        return unique[:MAX_BLOBS]

    # ─────────────────────────────────────────────────────────────────────
    #  Stage 3: Scoring
    # ─────────────────────────────────────────────────────────────────────
    def _score_blob(self, blob: dict, img: np.ndarray, enhanced: np.ndarray,
                    H: int, W: int, modality: str) -> float:
        """
        Compute an anomaly score [0,1] for a blob based on:
          1. Intensity contrast vs. background
          2. Local texture / variance
          3. Shape regularity
          4. Edge density inside blob
          5. Location (avoid image border artifacts)
        """
        mask = blob["label_img"]
        y0, x0, y1, x1 = blob["bbox"]
        area = blob["area"]

        # ── 1. Intensity contrast ───────────────────────────────────
        blob_mean = blob["mean_int"]
        bg_mean   = img[~mask].mean() if (~mask).sum() > 0 else 128.0
        intensity_contrast = abs(blob_mean - bg_mean) / 255.0
        intensity_score = min(1.0, intensity_contrast * 2.5)

        # ── 2. Local variance (texture) ─────────────────────────────
        patch = img[y0:y1, x0:x1]
        local_std = patch.std() / 255.0
        # High variance inside the blob = interesting texture
        texture_score = min(1.0, local_std * 3.0)

        # ── 3. Shape regularity ─────────────────────────────────────
        # Compact, solid shapes (circles/ellipses) are suspicious
        solidity = blob["solidity"]
        ecc = blob["eccentricity"]
        perimeter = max(blob["perimeter"], 1)
        # Circularity = 4π·area / perimeter²
        circularity = min(1.0, (4 * np.pi * area) / (perimeter ** 2))
        shape_score = (solidity * 0.5 + circularity * 0.3 + (1 - ecc) * 0.2)
        shape_score = min(1.0, shape_score)

        # ── 4. Edge density ──────────────────────────────────────────
        edges = cv2.Canny(patch, 30, 100)
        edge_density = edges.mean() / 255.0
        edge_score = min(1.0, edge_density * 4.0)

        # ── 5. Location score (penalise corners) ────────────────────
        cy, cx = blob["centroid"]
        margin = 0.05
        in_x = margin * W < cx < (1 - margin) * W
        in_y = margin * H < cy < (1 - margin) * H
        location_score = 1.0 if (in_x and in_y) else 0.4

        # ── Weighted combination ─────────────────────────────────────
        # Weights tuned for medical imaging characteristics
        score = (
            intensity_score * 0.30 +
            texture_score   * 0.20 +
            shape_score     * 0.25 +
            edge_score      * 0.15 +
            location_score  * 0.10
        )

        # Modality-specific bias
        if modality in ("MR", "MRI"):
            # MRI: reward high-intensity round blobs (typical tumor appearance)
            if blob_mean > bg_mean and solidity > 0.6:
                score = min(1.0, score * 1.15)
        elif modality in ("CT",):
            # CT: reward high-density focal areas
            if intensity_contrast > 0.25:
                score = min(1.0, score * 1.10)
        elif modality in ("CR", "DX", "XR"):
            # X-ray: reward localised opacities
            if blob_mean > bg_mean + 30:
                score = min(1.0, score * 1.12)

        return float(np.clip(score, 0.0, 1.0))

    # ─────────────────────────────────────────────────────────────────────
    #  Stage 4: Non-Maximum Suppression
    # ─────────────────────────────────────────────────────────────────────
    def _nms(self, scored: list, iou_thresh: float = 0.40) -> list:
        """Remove overlapping detections, keep highest score."""
        if not scored:
            return []
        scored.sort(key=lambda x: x[1], reverse=True)
        kept = []
        for candidate in scored:
            blob_c, score_c = candidate
            y0c, x0c, y1c, x1c = blob_c["bbox"]
            det_c = Detection(x=x0c, y=y0c, w=x1c-x0c, h=y1c-y0c,
                               score=score_c, label="", category="")
            suppress = False
            for kept_blob, kept_score in kept:
                y0k, x0k, y1k, x1k = kept_blob["bbox"]
                det_k = Detection(x=x0k, y=y0k, w=x1k-x0k, h=y1k-y0k,
                                   score=kept_score, label="", category="")
                if det_c.iou(det_k) > iou_thresh:
                    suppress = True
                    break
            if not suppress:
                kept.append(candidate)
        return kept

    # ─────────────────────────────────────────────────────────────────────
    #  Heatmap generation
    # ─────────────────────────────────────────────────────────────────────
    def _build_heatmap(self, img: np.ndarray, detections: list) -> np.ndarray:
        """
        Build a saliency heatmap: Gaussian blobs centered on each detection,
        scaled by confidence score. Returns a float32 [0,1] H×W array.
        """
        H, W = img.shape[:2]
        heatmap = np.zeros((H, W), dtype=np.float32)
        for det in detections:
            cx, cy = det.cx, det.cy
            radius = max(det.w, det.h) // 2
            sigma  = max(radius * 0.6, 10)
            y_grid, x_grid = np.ogrid[:H, :W]
            gauss = np.exp(-((x_grid - cx) ** 2 + (y_grid - cy) ** 2) / (2 * sigma ** 2))
            heatmap += gauss * det.score

        # Normalize
        max_val = heatmap.max()
        if max_val > 0:
            heatmap /= max_val
        return heatmap

    # ─────────────────────────────────────────────────────────────────────
    #  Helpers
    # ─────────────────────────────────────────────────────────────────────
    @staticmethod
    def _to_uint8_gray(arr: np.ndarray) -> np.ndarray:
        """Convert any numpy array to uint8 grayscale."""
        if arr.ndim == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        if arr.dtype != np.uint8:
            lo, hi = arr.min(), arr.max()
            if hi > lo:
                arr = ((arr - lo) / (hi - lo) * 255).astype(np.uint8)
            else:
                arr = np.zeros_like(arr, dtype=np.uint8)
        return arr


# ─────────────────────────────────────────────────────────────────────────────
#  Module-level singleton
# ─────────────────────────────────────────────────────────────────────────────
_detector = None

def get_detector() -> AbnormalityDetector:
    global _detector
    if _detector is None:
        _detector = AbnormalityDetector()
    return _detector


def run_detection(pixel_array: np.ndarray, modality: str = "CT") -> DetectionResult:
    """Convenience function — runs detection on a uint8 grayscale array."""
    return get_detector().analyze(pixel_array, modality)
