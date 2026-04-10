"""
dicom_loader.py
Handles reading DICOM files and extracting pixel data + metadata.
"""

import os
import numpy as np

try:
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut
    PYDICOM_AVAILABLE = True
except ImportError:
    PYDICOM_AVAILABLE = False

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


class DICOMImage:
    """Holds all data for one DICOM slice."""

    def __init__(self):
        self.pixel_array = None       # raw numpy array (HU or raw values)
        self.display_array = None     # uint8 numpy array ready for display
        self.width = 0
        self.height = 0
        self.filepath = ""
        self.filename = ""

        # Metadata
        self.patient_name = "Unknown"
        self.patient_id = "Unknown"
        self.patient_dob = "Unknown"
        self.patient_sex = "Unknown"
        self.modality = "Unknown"
        self.study_date = "Unknown"
        self.institution = "Unknown"
        self.series_description = "Unknown"
        self.slice_location = None
        self.instance_number = 0

        # Pixel spacing for measurements (mm per pixel)
        self.pixel_spacing_row = 1.0
        self.pixel_spacing_col = 1.0

        # Window / Level defaults
        self.window_center = 400
        self.window_width = 2000

        self.bits_allocated = 16
        self.rescale_intercept = 0
        self.rescale_slope = 1


def load_dicom_file(filepath: str) -> DICOMImage:
    """
    Load a DICOM file and return a DICOMImage object.
    Raises RuntimeError if pydicom is not installed or file is invalid.
    """
    if not PYDICOM_AVAILABLE:
        raise RuntimeError(
            "pydicom is not installed.\n"
            "Run:  pip install pydicom"
        )

    ds = pydicom.dcmread(filepath, force=True)

    img = DICOMImage()
    img.filepath = filepath
    img.filename = os.path.basename(filepath)

    # ── Metadata ────────────────────────────────────────────────
    def safe_get(tag, default="Unknown"):
        val = getattr(ds, tag, default)
        return str(val).strip() if val not in (None, "") else default

    img.patient_name    = safe_get("PatientName")
    img.patient_id      = safe_get("PatientID")
    img.patient_dob     = _format_date(safe_get("PatientBirthDate"))
    img.patient_sex     = safe_get("PatientSex")
    img.modality        = safe_get("Modality")
    img.study_date      = _format_date(safe_get("StudyDate"))
    img.institution     = safe_get("InstitutionName")
    img.series_description = safe_get("SeriesDescription")
    img.instance_number = int(getattr(ds, "InstanceNumber", 0) or 0)

    try:
        img.slice_location = float(ds.SliceLocation)
    except Exception:
        img.slice_location = None

    # ── Pixel Spacing ────────────────────────────────────────────
    ps = getattr(ds, "PixelSpacing", None)
    if ps and len(ps) >= 2:
        try:
            img.pixel_spacing_row = float(ps[0])
            img.pixel_spacing_col = float(ps[1])
        except Exception:
            pass

    # ── Window / Level ───────────────────────────────────────────
    wc = getattr(ds, "WindowCenter", None)
    ww = getattr(ds, "WindowWidth", None)
    if wc is not None:
        try:
            img.window_center = int(float(wc) if not hasattr(wc, "__iter__") else float(wc[0]))
        except Exception:
            pass
    if ww is not None:
        try:
            img.window_width = int(float(ww) if not hasattr(ww, "__iter__") else float(ww[0]))
        except Exception:
            pass

    # ── Rescale ──────────────────────────────────────────────────
    img.rescale_intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
    img.rescale_slope     = float(getattr(ds, "RescaleSlope", 1) or 1)
    img.bits_allocated    = int(getattr(ds, "BitsAllocated", 16) or 16)

    # ── Pixel Data ───────────────────────────────────────────────
    raw = ds.pixel_array.astype(np.float32)
    raw = raw * img.rescale_slope + img.rescale_intercept

    img.pixel_array = raw
    img.height, img.width = raw.shape[:2]

    # Build initial display (using default WW/WC from file)
    img.display_array = apply_windowing(raw, img.window_width, img.window_center)

    return img


def apply_windowing(pixel_array: np.ndarray, window_width: int,
                    window_center: int, brightness: int = 0,
                    contrast: float = 1.0) -> np.ndarray:
    """
    Apply DICOM windowing (WW/WC) and optional brightness/contrast.
    Returns a uint8 grayscale numpy array ready for display.
    """
    ww = max(1, window_width)
    wc = window_center

    lo = wc - ww / 2.0
    hi = wc + ww / 2.0

    # Clamp to window
    arr = np.clip(pixel_array, lo, hi)

    # Normalize to 0-255
    arr = ((arr - lo) / (hi - lo) * 255.0)

    # Apply brightness
    arr = arr + brightness

    # Apply contrast around midpoint
    arr = 128.0 + (arr - 128.0) * contrast

    arr = np.clip(arr, 0, 255).astype(np.uint8)

    # Enhance with OpenCV if available
    if CV2_AVAILABLE and arr.ndim == 2:
        arr = cv2.equalizeHist(arr) if False else arr  # optional – off by default
        arr = cv2.GaussianBlur(arr, (0, 0), sigmaX=0.4)  # slight smoothing

    return arr


def load_folder(folder_path: str) -> list:
    """
    Scan a folder for DICOM files and return a sorted list of DICOMImage objects.
    Sorted by InstanceNumber / SliceLocation.
    """
    if not PYDICOM_AVAILABLE:
        raise RuntimeError("pydicom is not installed.\nRun:  pip install pydicom")

    DICOM_EXTS = {".dcm", ".dicom", ".ima", ""}
    files = []
    for fname in os.listdir(folder_path):
        fpath = os.path.join(folder_path, fname)
        if os.path.isfile(fpath):
            ext = os.path.splitext(fname)[1].lower()
            if ext in DICOM_EXTS:
                files.append(fpath)

    if not files:
        raise ValueError("No DICOM files found in the selected folder.")

    images = []
    for fpath in files:
        try:
            images.append(load_dicom_file(fpath))
        except Exception:
            continue  # skip non-DICOM files silently

    if not images:
        raise ValueError("Could not read any valid DICOM files from the folder.")

    # Sort by instance number, then slice location
    images.sort(key=lambda x: (x.instance_number, x.slice_location or 0))
    return images


# ── Helpers ──────────────────────────────────────────────────────────────────

def _format_date(raw: str) -> str:
    """Convert YYYYMMDD → YYYY-MM-DD."""
    raw = str(raw).strip()
    if len(raw) == 8 and raw.isdigit():
        return f"{raw[:4]}-{raw[4:6]}-{raw[6:]}"
    return raw
