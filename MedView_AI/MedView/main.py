"""
MedView – DICOM Medical Imaging Viewer
Run:  python main.py
"""

from app.gui import MedViewApp

if __name__ == "__main__":
    app = MedViewApp()
    app.run()
