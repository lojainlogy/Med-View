# MedView – DICOM Medical Imaging Viewer

A desktop application for viewing, annotating, and exporting DICOM medical images.

---

## Requirements

- Python 3.10 or higher
- pip

---

## Setup Instructions (VS Code)

### Step 1 – Install Python
Download from https://python.org/downloads  
Make sure to check **"Add Python to PATH"** during installation.

### Step 2 – Open the project in VS Code
1. Open VS Code
2. Click **File → Open Folder**
3. Select the **MedView** folder

### Step 3 – Open the Terminal in VS Code
Press:  **Ctrl + `**  (backtick key)

### Step 4 – Install dependencies
Paste this command and press Enter:

```
pip install pydicom numpy opencv-python pillow reportlab
```

Wait for all packages to finish installing.

### Step 5 – Run the application

```
python main.py
```

The MedView window will open.

---

## Features

| Feature | How to use |
|---|---|
| Open DICOM file | Toolbar → Open File |
| Open folder (CT/MRI series) | Toolbar → Open Folder |
| Navigate slices | ◀ ▶ buttons in sidebar |
| Zoom | Zoom + / Zoom − buttons, or mouse scroll wheel |
| Pan | Select Pan tool, then click-drag |
| Draw annotations | Select Draw tool, click-drag on image |
| Erase annotations | Select Erase tool, click-drag |
| Laser pointer | Select Laser tool, click on image (fades after 1s) |
| Measure distance | Select Measure tool, click point 1, then point 2 |
| Adjust window/level | Sliders in right panel |
| Export PNG / JPEG / PDF | Right panel → Save as… |

---

## Project Structure

```
MedView/
├── main.py              ← Entry point – run this
├── requirements.txt     ← Python dependencies
└── app/
    ├── __init__.py
    ├── gui.py           ← Main window and all UI logic
    ├── dicom_loader.py  ← DICOM reading with pydicom + numpy + opencv
    └── exporter.py      ← PNG / JPEG / PDF export with reportlab
```

---

## Supported File Types

- `.dcm` – Standard DICOM
- `.dicom` – DICOM alternate extension
- `.ima` – Siemens DICOM
- `.png` / `.jpg` – Regular images (no metadata)

---

## Notes

- Measurement tool uses real-world millimeters based on pixel spacing stored in the DICOM file
- Window / Level sliders default to values stored in the DICOM file
- Annotations (drawings, measurements) are included in exports but not in the original file
- PDF exports include a metadata header (patient info, modality, study date)
