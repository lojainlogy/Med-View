"""
gui.py  –  MedView main window with AI Abnormality Detection
"""

import os, math, threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, colorchooser
from PIL import Image, ImageTk, ImageDraw
import numpy as np

from app.dicom_loader import (
    load_dicom_file, load_folder, apply_windowing, DICOMImage, PYDICOM_AVAILABLE
)
from app import exporter
from app.ai_detector import run_detection, DetectionResult, SCIPY_OK, SKIMAGE_OK

# ── Palette ──────────────────────────────────────────────────────────────────
BG      = "#0d0f12";  BG2  = "#141720";  BG3    = "#1c2030";  BG4    = "#252a3a"
ACCENT  = "#00d4b4";  ACCENT2="#0099ff"; DANGER = "#ff4d6d";  WARN   = "#ffa940"
TEXT    = "#e8ecf4";  TEXT2= "#8891aa";  TEXT3  = "#4a5270"
BORDER  = "#2a3050";  BORDER2= "#3a4468"
COL_HIGH = "#ff4d6d"; COL_MED = "#ffa940"

# ─────────────────────────────────────────────────────────────────────────────
class MedViewApp:

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("MedView – DICOM Viewer  |  AI Edition")
        self.root.geometry("1380x800")
        self.root.minsize(960, 640)
        self.root.configure(bg=BG)

        self.images          = []
        self.current_idx     = 0
        self.zoom            = 1.0
        self.pan_x           = 0.0
        self.pan_y           = 0.0

        self.ww              = tk.IntVar(value=2000)
        self.wc              = tk.IntVar(value=400)
        self.brightness      = tk.IntVar(value=0)
        self._contrast_int   = tk.IntVar(value=10)

        self.current_tool    = tk.StringVar(value="pan")
        self.draw_color      = "#00d4b4"
        self.brush_size      = tk.IntVar(value=3)

        self.annotation_layer     = None
        self.ai_result            = None
        self.show_heatmap         = tk.BooleanVar(value=False)
        self.show_boxes           = tk.BooleanVar(value=True)
        self.ai_overlay_layer     = None
        self._ai_running          = False

        self.measure_p1      = None
        self.measuring       = False
        self.laser_after_id  = None
        self._pan_start      = None
        self._tk_image       = None
        self.drop_text_id    = None

        self._build_ui()

    # ─────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        self._build_toolbar()
        content = tk.Frame(self.root, bg=BG)
        content.pack(fill=tk.BOTH, expand=True)
        self._build_sidebar(content)
        self._build_canvas(content)
        self._build_right_panel(content)
        self._build_status_bar()
        self.set_tool("pan")

    # ── Toolbar ──────────────────────────────────────────────────────────
    def _build_toolbar(self):
        tb = tk.Frame(self.root, bg=BG2, height=46)
        tb.pack(fill=tk.X, side=tk.TOP)
        tb.pack_propagate(False)
        tk.Label(tb, text="MED",  bg=BG2, fg=ACCENT, font=("Courier",14,"bold")).pack(side=tk.LEFT, padx=(14,0))
        tk.Label(tb, text="VIEW", bg=BG2, fg=TEXT2,  font=("Courier",14,"bold")).pack(side=tk.LEFT)
        tk.Label(tb, text=" AI",  bg=BG2, fg=WARN,   font=("Courier",11,"bold")).pack(side=tk.LEFT)
        _sep(tb)
        _tbtn(tb,"Open File",  self.open_file)
        _tbtn(tb,"Open Folder",self.open_folder)
        _sep(tb)
        self._tool_btns = {}
        for tool in ("Pan","Draw","Erase","Laser","Measure"):
            key = tool.lower()
            self._tool_btns[key] = _tbtn(tb, tool, lambda k=key: self.set_tool(k))
        _sep(tb)
        _tbtn(tb,"Zoom +",self.zoom_in)
        _tbtn(tb,"Zoom -",self.zoom_out)
        _tbtn(tb,"Fit",   self.fit_to_window)
        _tbtn(tb,"Reset", self.reset_view)
        _sep(tb)
        _tbtn(tb,"Clear Annotations",self.clear_annotations)
        _sep(tb)
        self._ai_btn = tk.Button(tb, text="AI  Analyze", bg=BG4, fg=WARN,
            relief="flat", font=("Helvetica",9,"bold"),
            activebackground=BG3, activeforeground=WARN,
            cursor="hand2", padx=10, pady=2, command=self.run_ai_analysis)
        self._ai_btn.pack(side=tk.LEFT, padx=2, pady=8)
        _tbtn(tb,"Export",self.open_export_dialog, side=tk.RIGHT, padx=(0,12), accent=True)

    # ── Sidebar ───────────────────────────────────────────────────────────
    def _build_sidebar(self, parent):
        sb = tk.Frame(parent, bg=BG2, width=190)
        sb.pack(side=tk.LEFT, fill=tk.Y)
        sb.pack_propagate(False)
        _label(sb,"SERIES",small=True)
        fr = tk.Frame(sb, bg=BG2); fr.pack(fill=tk.BOTH, expand=True)
        sc = tk.Scrollbar(fr, orient=tk.VERTICAL, bg=BG3, troughcolor=BG2, width=6)
        self.thumb_list = tk.Listbox(fr, bg=BG2, fg=TEXT, selectbackground=BG3,
            selectforeground=ACCENT, activestyle="none", highlightthickness=0,
            bd=0, font=("Courier",9), yscrollcommand=sc.set)
        sc.config(command=self.thumb_list.yview)
        self.thumb_list.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sc.pack(side=tk.RIGHT, fill=tk.Y)
        self.thumb_list.bind("<<ListboxSelect>>", self._on_thumb_select)
        _label(sb,"NAVIGATION",small=True)
        nav = tk.Frame(sb, bg=BG2); nav.pack(fill=tk.X, padx=10, pady=4)
        _nbtn(nav,"<",self.prev_slice).pack(side=tk.LEFT)
        self.slice_label = tk.Label(nav, text="- / -", bg=BG2, fg=ACCENT,
                                    font=("Courier",10), width=8)
        self.slice_label.pack(side=tk.LEFT, expand=True)
        _nbtn(nav,">",self.next_slice).pack(side=tk.RIGHT)

    # ── Canvas ────────────────────────────────────────────────────────────
    def _build_canvas(self, parent):
        self.canvas_frame = tk.Frame(parent, bg=BG)
        self.canvas_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(self.canvas_frame, bg=BG, highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.drop_text_id = self.canvas.create_text(400, 300,
            text="Open a DICOM file or folder to begin\n\nOpen File  /  Open Folder\n\nSupports  .dcm  .dicom  .ima",
            fill=TEXT3, font=("Courier",12), justify=tk.CENTER)
        self.canvas.create_text(12, 12, anchor=tk.NW, text="",
            fill=ACCENT, font=("Courier",9), tags="overlay_info")
        self.canvas.bind("<ButtonPress-1>",  self._on_mouse_down)
        self.canvas.bind("<B1-Motion>",      self._on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>",self._on_mouse_up)
        self.canvas.bind("<Motion>",         self._on_mouse_move)
        self.canvas.bind("<MouseWheel>",     self._on_scroll)
        self.canvas.bind("<Button-4>",       self._on_scroll)
        self.canvas.bind("<Button-5>",       self._on_scroll)
        self.canvas.bind("<Configure>",      self._on_resize)

    # ── Right panel ───────────────────────────────────────────────────────
    def _build_right_panel(self, parent):
        rp = tk.Frame(parent, bg=BG2, width=240)
        rp.pack(side=tk.RIGHT, fill=tk.Y)
        rp.pack_propagate(False)

        crp = tk.Canvas(rp, bg=BG2, highlightthickness=0)
        sb2 = tk.Scrollbar(rp, orient=tk.VERTICAL, command=crp.yview, width=6)
        crp.configure(yscrollcommand=sb2.set)
        sb2.pack(side=tk.RIGHT, fill=tk.Y)
        crp.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        inner = tk.Frame(crp, bg=BG2)
        win_id = crp.create_window((0,0), window=inner, anchor=tk.NW)
        inner.bind("<Configure>", lambda e: crp.configure(scrollregion=crp.bbox("all")))
        crp.bind("<Configure>", lambda e: crp.itemconfig(win_id, width=e.width))

        _label(inner,"PATIENT INFO",small=True)
        self.meta_vars = {}
        for k,l in [("patient_name","Name"),("patient_id","ID"),
                    ("patient_dob","DOB"),("patient_sex","Sex")]:
            self.meta_vars[k] = _meta_row(inner,l)

        _label(inner,"ACQUISITION",small=True)
        for k,l in [("modality","Modality"),("study_date","Study Date"),
                    ("institution","Institution"),("pixel_spacing","Px Spacing"),
                    ("dimensions","Dimensions")]:
            self.meta_vars[k] = _meta_row(inner,l)

        _label(inner,"WINDOW / LEVEL",small=True)
        _slider(inner,"Window Width", self.ww,1,8000,self._on_wl_change)
        _slider(inner,"Window Center",self.wc,-1024,3071,self._on_wl_change)
        _slider(inner,"Brightness",   self.brightness,-100,100,self._on_wl_change)
        _slider(inner,"Contrast",     self._contrast_int,1,30,self._on_contrast_change)

        _label(inner,"DRAWING",small=True)
        cr = tk.Frame(inner, bg=BG2); cr.pack(fill=tk.X, padx=10, pady=2)
        tk.Label(cr, text="Color:", bg=BG2, fg=TEXT2, font=("Helvetica",9)).pack(side=tk.LEFT)
        self.color_swatch = tk.Label(cr, bg=self.draw_color, width=4, relief="flat", cursor="hand2")
        self.color_swatch.pack(side=tk.LEFT, padx=6)
        self.color_swatch.bind("<Button-1>", self._pick_color)
        _slider(inner,"Brush Size",self.brush_size,1,30,None)

        # ── AI section ────────────────────────────────────────────
        _label(inner,"AI DETECTION",small=True)
        self._ai_status_frame = tk.Frame(inner, bg=BG3,
            highlightbackground=BORDER2, highlightthickness=1)
        self._ai_status_frame.pack(fill=tk.X, padx=10, pady=4)
        self._ai_status_var = tk.StringVar(value="Ready - click Analyze AI")
        tk.Label(self._ai_status_frame, textvariable=self._ai_status_var,
            bg=BG3, fg=TEXT2, font=("Courier",8), wraplength=190,
            justify=tk.LEFT).pack(padx=6, pady=4, anchor=tk.W)

        tk.Button(inner, text="AI  Run Analysis", bg=BG4, fg=WARN,
            relief="flat", font=("Helvetica",9,"bold"),
            activebackground=BG3, activeforeground=WARN,
            cursor="hand2", command=self.run_ai_analysis
            ).pack(fill=tk.X, padx=10, pady=3, ipady=5)

        chk_row = tk.Frame(inner, bg=BG2); chk_row.pack(fill=tk.X, padx=10, pady=2)
        tk.Checkbutton(chk_row, text="Show Boxes", variable=self.show_boxes,
            bg=BG2, fg=TEXT2, selectcolor=BG3, activebackground=BG2,
            font=("Helvetica",8), command=self._on_ai_toggle).pack(side=tk.LEFT)
        tk.Checkbutton(chk_row, text="Heatmap", variable=self.show_heatmap,
            bg=BG2, fg=TEXT2, selectcolor=BG3, activebackground=BG2,
            font=("Helvetica",8), command=self._on_ai_toggle).pack(side=tk.LEFT, padx=8)

        tk.Button(inner, text="Clear AI Overlay", bg=BG3, fg=TEXT2, relief="flat",
            font=("Helvetica",8), activebackground=BG4, activeforeground=DANGER,
            cursor="hand2", command=self.clear_ai_overlay
            ).pack(fill=tk.X, padx=10, pady=2, ipady=3)

        _label(inner,"FINDINGS",small=True)
        self._findings_frame = tk.Frame(inner, bg=BG2)
        self._findings_frame.pack(fill=tk.X, padx=8, pady=2)

        _label(inner,"EXPORT",small=True)
        for fmt,cmd in [("Save as PNG",  lambda: self._quick_export("png")),
                         ("Save as JPEG", lambda: self._quick_export("jpeg")),
                         ("Save as PDF",  lambda: self._quick_export("pdf"))]:
            tk.Button(inner, text=fmt, bg=BG3, fg=TEXT2, relief="flat",
                activebackground=BG4, activeforeground=ACCENT,
                font=("Helvetica",9), cursor="hand2",
                command=cmd).pack(fill=tk.X, padx=10, pady=2, ipady=4)

    def _build_status_bar(self):
        sb = tk.Frame(self.root, bg=BG3, height=22)
        sb.pack(fill=tk.X, side=tk.BOTTOM)
        sb.pack_propagate(False)
        self.status_var = tk.StringVar(value="Ready  -  Open a DICOM file to begin")
        tk.Label(sb, textvariable=self.status_var, bg=BG3, fg=TEXT3,
            font=("Courier",8), anchor=tk.W).pack(side=tk.LEFT, padx=8)

    # ── File I/O ──────────────────────────────────────────────────────────
    def open_file(self):
        path = filedialog.askopenfilename(title="Open DICOM File",
            filetypes=[("DICOM files","*.dcm *.dicom *.ima"),("All files","*.*")])
        if path: self._load_paths([path])

    def open_folder(self):
        folder = filedialog.askdirectory(title="Open DICOM Folder")
        if not folder: return
        try:
            imgs = load_folder(folder)
            self.images = imgs; self.current_idx = 0
            self._clear_ai_state()
            self._refresh_thumb_list()
            self._display_current()
            self.set_status(f"Loaded {len(imgs)} slices from folder")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def _load_paths(self, paths):
        loaded, errors = [], []
        for p in paths:
            try: loaded.append(load_dicom_file(p))
            except Exception as e: errors.append(str(e))
        if errors and not loaded:
            messagebox.showerror("Load Error", "\n".join(errors[:3])); return
        self.images = loaded; self.current_idx = 0
        self._clear_ai_state()
        self._refresh_thumb_list()
        self._display_current()
        self.set_status(f"Loaded: {loaded[0].filename}")

    # ── Display ───────────────────────────────────────────────────────────
    def _display_current(self):
        if not self.images: return
        img = self.images[self.current_idx]
        display = apply_windowing(img.pixel_array, self.ww.get(), self.wc.get(),
                                  self.brightness.get(), self._contrast_int.get()/10.0)
        self.annotation_layer = Image.new("RGBA",(img.width,img.height),(0,0,0,0))
        self._update_meta(img)
        self.ww.set(img.window_width); self.wc.set(img.window_center)
        self.fit_to_window()
        self._render(display)
        self._update_slice_label()
        self._update_overlay_text()

    def _render(self, display_array=None):
        if not self.images: return
        img_obj = self.images[self.current_idx]
        if display_array is None:
            display_array = apply_windowing(img_obj.pixel_array,
                self.ww.get(),self.wc.get(),self.brightness.get(),
                self._contrast_int.get()/10.0)
        h, w = display_array.shape[:2]
        base = Image.fromarray(display_array, mode="L").convert("RGBA")

        # Heatmap layer
        if self.show_heatmap.get() and self.ai_result and self.ai_result.heatmap is not None:
            base = Image.alpha_composite(base,
                self._make_heatmap_overlay(self.ai_result.heatmap, w, h))

        # AI boxes layer
        if self.show_boxes.get() and self.ai_overlay_layer is not None:
            if self.ai_overlay_layer.size == base.size:
                base = Image.alpha_composite(base, self.ai_overlay_layer)

        # User annotation layer
        if self.annotation_layer and self.annotation_layer.size == base.size:
            base = Image.alpha_composite(base, self.annotation_layer)

        zw = max(1, int(w*self.zoom)); zh = max(1, int(h*self.zoom))
        scaled = base.resize((zw,zh), Image.LANCZOS)
        self._tk_image = ImageTk.PhotoImage(scaled)

        cw = self.canvas.winfo_width(); ch = self.canvas.winfo_height()
        cx = cw//2 + int(self.pan_x);  cy = ch//2 + int(self.pan_y)

        self.canvas.delete("image")
        if self.drop_text_id is not None:
            self.canvas.delete(self.drop_text_id); self.drop_text_id = None
        self.canvas.create_image(cx,cy,image=self._tk_image,anchor=tk.CENTER,tags="image")
        self.canvas.tag_lower("image")
        self.canvas.tag_raise("overlay_info")

    @staticmethod
    def _make_heatmap_overlay(heatmap, w, h):
        hm = np.array(Image.fromarray((heatmap*255).astype(np.uint8),mode="L").resize(
                (w,h),Image.LANCZOS)).astype(np.float32)/255.0
        r = (hm*255).astype(np.uint8); g = (hm*80).astype(np.uint8)
        b = np.zeros_like(r);          a = (hm*160).astype(np.uint8)
        return Image.fromarray(np.stack([r,g,b,a],axis=-1), mode="RGBA")

    # ── AI ────────────────────────────────────────────────────────────────
    def run_ai_analysis(self):
        if not self.images:
            messagebox.showwarning("No Image","Please open a DICOM file first."); return
        if self._ai_running: return
        if not (SCIPY_OK and SKIMAGE_OK):
            messagebox.showerror("Missing Libraries",
                "AI detection requires scipy and scikit-image.\n\n"
                "Run:  pip install scipy scikit-image"); return
        self._ai_running = True
        self._ai_btn.config(text="Analyzing...", state=tk.DISABLED)
        self._ai_status_var.set("Running analysis...")
        self.set_status("AI analysis running...")
        img_obj  = self.images[self.current_idx]
        modality = img_obj.modality or "CT"
        display  = apply_windowing(img_obj.pixel_array,self.ww.get(),self.wc.get(),
                                   self.brightness.get(),self._contrast_int.get()/10.0)
        def _worker():
            try:
                result = run_detection(display, modality)
                self.root.after(0, lambda: self._on_ai_done(result))
            except Exception as e:
                self.root.after(0, lambda: self._on_ai_error(str(e)))
        threading.Thread(target=_worker, daemon=True).start()

    def _on_ai_done(self, result):
        self._ai_running = False
        self._ai_btn.config(text="AI  Analyze", state=tk.NORMAL)
        self.ai_result = result
        if self.images:
            img_obj = self.images[self.current_idx]
            self.ai_overlay_layer = self._draw_ai_boxes(result,img_obj.width,img_obj.height)
        self._ai_status_var.set(f"{result.summary}\nTime: {result.processing_time_ms:.0f} ms")
        self.set_status(f"AI: {result.summary}")
        self._update_findings_list(result)
        self._render()

    def _on_ai_error(self, msg):
        self._ai_running = False
        self._ai_btn.config(text="AI  Analyze", state=tk.NORMAL)
        self._ai_status_var.set(f"Error: {msg}")
        messagebox.showerror("AI Error", msg)

    def _on_ai_toggle(self): self._render()

    def clear_ai_overlay(self):
        self._clear_ai_state(); self._render(); self.set_status("AI overlay cleared")

    def _clear_ai_state(self):
        self.ai_result = None; self.ai_overlay_layer = None
        self._ai_status_var.set("Ready - click Analyze AI")
        for w in self._findings_frame.winfo_children(): w.destroy()

    def _draw_ai_boxes(self, result, W, H):
        layer = Image.new("RGBA",(W,H),(0,0,0,0))
        draw  = ImageDraw.Draw(layer)
        for det in result.detections:
            col   = COL_HIGH if det.category == "HIGH" else COL_MED
            r,g,b = _hex_to_rgb(col)
            draw.rectangle([det.x,det.y,det.x+det.w,det.y+det.h],
                           outline=(r,g,b,220), fill=(r,g,b,30), width=2)
            cs = min(12, det.w//4, det.h//4)
            for pts in [
                [(det.x,det.y+cs),(det.x,det.y),(det.x+cs,det.y)],
                [(det.x+det.w-cs,det.y),(det.x+det.w,det.y),(det.x+det.w,det.y+cs)],
                [(det.x,det.y+det.h-cs),(det.x,det.y+det.h),(det.x+cs,det.y+det.h)],
                [(det.x+det.w-cs,det.y+det.h),(det.x+det.w,det.y+det.h),(det.x+det.w,det.y+det.h-cs)],
            ]:
                draw.line(pts, fill=(r,g,b,255), width=3)
            tx = det.x+4; ty = max(0, det.y-16)
            draw.rectangle([tx-2,ty-1,tx+len(det.label)*5+4,ty+13], fill=(r,g,b,200))
            draw.text((tx,ty), det.label, fill=(255,255,255,255))
        return layer

    def _update_findings_list(self, result):
        for w in self._findings_frame.winfo_children(): w.destroy()
        if not result.detections:
            tk.Label(self._findings_frame, text="No significant findings.",
                bg=BG2, fg=TEXT3, font=("Helvetica",8), wraplength=185
                ).pack(anchor=tk.W, pady=2); return
        for i,det in enumerate(result.detections):
            col = COL_HIGH if det.category=="HIGH" else COL_MED
            row = tk.Frame(self._findings_frame, bg=BG3,
                           highlightbackground=col, highlightthickness=1)
            row.pack(fill=tk.X, pady=2)
            tk.Label(row, text="*", bg=BG3, fg=col, font=("Helvetica",10)).pack(side=tk.LEFT, padx=4)
            info = tk.Frame(row, bg=BG3); info.pack(side=tk.LEFT, fill=tk.X, expand=True, pady=3)
            tk.Label(info, text=f"Finding #{i+1}", bg=BG3, fg=TEXT,
                font=("Helvetica",8,"bold"), anchor=tk.W).pack(fill=tk.X)
            tk.Label(info, text=f"Conf: {det.score*100:.0f}%  Pos:({det.cx},{det.cy})",
                bg=BG3, fg=TEXT2, font=("Courier",7), anchor=tk.W).pack(fill=tk.X)

    # ── Zoom / Pan ────────────────────────────────────────────────────────
    def zoom_in(self):
        self.zoom = min(self.zoom*1.2,12.0); self._render(); self._update_overlay_text()
    def zoom_out(self):
        self.zoom = max(self.zoom/1.2,0.05); self._render(); self._update_overlay_text()
    def fit_to_window(self):
        if not self.images: return
        img = self.images[self.current_idx]
        cw = self.canvas.winfo_width() or 800; ch = self.canvas.winfo_height() or 600
        self.zoom = min((cw-40)/img.width,(ch-40)/img.height)
        self.pan_x = self.pan_y = 0.0; self._render(); self._update_overlay_text()
    def reset_view(self):
        self.zoom=1.0; self.pan_x=self.pan_y=0.0; self._render(); self._update_overlay_text()

    # ── Tools ─────────────────────────────────────────────────────────────
    def set_tool(self, tool):
        self.current_tool.set(tool)
        cursors = {"pan":"fleur","draw":"pencil","erase":"circle",
                   "laser":"crosshair","measure":"crosshair"}
        self.canvas.config(cursor=cursors.get(tool,"crosshair"))
        for k,b in self._tool_btns.items():
            b.config(bg=ACCENT if k==tool else BG3, fg="#000000" if k==tool else TEXT2)
        self.measure_p1=None; self.measuring=False
        self.set_status(f"Tool: {tool.capitalize()}")

    # ── Mouse ─────────────────────────────────────────────────────────────
    def _on_mouse_down(self, event):
        tool = self.current_tool.get()
        cx,cy = self._canvas_to_image(event.x,event.y)
        if tool=="pan": self._pan_start=(event.x,event.y,self.pan_x,self.pan_y)
        elif tool in ("draw","erase"): self._last_draw=(cx,cy)
        elif tool=="laser": self._draw_laser(cx,cy)
        elif tool=="measure":
            if not self.measuring:
                self.measure_p1=(cx,cy); self.measuring=True
                self.set_status("Measure: click second point")
            else:
                self._finalize_measure(self.measure_p1,(cx,cy))
                self.measure_p1=None; self.measuring=False

    def _on_mouse_drag(self, event):
        tool=self.current_tool.get(); cx,cy=self._canvas_to_image(event.x,event.y)
        if tool=="pan" and self._pan_start:
            ox,oy,px0,py0=self._pan_start
            self.pan_x=px0+(event.x-ox); self.pan_y=py0+(event.y-oy); self._render()
        elif tool in ("draw","erase") and hasattr(self,"_last_draw"):
            self._stroke(self._last_draw,(cx,cy),tool); self._last_draw=(cx,cy)
        elif tool=="laser": self._draw_laser(cx,cy)

    def _on_mouse_up(self, event):
        self._pan_start=None
        if hasattr(self,"_last_draw"): del self._last_draw

    def _on_mouse_move(self, event):
        if not self.images: return
        cx,cy=self._canvas_to_image(event.x,event.y)
        img=self.images[self.current_idx]
        if 0<=cx<img.width and 0<=cy<img.height:
            hu=img.pixel_array[int(cy),int(cx)]
            self.set_status(f"x={int(cx)}  y={int(cy)}  HU={hu:.0f}  Zoom={self.zoom*100:.0f}%  Tool={self.current_tool.get().capitalize()}")
        if self.measuring and self.measure_p1:
            p1=self.measure_p1
            dx=(cx-p1[0])*img.pixel_spacing_col; dy=(cy-p1[1])*img.pixel_spacing_row
            self.set_status(f"Measuring ... {math.sqrt(dx*dx+dy*dy):.2f} mm")

    def _on_scroll(self, event):
        if event.num==4 or (hasattr(event,"delta") and event.delta>0): self.zoom_in()
        else: self.zoom_out()

    def _on_resize(self, event):
        if self.images: self._render()

    # ── Annotations ───────────────────────────────────────────────────────
    def _stroke(self, p1, p2, tool):
        if self.annotation_layer is None: return
        draw=ImageDraw.Draw(self.annotation_layer); size=max(1,self.brush_size.get())
        if tool=="draw":
            r,g,b=_hex_to_rgb(self.draw_color); draw.line([p1,p2],fill=(r,g,b,220),width=size)
        elif tool=="erase":
            x0,y0=int(p2[0])-size,int(p2[1])-size; x1,y1=int(p2[0])+size,int(p2[1])+size
            draw.ellipse([x0,y0,x1,y1],fill=(0,0,0,0))
        self._render()

    def _draw_laser(self, cx, cy):
        if self.annotation_layer is None: return
        if hasattr(self,"_laser_layer"): self.annotation_layer=self._laser_layer.copy()
        else: self._laser_layer=self.annotation_layer.copy()
        draw=ImageDraw.Draw(self.annotation_layer); r=12
        draw.ellipse([cx-r,cy-r,cx+r,cy+r],fill=(255,60,60,180),outline=(255,120,120,220),width=2)
        self._render()
        if self.laser_after_id: self.root.after_cancel(self.laser_after_id)
        self.laser_after_id=self.root.after(1000,self._clear_laser)

    def _clear_laser(self):
        if hasattr(self,"_laser_layer"):
            self.annotation_layer=self._laser_layer.copy(); del self._laser_layer; self._render()

    def _finalize_measure(self, p1, p2):
        if self.annotation_layer is None: return
        img=self.images[self.current_idx]
        dx=(p2[0]-p1[0])*img.pixel_spacing_col; dy=(p2[1]-p1[1])*img.pixel_spacing_row
        dist=math.sqrt(dx*dx+dy*dy)
        draw=ImageDraw.Draw(self.annotation_layer)
        draw.line([p1,p2],fill=(0,212,180,230),width=2)
        for px,py in (p1,p2): draw.ellipse([px-5,py-5,px+5,py+5],fill=(0,212,180,255))
        draw.text((int((p1[0]+p2[0])/2)+4, int((p1[1]+p2[1])/2)-14),
                  f"{dist:.2f} mm", fill=(0,212,180,255))
        self._render(); self.set_status(f"Measurement: {dist:.2f} mm")

    def clear_annotations(self):
        if not self.images: return
        img=self.images[self.current_idx]
        self.annotation_layer=Image.new("RGBA",(img.width,img.height),(0,0,0,0))
        self._render(); self.set_status("Annotations cleared")

    # ── WL sliders ────────────────────────────────────────────────────────
    def _on_wl_change(self,*_):
        if self.images: self._render(); self._update_overlay_text()
    def _on_contrast_change(self,*_):
        if self.images: self._render()

    # ── Slice nav ─────────────────────────────────────────────────────────
    def prev_slice(self):
        if self.current_idx>0:
            self.current_idx-=1; self._display_current()
            self.thumb_list.selection_clear(0,tk.END)
            self.thumb_list.selection_set(self.current_idx)
            self.thumb_list.see(self.current_idx)
    def next_slice(self):
        if self.current_idx<len(self.images)-1:
            self.current_idx+=1; self._display_current()
            self.thumb_list.selection_clear(0,tk.END)
            self.thumb_list.selection_set(self.current_idx)
            self.thumb_list.see(self.current_idx)
    def _on_thumb_select(self, event):
        sel=self.thumb_list.curselection()
        if sel: self.current_idx=sel[0]; self._display_current()
    def _refresh_thumb_list(self):
        self.thumb_list.delete(0,tk.END)
        for i,img in enumerate(self.images):
            self.thumb_list.insert(tk.END,f"  {i+1:>3}.  {img.filename[:20]}")
        if self.images: self.thumb_list.selection_set(0)
    def _update_slice_label(self):
        n=len(self.images); i=self.current_idx+1 if self.images else 0
        self.slice_label.config(text=f"{i} / {n}")

    # ── Meta ──────────────────────────────────────────────────────────────
    def _update_meta(self, img):
        self.meta_vars["patient_name"].set(str(img.patient_name))
        self.meta_vars["patient_id"].set(img.patient_id)
        self.meta_vars["patient_dob"].set(img.patient_dob)
        self.meta_vars["patient_sex"].set(img.patient_sex)
        self.meta_vars["modality"].set(img.modality)
        self.meta_vars["study_date"].set(img.study_date)
        self.meta_vars["institution"].set((img.institution or "")[:18])
        self.meta_vars["pixel_spacing"].set(f"{img.pixel_spacing_row:.3f}x{img.pixel_spacing_col:.3f} mm")
        self.meta_vars["dimensions"].set(f"{img.width}x{img.height}")

    # ── Export ────────────────────────────────────────────────────────────
    def open_export_dialog(self):
        if not self.images: messagebox.showwarning("No Image","Load a DICOM image first."); return
        ExportDialog(self.root, self)
    def _quick_export(self, fmt):
        if not self.images: messagebox.showwarning("No Image","Load a DICOM image first."); return
        path=filedialog.asksaveasfilename(defaultextension=f".{fmt}",
            filetypes=[(fmt.upper(),f"*.{fmt}")],initialfile=f"medview-export.{fmt}")
        if path: self._do_export(path,fmt)
    def _do_export(self, path, fmt):
        img_obj=self.images[self.current_idx]
        display=apply_windowing(img_obj.pixel_array,self.ww.get(),self.wc.get(),
                                self.brightness.get(),self._contrast_int.get()/10.0)
        merged=Image.new("RGBA",(img_obj.width,img_obj.height),(0,0,0,0))
        if self.show_heatmap.get() and self.ai_result and self.ai_result.heatmap is not None:
            merged=Image.alpha_composite(merged,
                self._make_heatmap_overlay(self.ai_result.heatmap,img_obj.width,img_obj.height))
        if self.show_boxes.get() and self.ai_overlay_layer is not None:
            if self.ai_overlay_layer.size==merged.size:
                merged=Image.alpha_composite(merged,self.ai_overlay_layer)
        if self.annotation_layer and self.annotation_layer.size==merged.size:
            merged=Image.alpha_composite(merged,self.annotation_layer)
        ai_summary=self.ai_result.summary if self.ai_result else "No AI analysis performed"
        meta={"patient_name":str(img_obj.patient_name),"patient_id":img_obj.patient_id,
              "patient_dob":img_obj.patient_dob,"modality":img_obj.modality,
              "study_date":img_obj.study_date,"institution":img_obj.institution,
              "dimensions":f"{img_obj.width}x{img_obj.height}",
              "pixel_spacing":f"{img_obj.pixel_spacing_row:.3f}x{img_obj.pixel_spacing_col:.3f} mm",
              "ai_findings":ai_summary}
        try:
            if fmt=="png": exporter.export_png(display,merged,path)
            elif fmt in ("jpeg","jpg"): exporter.export_jpeg(display,merged,path)
            elif fmt=="pdf": exporter.export_pdf(display,merged,path,meta)
            self.set_status(f"Exported -> {os.path.basename(path)}")
            messagebox.showinfo("Export Complete",f"Saved:\n{path}")
        except Exception as e:
            messagebox.showerror("Export Error",str(e))

    # ── Helpers ───────────────────────────────────────────────────────────
    def _canvas_to_image(self, ex, ey):
        if not self.images: return 0,0
        img=self.images[self.current_idx]
        cw=self.canvas.winfo_width(); ch=self.canvas.winfo_height()
        ox=cw/2+self.pan_x-(img.width*self.zoom)/2
        oy=ch/2+self.pan_y-(img.height*self.zoom)/2
        return (ex-ox)/self.zoom, (ey-oy)/self.zoom
    def _update_overlay_text(self):
        if not self.images: return
        img=self.images[self.current_idx]
        txt=(f"WW:{self.ww.get()}  WC:{self.wc.get()}  "
             f"Zoom:{self.zoom*100:.0f}%  {img.modality}  {img.width}x{img.height}")
        self.canvas.itemconfigure("overlay_info", text=txt)
    def set_status(self, msg): self.status_var.set(msg)
    def _pick_color(self, event=None):
        result=colorchooser.askcolor(color=self.draw_color,title="Pick Draw Color")
        if result and result[1]: self.draw_color=result[1]; self.color_swatch.config(bg=self.draw_color)

    def run(self):
        if not PYDICOM_AVAILABLE:
            messagebox.showwarning("Missing Dependency",
                "pydicom is not installed.\n\n"
                "Run:  pip install pydicom numpy opencv-python pillow reportlab scipy scikit-image\n\n"
                "Then restart MedView.")
        self.root.mainloop()


# ─────────────────────────────────────────────────────────────────────────────
class ExportDialog(tk.Toplevel):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app=app; self.title("Export Image")
        self.geometry("340x200"); self.resizable(False,False)
        self.configure(bg=BG2); self.grab_set()
        tk.Label(self,text="Export Image",bg=BG2,fg=ACCENT,font=("Courier",12,"bold")).pack(pady=(16,10))
        r1=tk.Frame(self,bg=BG2); r1.pack(fill=tk.X,padx=20,pady=4)
        tk.Label(r1,text="Format:",bg=BG2,fg=TEXT2,width=10,anchor=tk.W).pack(side=tk.LEFT)
        self.fmt_var=tk.StringVar(value="png")
        ttk.Combobox(r1,textvariable=self.fmt_var,values=["png","jpeg","pdf"],width=10,state="readonly").pack(side=tk.LEFT)
        r2=tk.Frame(self,bg=BG2); r2.pack(fill=tk.X,padx=20,pady=4)
        tk.Label(r2,text="Filename:",bg=BG2,fg=TEXT2,width=10,anchor=tk.W).pack(side=tk.LEFT)
        self.name_var=tk.StringVar(value="medview-export")
        tk.Entry(r2,textvariable=self.name_var,bg=BG3,fg=TEXT,insertbackground=TEXT,
            relief="flat",font=("Helvetica",10)).pack(side=tk.LEFT,fill=tk.X,expand=True)
        btns=tk.Frame(self,bg=BG2); btns.pack(pady=14)
        tk.Button(btns,text="Cancel",bg=BG3,fg=TEXT2,relief="flat",command=self.destroy,padx=14,pady=4).pack(side=tk.LEFT,padx=6)
        tk.Button(btns,text="Export",bg=ACCENT,fg="#000000",font=("Helvetica",9,"bold"),
            relief="flat",command=self._do_export,padx=14,pady=4).pack(side=tk.LEFT,padx=6)
    def _do_export(self):
        fmt=self.fmt_var.get(); name=self.name_var.get() or "medview-export"
        path=filedialog.asksaveasfilename(defaultextension=f".{fmt}",
            filetypes=[(fmt.upper(),f"*.{fmt}")],initialfile=f"{name}.{fmt}")
        if path: self.app._do_export(path,fmt)
        self.destroy()


# ── Widget helpers ────────────────────────────────────────────────────────────
def _tbtn(parent, text, command, side=tk.LEFT, padx=(2,2), accent=False):
    b=tk.Button(parent,text=text,command=command,bg=ACCENT if accent else BG3,
        fg="#000000" if accent else TEXT2,relief="flat",font=("Helvetica",9),
        activebackground=BG4,activeforeground=ACCENT,cursor="hand2",padx=8,pady=2)
    b.pack(side=side,padx=padx,pady=8); return b
def _nbtn(parent,text,command):
    return tk.Button(parent,text=text,command=command,bg=BG3,fg=TEXT2,relief="flat",
        font=("Helvetica",11),width=3,activebackground=BG4,activeforeground=ACCENT,cursor="hand2")
def _sep(parent):
    tk.Frame(parent,bg=BORDER,width=1).pack(side=tk.LEFT,fill=tk.Y,padx=4,pady=10)
def _label(parent,text,small=False):
    tk.Label(parent,text=text,bg=BG2,fg=TEXT3,font=("Courier",8 if small else 10),
        anchor=tk.W).pack(fill=tk.X,padx=10,pady=(8,2))
def _meta_row(parent,label):
    var=tk.StringVar(value="-"); row=tk.Frame(parent,bg=BG2); row.pack(fill=tk.X,padx=10,pady=1)
    tk.Label(row,text=label+":",bg=BG2,fg=TEXT3,font=("Helvetica",8),width=10,anchor=tk.W).pack(side=tk.LEFT)
    tk.Label(row,textvariable=var,bg=BG2,fg=TEXT,font=("Courier",8),anchor=tk.E).pack(side=tk.RIGHT)
    return var
def _slider(parent,label,var,from_,to,command):
    f=tk.Frame(parent,bg=BG2); f.pack(fill=tk.X,padx=10,pady=2)
    h=tk.Frame(f,bg=BG2); h.pack(fill=tk.X)
    tk.Label(h,text=label,bg=BG2,fg=TEXT2,font=("Helvetica",8)).pack(side=tk.LEFT)
    tk.Label(h,textvariable=var,bg=BG2,fg=ACCENT,font=("Courier",8)).pack(side=tk.RIGHT)
    tk.Scale(f,variable=var,from_=from_,to=to,orient=tk.HORIZONTAL,showvalue=False,
        bg=BG2,fg=ACCENT,troughcolor=BG3,highlightthickness=0,bd=0,
        sliderrelief="flat",command=command).pack(fill=tk.X)
def _hex_to_rgb(h):
    h=h.lstrip("#"); return tuple(int(h[i:i+2],16) for i in (0,2,4))
