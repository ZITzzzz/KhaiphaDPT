"""
Garbage Classifier — Desktop App (YOLOv8n-cls)
Yêu cầu: pip install ultralytics pillow opencv-python matplotlib
Model: runs/classify/garbage_yolo/weights/best.pt
"""
import os
import sys
import csv
import sqlite3
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk, ImageDraw, ImageFont

# ─── Load model ──────────────────────────────────────────────────────────────
MODEL_PATH = "runs/classify/runs/classify/garbage_yolo/weights/best.pt"
model       = None
MODEL_CLASSES = {}

# ─── Mappings ─────────────────────────────────────────────────────────────────
VI_NAMES = {
    "battery":     "Pin",
    "biological":  "Thực phẩm",
    "brown-glass": "Thủy tinh nâu",
    "cardboard":   "Bìa giấy",
    "clothes":     "Quần áo",
    "green-glass": "Thủy tinh xanh",
    "metal":       "Kim loại",
    "paper":       "Giấy",
    "plastic":     "Nhựa",
    "shoes":       "Giày dép",
    "trash":       "Rác tổng hợp",
    "white-glass": "Thủy tinh trắng",
}

BIN_MAP = {
    "battery":     "Rác nguy hại",
    "biological":  "Rác hữu cơ",
    "brown-glass": "Tái chế (thủy tinh)",
    "cardboard":   "Tái chế (giấy)",
    "clothes":     "Thu gom quần áo",
    "green-glass": "Tái chế (thủy tinh)",
    "metal":       "Tái chế (kim loại)",
    "paper":       "Tái chế (giấy)",
    "plastic":     "Tái chế (nhựa)",
    "shoes":       "Thu gom đồ cũ",
    "trash":       "Rác sinh hoạt",
    "white-glass": "Tái chế (thủy tinh)",
}

# [3] Màu cho từng loại thùng
BIN_COLORS = {
    "Rác nguy hại":        "#c62828",
    "Rác hữu cơ":          "#6d4c41",
    "Tái chế (thủy tinh)": "#1565c0",
    "Tái chế (giấy)":      "#1565c0",
    "Tái chế (kim loại)":  "#1565c0",
    "Tái chế (nhựa)":      "#1565c0",
    "Thu gom quần áo":     "#6a1b9a",
    "Thu gom đồ cũ":       "#6a1b9a",
    "Rác sinh hoạt":       "#546e7a",
}

RECYCLE_TIPS = {
    "battery":     "Không bỏ vào thùng thường. Mang đến điểm thu gom pin.",
    "biological":  "Có thể ủ compost hoặc bỏ vào thùng rác hữu cơ.",
    "brown-glass": "Rửa sạch và bỏ vào thùng tái chế.",
    "cardboard":   "Giữ khô ráo trước khi tái chế.",
    "clothes":     "Quyên góp hoặc bỏ vào thùng thu gom đồ cũ.",
    "green-glass": "Rửa sạch và tái chế.",
    "metal":       "Có giá trị tái chế cao.",
    "paper":       "Không tái chế giấy dính dầu mỡ.",
    "plastic":     "Rửa sạch và tái chế theo loại nhựa.",
    "shoes":       "Quyên góp hoặc đem tái chế.",
    "trash":       "Không tái chế được, bỏ vào rác sinh hoạt.",
    "white-glass": "Tái chế cùng nhóm thủy tinh.",
}

HAZARDOUS = {"Rác nguy hại"}  # loại cần cảnh báo đỏ

# ─── Database ────────────────────────────────────────────────────────────────
DB_PATH  = "garbage_log.db"
_db_lock = threading.Lock()

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp  TEXT NOT NULL,
                mode       TEXT,
                class_en   TEXT,
                class_vi   TEXT,
                confidence REAL,
                bin_cat    TEXT
            )
        """)
        conn.commit()

def db_insert(ts, mode, class_en, class_vi, confidence, bin_cat):
    with _db_lock:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                "INSERT INTO predictions (timestamp,mode,class_en,class_vi,confidence,bin_cat)"
                " VALUES (?,?,?,?,?,?)",
                (ts, mode, class_en, class_vi, confidence, bin_cat)
            )
            conn.commit()

def db_fetch(limit=200, days=None):
    with _db_lock:
        with sqlite3.connect(DB_PATH) as conn:
            if days is not None:
                since = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
                rows = conn.execute(
                    "SELECT id,timestamp,mode,class_vi,confidence,bin_cat"
                    " FROM predictions WHERE timestamp>=? ORDER BY id DESC LIMIT ?",
                    (since, limit)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id,timestamp,mode,class_vi,confidence,bin_cat"
                    " FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
    return rows

def db_count_by_class(days=None):
    with _db_lock:
        with sqlite3.connect(DB_PATH) as conn:
            if days is not None:
                since = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
                rows = conn.execute(
                    "SELECT class_vi,COUNT(*) FROM predictions"
                    " WHERE timestamp>=? GROUP BY class_vi ORDER BY COUNT(*) DESC", (since,)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT class_vi,COUNT(*) FROM predictions"
                    " GROUP BY class_vi ORDER BY COUNT(*) DESC"
                ).fetchall()
    return {r[0]: r[1] for r in rows}

def db_total(days=None):
    with _db_lock:
        with sqlite3.connect(DB_PATH) as conn:
            if days is not None:
                since = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
                r = conn.execute("SELECT COUNT(*) FROM predictions WHERE timestamp>=?", (since,)).fetchone()
            else:
                r = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()
    return r[0] if r else 0

def db_clear():
    with _db_lock:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("DELETE FROM predictions")
            conn.commit()

def db_fetch_all_for_export():
    with _db_lock:
        with sqlite3.connect(DB_PATH) as conn:
            rows = conn.execute(
                "SELECT timestamp,mode,class_en,class_vi,confidence,bin_cat"
                " FROM predictions ORDER BY id ASC"
            ).fetchall()
    return rows

# ─── Prediction ──────────────────────────────────────────────────────────────
def predict_pil(pil_img):
    results = model.predict(pil_img, imgsz=224, verbose=False)
    probs = results[0].probs
    top3 = [(MODEL_CLASSES[probs.top5[i]], float(probs.top5conf.tolist()[i])) for i in range(3)]
    return top3

def predict_frame(frame_bgr):
    return predict_pil(Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)))

# ─── App state ───────────────────────────────────────────────────────────────
class AppState:
    def __init__(self):
        self.mode          = "image"
        self.capture       = None
        self.running       = False
        self.thread        = None
        # [1] stable-log tracking
        self.stable_class  = None
        self.stable_count  = 0
        self.logged_class  = None   # class vừa được log, tránh log lại liên tục

state = AppState()
current_pil_frame = None   # [5] frame hiện tại để chụp

LOG_STABLE_FRAMES = 8      # [1] số frame liên tiếp cùng class mới log

# ═══════════════════════════════════════════════════════════════════════════════
#  GUI
# ═══════════════════════════════════════════════════════════════════════════════
root = tk.Tk()
root.title("Hệ thống phân loại rác — YOLOv8")
root.geometry("1100x700")
root.configure(bg="#f0f6f0")
root.minsize(900, 600)

init_db()

# [4] Status bar — pack TRƯỚC sidebar/main
status_bar = tk.Frame(root, bg="#263238", height=28)
status_bar.pack(side="bottom", fill="x")
status_bar.pack_propagate(False)

status_mode_var = tk.StringVar(value="Sẵn sàng")
status_count_var = tk.StringVar(value="")
status_time_var  = tk.StringVar(value="")

tk.Label(status_bar, textvariable=status_mode_var, bg="#263238", fg="#80cbc4",
         font=("Segoe UI", 9), anchor="w").pack(side="left", padx=12)
tk.Label(status_bar, textvariable=status_count_var, bg="#263238", fg="#a5d6a7",
         font=("Segoe UI", 9), anchor="center").pack(side="left", padx=20)
tk.Label(status_bar, textvariable=status_time_var, bg="#263238", fg="#90a4ae",
         font=("Segoe UI", 9), anchor="e").pack(side="right", padx=12)

def update_status_clock():
    status_time_var.set(time.strftime("%H:%M:%S  %d/%m/%Y"))
    today_count = db_total(days=1)
    status_count_var.set(f"Hôm nay: {today_count} lần phân loại")
    root.after(1000, update_status_clock)

# ── Loading screen (hiện trong khi load model) ──────────────────────────────
# [4] Hiển thị trước khi load model
loading_win = tk.Toplevel(root)
loading_win.title("Đang khởi động...")
loading_win.geometry("340x110")
loading_win.resizable(False, False)
loading_win.grab_set()
loading_win.configure(bg="#f0f6f0")
tk.Label(loading_win, text="Đang tải model YOLOv8...", font=("Segoe UI", 12),
         bg="#f0f6f0", fg="#2e7d32").pack(pady=(22, 8))
prog = ttk.Progressbar(loading_win, mode="indeterminate", length=260)
prog.pack()
prog.start(12)
loading_win.update()

def load_model():
    global model, MODEL_CLASSES
    try:
        from ultralytics import YOLO
        model = YOLO(MODEL_PATH)
        MODEL_CLASSES = model.names
    except Exception as e:
        loading_win.destroy()
        messagebox.showerror("Lỗi", f"Không load được model:\n{MODEL_PATH}\n\n{e}")
        sys.exit(1)
    loading_win.destroy()

load_model()

# ── Style ────────────────────────────────────────────────────────────────────
style = ttk.Style()
style.configure("TButton",    padding=6,  font=("Segoe UI", 10))
style.configure("Active.TButton", padding=6, font=("Segoe UI", 10, "bold"))

# ─── Sidebar ─────────────────────────────────────────────────────────────────
sidebar = tk.Frame(root, bg="#1b5e20", width=220)
sidebar.pack(side="left", fill="y", padx=0, pady=0)
sidebar.pack_propagate(False)

tk.Label(sidebar, text="PHÂN LOẠI RÁC", bg="#1b5e20", fg="#a5d6a7",
         font=("Segoe UI", 13, "bold")).pack(pady=(16, 4))
tk.Label(sidebar, text="YOLOv8n-cls", bg="#1b5e20", fg="#558b2f",
         font=("Segoe UI", 9)).pack(pady=(0, 16))

# [5] Active mode indicator — dùng tk.Button để kiểm soát màu
MODE_BTNS = {}
def _make_mode_btn(parent, text, mode):
    btn = tk.Button(parent, text=text, bg="#2e7d32", fg="white",
                    activebackground="#1b5e20", activeforeground="white",
                    relief="flat", font=("Segoe UI", 10), cursor="hand2",
                    bd=0, pady=8)
    btn.pack(fill="x", padx=12, pady=3)
    MODE_BTNS[mode] = btn
    return btn

btn_img = _make_mode_btn(sidebar, "  Tải ảnh", "image")
btn_cam = _make_mode_btn(sidebar, "  Webcam (real-time)", "webcam")
btn_vid = _make_mode_btn(sidebar, "  Video file", "video")

tk.Frame(sidebar, bg="#388e3c", height=1).pack(fill="x", padx=12, pady=10)

# [2] Confidence threshold slider
tk.Label(sidebar, text="Ngưỡng tin cậy:", bg="#1b5e20", fg="#c8e6c9",
         font=("Segoe UI", 9)).pack(anchor="w", padx=14, pady=(2, 0))

conf_frame = tk.Frame(sidebar, bg="#1b5e20")
conf_frame.pack(fill="x", padx=12, pady=(2, 8))
conf_var = tk.IntVar(value=50)
conf_lbl = tk.Label(conf_frame, text="50%", bg="#1b5e20", fg="#a5d6a7",
                    font=("Segoe UI", 9, "bold"), width=4)
conf_lbl.pack(side="right")
conf_slider = tk.Scale(conf_frame, from_=10, to=95, orient="horizontal",
                       variable=conf_var, bg="#1b5e20", fg="#c8e6c9",
                       troughcolor="#388e3c", highlightthickness=0,
                       showvalue=False, sliderlength=14,
                       command=lambda v: conf_lbl.config(text=f"{v}%"))
conf_slider.pack(side="left", fill="x", expand=True)

tk.Frame(sidebar, bg="#388e3c", height=1).pack(fill="x", padx=12, pady=4)

# Control buttons
def _ctrl_btn(text, cmd):
    b = ttk.Button(sidebar, text=text, command=cmd)
    b.pack(fill="x", padx=12, pady=3)
    return b

btn_start   = _ctrl_btn("▶  Start",       lambda: start_stream())
btn_stop    = _ctrl_btn("■  Stop",        lambda: stop_stream())
btn_capture = _ctrl_btn("Chụp ảnh",      lambda: capture_frame())  # [5]
btn_csv     = _ctrl_btn("Xuất CSV",       lambda: export_csv())
btn_history = _ctrl_btn("Lịch sử",       lambda: show_history())
btn_stats   = _ctrl_btn("Thống kê",      lambda: show_stats())

# ─── Main area ───────────────────────────────────────────────────────────────
main = tk.Frame(root, bg="#f0f6f0")
main.pack(side="left", fill="both", expand=True)

display_frame = tk.Frame(main, bg="#dff0d8", bd=0)
display_frame.pack(side="top", fill="both", expand=True, padx=10, pady=(10, 4))
img_label = tk.Label(display_frame, bg="#dff0d8")
img_label.pack(expand=True, padx=10, pady=10)

result_panel = tk.Frame(main, bg="#f0f6f0")
result_panel.pack(side="bottom", fill="x", padx=10, pady=4)

# [3] result_text + bin_text với màu động
result_text = tk.Label(result_panel, text="Kết quả: —",
                       font=("Segoe UI", 15, "bold"), bg="#f0f6f0",
                       fg="#2e7d32", anchor="w")
result_text.pack(fill="x", padx=6, pady=(4, 0))

bin_badge = tk.Label(result_panel, text="  Thùng: —  ",
                     font=("Segoe UI", 11, "bold"), bg="#546e7a", fg="white",
                     anchor="w", padx=8, pady=3)
bin_badge.pack(fill="x", padx=6, pady=(2, 0))

# Cảnh báo nguy hại — ẩn mặc định
warn_label = tk.Label(result_panel,
                      text="⚠  RÁC NGUY HẠI — Không bỏ vào thùng thường!",
                      font=("Segoe UI", 10, "bold"), bg="#b71c1c", fg="white",
                      anchor="w", padx=8, pady=4)

tip_text = tk.Label(result_panel, text="Gợi ý: —",
                    font=("Segoe UI", 10), bg="#f0f6f0", fg="#555",
                    anchor="w", wraplength=800, justify="left")
tip_text.pack(fill="x", padx=6, pady=(2, 4))

# Top-3 bars
top3_frame = tk.LabelFrame(main, text=" Top 3 dự đoán ",
                            bg="#f0f6f0", font=("Segoe UI", 9, "bold"), fg="#2e7d32")
top3_frame.pack(fill="x", padx=10, pady=(0, 6))

bar_rows = []
BAR_WIDTH = 320
for i in range(3):
    row = tk.Frame(top3_frame, bg="#f0f6f0")
    row.pack(fill="x", padx=8, pady=3)
    lbl = tk.Label(row, text="—", width=20, anchor="w",
                   font=("Segoe UI", 9), bg="#f0f6f0")
    lbl.pack(side="left")
    bar_bg = tk.Frame(row, bg="#e0e0e0", width=BAR_WIDTH, height=14)
    bar_bg.pack(side="left", padx=6)
    bar_bg.pack_propagate(False)
    bar_fill = tk.Frame(bar_bg, bg="#66bb6a", height=14)
    bar_fill.place(x=0, y=0, width=0, height=14)
    pct_lbl = tk.Label(row, text="", width=7, anchor="e",
                       font=("Segoe UI", 9), bg="#f0f6f0")
    pct_lbl.pack(side="left")
    bar_rows.append((lbl, bar_fill, pct_lbl))

# ─── [5] Active mode highlight ───────────────────────────────────────────────
def _set_active_mode(mode):
    state.mode = mode
    for m, btn in MODE_BTNS.items():
        if m == mode:
            btn.config(bg="#388e3c", font=("Segoe UI", 10, "bold"),
                       relief="sunken")
        else:
            btn.config(bg="#2e7d32", font=("Segoe UI", 10),
                       relief="flat")

_set_active_mode("image")  # mặc định

def set_mode_image():
    stop_stream()
    _set_active_mode("image")
    status_mode_var.set("Chế độ: Tải ảnh")

def set_mode_webcam():
    stop_stream()
    _set_active_mode("webcam")
    status_mode_var.set("Chế độ: Webcam — nhấn Start")

def set_mode_video():
    stop_stream()
    _set_active_mode("video")
    status_mode_var.set("Chế độ: Video — nhấn Start")

btn_img.config(command=set_mode_image)
btn_cam.config(command=set_mode_webcam)
btn_vid.config(command=set_mode_video)

# ─── UI helpers ──────────────────────────────────────────────────────────────
def update_result_ui(top3):
    if not top3:
        return
    best_en, best_conf = top3[0]
    threshold = conf_var.get() / 100.0   # [2]

    if best_conf < threshold:
        # [2] Dưới ngưỡng → không xác định
        result_text.config(text=f"Kết quả: Không xác định ({best_conf*100:.1f}%)",
                           fg="#9e9e9e")
        bin_badge.config(text="  Thùng: —  ", bg="#546e7a")
        warn_label.pack_forget()
        tip_text.config(text="Độ tin cậy thấp hơn ngưỡng. Thử chụp lại rõ hơn.")
        for lbl, bar_fill, pct_lbl in bar_rows:
            lbl.config(text="—")
            bar_fill.place(x=0, y=0, width=0, height=14)
            pct_lbl.config(text="")
        return

    best_vi  = VI_NAMES.get(best_en, best_en)
    bin_cat  = BIN_MAP.get(best_en, "—")
    bin_color = BIN_COLORS.get(bin_cat, "#546e7a")  # [3]

    result_text.config(text=f"Kết quả: {best_vi}  ({best_conf*100:.1f}%)",
                       fg="#1b5e20")
    bin_badge.config(text=f"  Thùng: {bin_cat}  ", bg=bin_color)

    # [3] Cảnh báo nguy hại
    if bin_cat in HAZARDOUS:
        warn_label.pack(fill="x", padx=6, pady=(2, 0))
    else:
        warn_label.pack_forget()

    tip_text.config(text=f"Gợi ý: {RECYCLE_TIPS.get(best_en, '—')}")

    colors = ["#2e7d32", "#66bb6a", "#a5d6a7"]
    for i, (lbl, bar_fill, pct_lbl) in enumerate(bar_rows):
        if i < len(top3):
            en, conf = top3[i]
            vi = VI_NAMES.get(en, en)
            lbl.config(text=vi[:20])
            bar_fill.place(x=0, y=0, width=int(conf * BAR_WIDTH), height=14)
            bar_fill.config(bg=colors[i])
            pct_lbl.config(text=f"{conf*100:.1f}%")
        else:
            lbl.config(text="—")
            bar_fill.place(x=0, y=0, width=0, height=14)
            pct_lbl.config(text="")

def clear_result_ui():
    result_text.config(text="Kết quả: —", fg="#2e7d32")
    bin_badge.config(text="  Thùng: —  ", bg="#546e7a")
    warn_label.pack_forget()
    tip_text.config(text="Gợi ý: —")
    for lbl, bar_fill, pct_lbl in bar_rows:
        lbl.config(text="—")
        bar_fill.place(x=0, y=0, width=0, height=14)
        pct_lbl.config(text="")

def show_pil_image(pil_img):
    global current_pil_frame
    current_pil_frame = pil_img
    max_w, max_h = display_frame.winfo_width() - 20, display_frame.winfo_height() - 20
    max_w = max(max_w, 600)
    max_h = max(max_h, 300)
    w, h = pil_img.size
    scale = min(max_w / w, max_h / h, 1.0)
    disp = pil_img.resize((int(w * scale), int(h * scale)), Image.BILINEAR)
    tk_img = ImageTk.PhotoImage(disp)
    img_label.config(image=tk_img)
    img_label.image = tk_img

# ─── [1] Stable-log helper ───────────────────────────────────────────────────
def maybe_log_stream(mode_str, top3):
    """Chỉ ghi DB khi class giữ nguyên ≥ LOG_STABLE_FRAMES frame liên tiếp."""
    threshold = conf_var.get() / 100.0
    if not top3 or top3[0][1] < threshold:
        state.stable_class = None
        state.stable_count = 0
        return

    best_en, best_conf = top3[0]
    if best_en == state.stable_class:
        state.stable_count += 1
    else:
        state.stable_class = best_en
        state.stable_count = 1
        state.logged_class = None   # class mới → cho phép log lại

    if state.stable_count >= LOG_STABLE_FRAMES and state.logged_class != best_en:
        state.logged_class = best_en
        ts       = time.strftime("%Y-%m-%d %H:%M:%S")
        class_vi = VI_NAMES.get(best_en, best_en)
        bin_cat  = BIN_MAP.get(best_en, "—")
        db_insert(ts, mode_str, best_en, class_vi, best_conf, bin_cat)

def add_log(mode, class_en, conf):
    """Log ngay (dùng cho chế độ ảnh tĩnh)."""
    threshold = conf_var.get() / 100.0
    if conf < threshold:
        return
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    db_insert(ts, mode, class_en, VI_NAMES.get(class_en, class_en),
              conf, BIN_MAP.get(class_en, "—"))

# ─── CSV export ──────────────────────────────────────────────────────────────
def export_csv():
    rows = db_fetch_all_for_export()
    if not rows:
        messagebox.showinfo("Xuất CSV", "Chưa có dữ liệu phân loại.")
        return
    path = filedialog.asksaveasfilename(
        defaultextension=".csv",
        filetypes=[("CSV files", "*.csv")],
        initialfile="classification_report.csv"
    )
    if not path:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "mode", "class_en", "class_vi", "confidence", "bin"])
        for r in rows:
            ts, mode, class_en, class_vi, conf, bin_cat = r
            writer.writerow([ts, mode, class_en, class_vi, f"{conf*100:.2f}%", bin_cat])
    messagebox.showinfo("Xuất CSV", f"Đã lưu {len(rows)} dòng vào:\n{path}")

# ─── [5] Capture frame ───────────────────────────────────────────────────────
def capture_frame():
    if current_pil_frame is None:
        messagebox.showinfo("Chụp ảnh", "Chưa có frame nào để chụp.")
        return
    path = filedialog.asksaveasfilename(
        defaultextension=".jpg",
        filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")],
        initialfile=f"capture_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
    )
    if not path:
        return
    current_pil_frame.save(path)
    messagebox.showinfo("Chụp ảnh", f"Đã lưu ảnh:\n{path}")

# ─── Popup: Lịch sử ──────────────────────────────────────────────────────────
def show_history():
    win = tk.Toplevel(root)
    win.title("Lịch sử phân loại")
    win.geometry("860x500")
    win.configure(bg="#f0f6f0")
    win.grab_set()

    cols = ("STT", "Thời gian", "Chế độ", "Loại rác", "Tin cậy", "Thùng rác")
    col_w = (45, 145, 80, 140, 80, 170)

    frame_tree = tk.Frame(win, bg="#f0f6f0")
    frame_tree.pack(fill="both", expand=True, padx=10, pady=10)

    sb = ttk.Scrollbar(frame_tree, orient="vertical")
    tree = ttk.Treeview(frame_tree, columns=cols, show="headings",
                        yscrollcommand=sb.set, selectmode="browse")
    sb.config(command=tree.yview)
    sb.pack(side="right", fill="y")
    tree.pack(side="left", fill="both", expand=True)

    for col, w in zip(cols, col_w):
        tree.heading(col, text=col)
        tree.column(col, width=w, anchor="center")

    def reload():
        for item in tree.get_children():
            tree.delete(item)
        rows = db_fetch(limit=200)
        for idx, row in enumerate(rows, 1):
            rid, ts, mode, class_vi, conf, bin_cat = row
            tree.insert("", "end", values=(
                len(rows) - idx + 1, ts, mode or "—",
                class_vi, f"{conf*100:.1f}%", bin_cat
            ))

    def clear_history():
        if messagebox.askyesno("Xóa lịch sử",
                               "Bạn có chắc muốn xóa toàn bộ lịch sử?"):
            db_clear()
            reload()

    btn_f = tk.Frame(win, bg="#f0f6f0")
    btn_f.pack(fill="x", padx=10, pady=(0, 8))
    ttk.Button(btn_f, text="Làm mới",      command=reload).pack(side="left", padx=4)
    ttk.Button(btn_f, text="Xóa lịch sử", command=clear_history).pack(side="left", padx=4)
    ttk.Button(btn_f, text="Đóng",         command=win.destroy).pack(side="right", padx=4)
    reload()

# ─── Popup: Thống kê ─────────────────────────────────────────────────────────
def show_stats():
    try:
        import matplotlib
        matplotlib.use("TkAgg")
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    except ImportError:
        messagebox.showerror("Thiếu thư viện", "pip install matplotlib")
        return

    win = tk.Toplevel(root)
    win.title("Thống kê phân loại")
    win.geometry("760x560")
    win.configure(bg="#f0f6f0")
    win.grab_set()

    filter_var = tk.StringVar(value="all")
    filter_frame = tk.Frame(win, bg="#f0f6f0")
    filter_frame.pack(fill="x", padx=14, pady=(10, 4))
    tk.Label(filter_frame, text="Khoảng thời gian:", bg="#f0f6f0",
             font=("Segoe UI", 10)).pack(side="left", padx=(0, 8))
    for txt, val in [("Hôm nay", "today"), ("7 ngày", "7d"), ("Tất cả", "all")]:
        tk.Radiobutton(filter_frame, text=txt, variable=filter_var, value=val,
                       bg="#f0f6f0", font=("Segoe UI", 10),
                       command=lambda: refresh()).pack(side="left", padx=6)

    info_var = tk.StringVar(value="")
    tk.Label(win, textvariable=info_var, bg="#f0f6f0",
             font=("Segoe UI", 10, "italic"), fg="#555").pack(anchor="w", padx=14)

    fig = Figure(figsize=(7, 4), dpi=96, facecolor="#f0f6f0")
    ax  = fig.add_subplot(111)
    canvas = FigureCanvasTkAgg(fig, master=win)
    canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=4)

    def refresh():
        val  = filter_var.get()
        days = None if val == "all" else (1 if val == "today" else 7)
        data  = db_count_by_class(days=days)
        total = db_total(days=days)
        ax.clear()
        ax.set_facecolor("#f9fbe7")
        if not data:
            ax.text(0.5, 0.5, "Chưa có dữ liệu", ha="center", va="center",
                    transform=ax.transAxes, fontsize=13, color="#888")
        else:
            labels = list(data.keys())
            counts = list(data.values())
            bars = ax.barh(labels[::-1], counts[::-1], color="#4caf50", edgecolor="#2e7d32")
            for bar, cnt in zip(bars, counts[::-1]):
                ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                        str(cnt), va="center", ha="left", fontsize=9)
            ax.set_xlabel("Số lần phân loại", fontsize=10)
            ax.set_title("Phân bố loại rác", fontsize=12, color="#2e7d32")
            fig.tight_layout()
        label_map = {"today": "Hôm nay", "7d": "7 ngày qua", "all": "Tất cả"}
        info_var.set(f"Tổng: {total} lần phân loại  ({label_map.get(val,'')})")
        canvas.draw()

    ttk.Button(win, text="Đóng", command=win.destroy).pack(pady=(4, 8))
    refresh()

# ─── Image mode ──────────────────────────────────────────────────────────────
def load_image_file():
    stop_stream()
    path = filedialog.askopenfilename(
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp")])
    if not path:
        return
    pil = Image.open(path).convert("RGB")
    show_pil_image(pil)
    top3 = predict_pil(pil)
    update_result_ui(top3)
    if top3:
        add_log("image", top3[0][0], top3[0][1])
    status_mode_var.set(f"Ảnh: {Path(path).name}")

btn_img.config(command=load_image_file)

# ─── Stream ──────────────────────────────────────────────────────────────────
def stream_loop(cap, is_video_file=False):
    state.running     = True
    state.stable_class = None
    state.stable_count = 0
    state.logged_class = None
    frame_count = 0
    mode_str = "video" if is_video_file else "webcam"

    while state.running and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        show_pil_image(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))

        if frame_count % 3 == 0:
            try:
                top3 = predict_frame(frame)
                update_result_ui(top3)
                maybe_log_stream(mode_str, top3)  # [1] stable log
            except Exception as e:
                print("Predict error:", e)

        frame_count += 1
        time.sleep(1/30 if is_video_file else 0.02)

    try:
        cap.release()
    except Exception:
        pass
    state.capture = None
    state.running = False
    root.after(0, lambda: status_mode_var.set("Đã dừng"))

def start_stream():
    if state.mode == "webcam":
        if state.running:
            return
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            messagebox.showerror("Webcam", "Không mở được webcam.")
            return
        state.capture = cap
        status_mode_var.set("Webcam đang chạy...")
        threading.Thread(target=stream_loop, args=(cap, False), daemon=True).start()

    elif state.mode == "video":
        if state.running:
            return
        path = filedialog.askopenfilename(
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")])
        if not path:
            return
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            messagebox.showerror("Video", "Không mở được file video.")
            return
        state.capture = cap
        status_mode_var.set(f"Video: {Path(path).name}")
        threading.Thread(target=stream_loop, args=(cap, True), daemon=True).start()

    elif state.mode == "image":
        load_image_file()

def stop_stream():
    state.running = False
    if state.capture is not None:
        try:
            state.capture.release()
        except Exception:
            pass
        state.capture = None
    clear_result_ui()
    status_mode_var.set("Đã dừng")

# ─── [6] Keyboard shortcuts ──────────────────────────────────────────────────
def toggle_stream(event=None):
    if state.running:
        stop_stream()
    else:
        start_stream()

root.bind("<Control-o>", lambda e: load_image_file())
root.bind("<space>",     toggle_stream)
root.bind("<Control-s>", lambda e: export_csv())
root.bind("<Control-h>", lambda e: show_history())

# ─── Startup banner ──────────────────────────────────────────────────────────
def show_banner():
    banner = Image.new("RGB", (800, 400), "#dff0d8")
    draw   = ImageDraw.Draw(banner)
    try:
        f  = ImageFont.truetype("arial.ttf", 22)
        fs = ImageFont.truetype("arial.ttf", 15)
        fx = ImageFont.truetype("arial.ttf", 13)
    except Exception:
        f = fs = fx = None
    draw.text((30, 50),  "Hệ thống phân loại rác — YOLOv8n-cls", fill="#2e7d32", font=f)
    draw.text((30, 100), "Chọn chế độ bên trái để bắt đầu:", fill="#555", font=fs)
    draw.text((30, 130), "  • Tải ảnh  — phân loại từ file ảnh",           fill="#555", font=fs)
    draw.text((30, 155), "  • Webcam   — phân loại real-time từ camera",   fill="#555", font=fs)
    draw.text((30, 180), "  • Video    — phân loại từ file video",          fill="#555", font=fs)
    draw.text((30, 220), "Phím tắt:", fill="#2e7d32", font=fs)
    draw.text((30, 245), "  Ctrl+O  Mở ảnh   |   Space  Start/Stop   |   Ctrl+S  Xuất CSV   |   Ctrl+H  Lịch sử",
              fill="#777", font=fx)
    draw.text((30, 290), f"Model : {MODEL_PATH}", fill="#999", font=fx)
    draw.text((30, 315), f"DB    : {DB_PATH}  (lịch sử tự động lưu)", fill="#999", font=fx)
    show_pil_image(banner)

# ─── Close ───────────────────────────────────────────────────────────────────
def on_closing():
    stop_stream()
    root.destroy()

root.protocol("WM_DELETE_WINDOW", on_closing)
show_banner()
update_status_clock()
status_mode_var.set("Chế độ: Tải ảnh")
root.mainloop()
