"""
Garbage Classifier — Desktop App (YOLOv8n-cls)
Yêu cầu: pip install ultralytics pillow opencv-python
Model: runs/classify/garbage_yolo/weights/best.pt
"""
import os
import sys
import csv
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk, ImageDraw, ImageFont

# ─── Load model ──────────────────────────────────────────────────────────────
MODEL_PATH = "runs/classify/runs/classify/garbage_yolo/weights/best.pt"

def load_model():
    global model, MODEL_CLASSES
    try:
        from ultralytics import YOLO
        model = YOLO(MODEL_PATH)
        MODEL_CLASSES = model.names
    except Exception as e:
        messagebox.showerror("Lỗi", f"Không load được model:\n{MODEL_PATH}\n\n{e}")
        sys.exit(1)

model = None
MODEL_CLASSES = {}

# ─── Mapping lớp tiếng Anh → tiếng Việt ─────────────────────────────────────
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

LOG_FILE = "classification_log.csv"

# ─── Prediction ──────────────────────────────────────────────────────────────
def predict_pil(pil_img):
    """Trả về list [(class_en, conf), ...] sắp xếp theo conf giảm dần."""
    results = model.predict(pil_img, imgsz=224, verbose=False)
    probs = results[0].probs
    top_indices = probs.top5          # list 5 index
    top_confs   = probs.top5conf.tolist()
    top3 = [(MODEL_CLASSES[top_indices[i]], float(top_confs[i])) for i in range(3)]
    return top3

def predict_frame(frame_bgr):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(frame_rgb)
    return predict_pil(pil)

# ─── App state ───────────────────────────────────────────────────────────────
class AppState:
    def __init__(self):
        self.mode    = "image"   # image | webcam | video
        self.capture = None
        self.running = False
        self.thread  = None

state = AppState()
log_entries = []   # list of dicts cho CSV export

# ─── GUI setup ───────────────────────────────────────────────────────────────
root = tk.Tk()
root.title("Garbage Classifier — YOLOv8")
root.geometry("1050x680")
root.configure(bg="#f0f6f0")

load_model()

style = ttk.Style()
style.configure("TButton", padding=6, font=("Segoe UI", 11))
style.configure("Green.TButton", padding=6, font=("Segoe UI", 11))

# ── Sidebar ──
sidebar = tk.Frame(root, bg="#2e7d32", width=210)
sidebar.pack(side="left", fill="y", padx=8, pady=12)
sidebar.pack_propagate(False)

tk.Label(sidebar, text="THAO TÁC", bg="#2e7d32", fg="white",
         font=("Helvetica", 15, "bold")).pack(pady=(12, 20))

def set_mode_image():
    stop_stream()
    state.mode = "image"

def set_mode_webcam():
    stop_stream()
    state.mode = "webcam"

def set_mode_video():
    stop_stream()
    state.mode = "video"

btn_img = ttk.Button(sidebar, text="Tải ảnh",           command=set_mode_image)
btn_cam = ttk.Button(sidebar, text="Webcam (real-time)", command=set_mode_webcam)
btn_vid = ttk.Button(sidebar, text="Video file",         command=set_mode_video)
for b in (btn_img, btn_cam, btn_vid):
    b.pack(fill="x", padx=14, pady=6)

tk.Frame(sidebar, bg="#4caf50", height=1).pack(fill="x", padx=14, pady=10)

btn_start = ttk.Button(sidebar, text="▶ Start", command=lambda: start_stream())
btn_stop  = ttk.Button(sidebar, text="■ Stop",  command=lambda: stop_stream())
btn_csv   = ttk.Button(sidebar, text="Xuất CSV", command=lambda: export_csv())
for b in (btn_start, btn_stop, btn_csv):
    b.pack(fill="x", padx=14, pady=4)

# ── Main area ──
main = tk.Frame(root, bg="#f0f6f0")
main.pack(side="left", fill="both", expand=True, padx=10, pady=12)

# Display canvas
display_frame = tk.Frame(main, bg="#dff0d8", bd=1, relief="flat")
display_frame.pack(side="top", fill="both", expand=True)
img_label = tk.Label(display_frame, bg="#dff0d8")
img_label.pack(expand=True, padx=10, pady=10)

# Result panel
result_panel = tk.Frame(main, bg="#f0f6f0")
result_panel.pack(side="bottom", fill="x", pady=4)

result_text = tk.Label(result_panel, text="Kết quả: —",
                       font=("Arial", 14, "bold"), bg="#f0f6f0", anchor="w")
result_text.pack(fill="x", padx=10, pady=(6, 0))

bin_text = tk.Label(result_panel, text="Thùng: —",
                    font=("Arial", 12), bg="#f0f6f0", anchor="w")
bin_text.pack(fill="x", padx=10)

tip_text = tk.Label(result_panel, text="Gợi ý: —",
                    font=("Arial", 11), bg="#f0f6f0", anchor="w",
                    wraplength=750, justify="left")
tip_text.pack(fill="x", padx=10, pady=(0, 6))

# ── Top-3 confidence bars ──
top3_frame = tk.LabelFrame(main, text=" Top 3 dự đoán ",
                            bg="#f0f6f0", font=("Arial", 10, "bold"),
                            fg="#2e7d32")
top3_frame.pack(fill="x", padx=10, pady=(0, 6))

bar_rows = []
for i in range(3):
    row = tk.Frame(top3_frame, bg="#f0f6f0")
    row.pack(fill="x", padx=8, pady=3)
    lbl = tk.Label(row, text="—", width=18, anchor="w",
                   font=("Consolas", 10), bg="#f0f6f0")
    lbl.pack(side="left")
    bar_bg = tk.Frame(row, bg="#e0e0e0", width=300, height=14)
    bar_bg.pack(side="left", padx=6)
    bar_bg.pack_propagate(False)
    bar_fill = tk.Frame(bar_bg, bg="#66bb6a", height=14)
    bar_fill.place(x=0, y=0, width=0, height=14)
    pct_lbl = tk.Label(row, text="0.0%", width=7, anchor="e",
                       font=("Consolas", 10), bg="#f0f6f0")
    pct_lbl.pack(side="left")
    bar_rows.append((lbl, bar_bg, bar_fill, pct_lbl))

BAR_WIDTH = 300

# ─── UI helpers ──────────────────────────────────────────────────────────────
def update_result_ui(top3):
    """top3: list of (class_en, conf)"""
    if not top3:
        return
    best_en, best_conf = top3[0]
    best_vi = VI_NAMES.get(best_en, best_en)
    result_text.config(text=f"Kết quả: {best_vi} ({best_conf*100:.1f}%)")
    bin_text.config(text=f"Thùng: {BIN_MAP.get(best_en, '—')}")
    tip_text.config(text=f"Gợi ý: {RECYCLE_TIPS.get(best_en, '—')}")

    for i, (lbl, bar_bg, bar_fill, pct_lbl) in enumerate(bar_rows):
        if i < len(top3):
            en, conf = top3[i]
            vi = VI_NAMES.get(en, en)
            lbl.config(text=vi[:18])
            fill_w = int(conf * BAR_WIDTH)
            bar_fill.place(x=0, y=0, width=fill_w, height=14)
            pct_lbl.config(text=f"{conf*100:.1f}%")
            # màu bar theo rank
            colors = ["#2e7d32", "#66bb6a", "#a5d6a7"]
            bar_fill.config(bg=colors[i])
        else:
            lbl.config(text="—")
            bar_fill.place(x=0, y=0, width=0, height=14)
            pct_lbl.config(text="")

def clear_result_ui():
    result_text.config(text="Kết quả: —")
    bin_text.config(text="Thùng: —")
    tip_text.config(text="Gợi ý: —")
    for lbl, bar_bg, bar_fill, pct_lbl in bar_rows:
        lbl.config(text="—")
        bar_fill.place(x=0, y=0, width=0, height=14)
        pct_lbl.config(text="")

def show_pil_image(pil_img):
    max_w, max_h = 720, 380
    w, h = pil_img.size
    scale = min(max_w / w, max_h / h, 1.0)
    pil_img = pil_img.resize((int(w * scale), int(h * scale)))
    tk_img = ImageTk.PhotoImage(pil_img)
    img_label.config(image=tk_img)
    img_label.image = tk_img

def add_log(mode, class_en, conf):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    log_entries.append({
        "time": ts,
        "mode": mode,
        "class_en": class_en,
        "class_vi": VI_NAMES.get(class_en, class_en),
        "confidence": f"{conf*100:.2f}%",
        "bin": BIN_MAP.get(class_en, "—"),
    })

def export_csv():
    if not log_entries:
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
        writer = csv.DictWriter(f, fieldnames=log_entries[0].keys())
        writer.writeheader()
        writer.writerows(log_entries)
    messagebox.showinfo("Xuất CSV", f"Đã lưu {len(log_entries)} dòng vào:\n{path}")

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

btn_img.config(command=load_image_file)

# ─── Stream (webcam / video) ──────────────────────────────────────────────────
def stream_loop(cap, is_video_file=False):
    state.running = True
    frame_count = 0
    while state.running and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        show_pil_image(Image.fromarray(frame_rgb))

        if frame_count % 3 == 0:   # predict mỗi 3 frame để tiết kiệm CPU
            try:
                top3 = predict_frame(frame)
                update_result_ui(top3)
                if top3:
                    mode_str = "video" if is_video_file else "webcam"
                    add_log(mode_str, top3[0][0], top3[0][1])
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

def start_stream():
    if state.mode == "webcam":
        if state.running:
            return
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            messagebox.showerror("Webcam", "Không mở được webcam.")
            return
        state.capture = cap
        t = threading.Thread(target=stream_loop, args=(cap, False), daemon=True)
        state.thread = t
        t.start()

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
        t = threading.Thread(target=stream_loop, args=(cap, True), daemon=True)
        state.thread = t
        t.start()

    elif state.mode == "image":
        load_image_file()

def stop_stream():
    state.running = False
    if state.thread is not None:
        state.thread.join(timeout=1.0)
        state.thread = None
    if state.capture is not None:
        try:
            state.capture.release()
        except Exception:
            pass
        state.capture = None
    clear_result_ui()

# ─── Startup banner ──────────────────────────────────────────────────────────
def show_banner():
    banner = Image.new("RGB", (720, 380), "#dff0d8")
    draw = ImageDraw.Draw(banner)
    try:
        f = ImageFont.truetype("arial.ttf", 22)
        f_small = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        f = f_small = None
    draw.text((30, 60),  "Garbage Classifier — YOLOv8n-cls", fill="#2e7d32", font=f)
    draw.text((30, 110), "Chọn chế độ bên trái:", fill="#555555", font=f_small)
    draw.text((30, 140), "  • Tải ảnh  — chọn file ảnh để phân loại", fill="#555555", font=f_small)
    draw.text((30, 165), "  • Webcam   — phân loại real-time từ camera", fill="#555555", font=f_small)
    draw.text((30, 190), "  • Video    — phân loại từ file video", fill="#555555", font=f_small)
    draw.text((30, 230), "Nhấn [Start] để bắt đầu webcam/video", fill="#2e7d32", font=f_small)
    draw.text((30, 270), f"Model: {MODEL_PATH}", fill="#888888", font=f_small)
    show_pil_image(banner)

# ─── Close ───────────────────────────────────────────────────────────────────
def on_closing():
    stop_stream()
    root.destroy()

root.protocol("WM_DELETE_WINDOW", on_closing)
show_banner()
root.mainloop()
