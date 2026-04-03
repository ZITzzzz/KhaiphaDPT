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

# ─── Database (SQLite) ────────────────────────────────────────────────────────
DB_PATH = "garbage_log.db"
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
                "INSERT INTO predictions (timestamp, mode, class_en, class_vi, confidence, bin_cat)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (ts, mode, class_en, class_vi, confidence, bin_cat)
            )
            conn.commit()

def db_fetch(limit=100, days=None):
    """Trả về list of tuples: (id, timestamp, mode, class_vi, confidence, bin_cat)"""
    with _db_lock:
        with sqlite3.connect(DB_PATH) as conn:
            if days is not None:
                since = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
                rows = conn.execute(
                    "SELECT id, timestamp, mode, class_vi, confidence, bin_cat"
                    " FROM predictions WHERE timestamp >= ? ORDER BY id DESC LIMIT ?",
                    (since, limit)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, timestamp, mode, class_vi, confidence, bin_cat"
                    " FROM predictions ORDER BY id DESC LIMIT ?",
                    (limit,)
                ).fetchall()
    return rows

def db_count_by_class(days=None):
    """Trả về dict {class_vi: count}"""
    with _db_lock:
        with sqlite3.connect(DB_PATH) as conn:
            if days is not None:
                since = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
                rows = conn.execute(
                    "SELECT class_vi, COUNT(*) FROM predictions"
                    " WHERE timestamp >= ? GROUP BY class_vi ORDER BY COUNT(*) DESC",
                    (since,)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT class_vi, COUNT(*) FROM predictions"
                    " GROUP BY class_vi ORDER BY COUNT(*) DESC"
                ).fetchall()
    return {r[0]: r[1] for r in rows}

def db_total(days=None):
    with _db_lock:
        with sqlite3.connect(DB_PATH) as conn:
            if days is not None:
                since = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
                result = conn.execute(
                    "SELECT COUNT(*) FROM predictions WHERE timestamp >= ?", (since,)
                ).fetchone()
            else:
                result = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()
    return result[0] if result else 0

def db_clear():
    with _db_lock:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("DELETE FROM predictions")
            conn.commit()

def db_fetch_all_for_export():
    with _db_lock:
        with sqlite3.connect(DB_PATH) as conn:
            rows = conn.execute(
                "SELECT timestamp, mode, class_en, class_vi, confidence, bin_cat"
                " FROM predictions ORDER BY id ASC"
            ).fetchall()
    return rows

# ─── Prediction ──────────────────────────────────────────────────────────────
def predict_pil(pil_img):
    """Trả về list [(class_en, conf), ...] sắp xếp theo conf giảm dần."""
    results = model.predict(pil_img, imgsz=224, verbose=False)
    probs = results[0].probs
    top_indices = probs.top5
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
        self.mode    = "image"
        self.capture = None
        self.running = False
        self.thread  = None

state = AppState()

# ─── GUI setup ───────────────────────────────────────────────────────────────
root = tk.Tk()
root.title("Garbage Classifier — YOLOv8")
root.geometry("1050x680")
root.configure(bg="#f0f6f0")

init_db()
load_model()

style = ttk.Style()
style.configure("TButton", padding=6, font=("Segoe UI", 11))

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

btn_img = ttk.Button(sidebar, text="Tải ảnh",            command=set_mode_image)
btn_cam = ttk.Button(sidebar, text="Webcam (real-time)", command=set_mode_webcam)
btn_vid = ttk.Button(sidebar, text="Video file",          command=set_mode_video)
for b in (btn_img, btn_cam, btn_vid):
    b.pack(fill="x", padx=14, pady=6)

tk.Frame(sidebar, bg="#4caf50", height=1).pack(fill="x", padx=14, pady=10)

btn_start   = ttk.Button(sidebar, text="▶ Start",    command=lambda: start_stream())
btn_stop    = ttk.Button(sidebar, text="■ Stop",     command=lambda: stop_stream())
btn_csv     = ttk.Button(sidebar, text="Xuất CSV",   command=lambda: export_csv())
btn_history = ttk.Button(sidebar, text="Lịch sử",   command=lambda: show_history())
btn_stats   = ttk.Button(sidebar, text="Thống kê",  command=lambda: show_stats())
for b in (btn_start, btn_stop, btn_csv, btn_history, btn_stats):
    b.pack(fill="x", padx=14, pady=4)

# ── Main area ──
main = tk.Frame(root, bg="#f0f6f0")
main.pack(side="left", fill="both", expand=True, padx=10, pady=12)

display_frame = tk.Frame(main, bg="#dff0d8", bd=1, relief="flat")
display_frame.pack(side="top", fill="both", expand=True)
img_label = tk.Label(display_frame, bg="#dff0d8")
img_label.pack(expand=True, padx=10, pady=10)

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
    if not top3:
        return
    best_en, best_conf = top3[0]
    best_vi = VI_NAMES.get(best_en, best_en)
    result_text.config(text=f"Kết quả: {best_vi} ({best_conf*100:.1f}%)")
    bin_text.config(text=f"Thùng: {BIN_MAP.get(best_en, '—')}")
    tip_text.config(text=f"Gợi ý: {RECYCLE_TIPS.get(best_en, '—')}")

    colors = ["#2e7d32", "#66bb6a", "#a5d6a7"]
    for i, (lbl, bar_bg, bar_fill, pct_lbl) in enumerate(bar_rows):
        if i < len(top3):
            en, conf = top3[i]
            vi = VI_NAMES.get(en, en)
            lbl.config(text=vi[:18])
            bar_fill.place(x=0, y=0, width=int(conf * BAR_WIDTH), height=14)
            pct_lbl.config(text=f"{conf*100:.1f}%")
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
    class_vi = VI_NAMES.get(class_en, class_en)
    bin_cat  = BIN_MAP.get(class_en, "—")
    db_insert(ts, mode, class_en, class_vi, conf, bin_cat)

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
    headers = ["time", "mode", "class_en", "class_vi", "confidence", "bin"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for r in rows:
            ts, mode, class_en, class_vi, conf, bin_cat = r
            writer.writerow([ts, mode, class_en, class_vi, f"{conf*100:.2f}%", bin_cat])
    messagebox.showinfo("Xuất CSV", f"Đã lưu {len(rows)} dòng vào:\n{path}")

# ─── Popup: Lịch sử ──────────────────────────────────────────────────────────
def show_history():
    win = tk.Toplevel(root)
    win.title("Lịch sử phân loại")
    win.geometry("820x480")
    win.configure(bg="#f0f6f0")
    win.grab_set()

    cols = ("STT", "Thời gian", "Chế độ", "Loại rác", "Tin cậy", "Thùng rác")
    col_w = (45, 145, 80, 130, 80, 160)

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
                len(rows) - idx + 1, ts, mode, class_vi,
                f"{conf*100:.1f}%", bin_cat
            ))

    def clear_history():
        if messagebox.askyesno("Xóa lịch sử",
                               "Bạn có chắc muốn xóa toàn bộ lịch sử phân loại?"):
            db_clear()
            reload()
            messagebox.showinfo("Xóa lịch sử", "Đã xóa toàn bộ lịch sử.")

    btn_frame = tk.Frame(win, bg="#f0f6f0")
    btn_frame.pack(fill="x", padx=10, pady=(0, 8))
    ttk.Button(btn_frame, text="Làm mới",      command=reload).pack(side="left", padx=4)
    ttk.Button(btn_frame, text="Xóa lịch sử", command=clear_history).pack(side="left", padx=4)
    ttk.Button(btn_frame, text="Đóng",         command=win.destroy).pack(side="right", padx=4)

    reload()

# ─── Popup: Thống kê ─────────────────────────────────────────────────────────
def show_stats():
    try:
        import matplotlib
        matplotlib.use("TkAgg")
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    except ImportError:
        messagebox.showerror("Thiếu thư viện",
                             "Cần cài matplotlib:\npip install matplotlib")
        return

    win = tk.Toplevel(root)
    win.title("Thống kê phân loại")
    win.geometry("760x560")
    win.configure(bg="#f0f6f0")
    win.grab_set()

    # Bộ lọc thời gian
    filter_var = tk.StringVar(value="all")
    filter_frame = tk.Frame(win, bg="#f0f6f0")
    filter_frame.pack(fill="x", padx=14, pady=(10, 4))
    tk.Label(filter_frame, text="Khoảng thời gian:", bg="#f0f6f0",
             font=("Segoe UI", 10)).pack(side="left", padx=(0, 8))
    for txt, val in [("Hôm nay", "today"), ("7 ngày", "7d"), ("Tất cả", "all")]:
        tk.Radiobutton(filter_frame, text=txt, variable=filter_var, value=val,
                       bg="#f0f6f0", font=("Segoe UI", 10),
                       command=lambda: refresh_chart()).pack(side="left", padx=6)

    # Nhãn tổng
    info_var = tk.StringVar(value="")
    tk.Label(win, textvariable=info_var, bg="#f0f6f0",
             font=("Segoe UI", 10, "italic"), fg="#555").pack(anchor="w", padx=14)

    # Canvas matplotlib
    fig = Figure(figsize=(7, 4), dpi=96, facecolor="#f0f6f0")
    ax  = fig.add_subplot(111)
    canvas = FigureCanvasTkAgg(fig, master=win)
    canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=4)

    def refresh_chart():
        val = filter_var.get()
        days = None if val == "all" else (1 if val == "today" else 7)
        data = db_count_by_class(days=days)
        total = db_total(days=days)

        ax.clear()
        ax.set_facecolor("#f9fbe7")
        if not data:
            ax.text(0.5, 0.5, "Chưa có dữ liệu",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=13, color="#888")
        else:
            labels = list(data.keys())
            counts = list(data.values())
            bars = ax.barh(labels[::-1], counts[::-1], color="#4caf50", edgecolor="#2e7d32")
            for bar, cnt in zip(bars, counts[::-1]):
                ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                        str(cnt), va="center", ha="left", fontsize=9, color="#333")
            ax.set_xlabel("Số lần phân loại", fontsize=10)
            ax.set_title("Phân bố loại rác", fontsize=12, color="#2e7d32")
            fig.tight_layout()

        label_txt = {
            "today": "Hôm nay", "7d": "7 ngày qua", "all": "Tất cả"
        }.get(val, "")
        info_var.set(f"Tổng: {total} lần phân loại ({label_txt})")
        canvas.draw()

    ttk.Button(win, text="Đóng", command=win.destroy).pack(pady=(4, 8))
    refresh_chart()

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

        if frame_count % 3 == 0:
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
    draw.text((30, 310), "DB: garbage_log.db (lịch sử tự động lưu)", fill="#888888", font=f_small)
    show_pil_image(banner)

# ─── Close ───────────────────────────────────────────────────────────────────
def on_closing():
    stop_stream()
    root.destroy()

root.protocol("WM_DELETE_WINDOW", on_closing)
show_banner()
root.mainloop()
