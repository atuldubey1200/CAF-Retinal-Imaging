# -*- coding: utf-8 -*-
"""
Created on Wed Nov 19 11:31:01 2025

@author: Atul Kumar Dubey, Ph.D.
@position: Beckman Postdoctoral Fellow
@affiliation: University of California, Irvine (UCI)
@uci_email: atulkumd@hs.uci.edu
@gmail: atuldubey413@gmail.com
"""

# -*- coding: utf-8 -*-
"""
SLO + FLUO Live TXT->PNG + Live Registration (ECC) + Live Summaries +
Pop-out Normalized Mean Plot + Live Displacement (x - x0) + Live Alpha (FLUO-only) +
Live Sigma (from displacement) + Live f(M) plot + Live g(M) plot (from MeanSLO_norm) + CSVs
+ Live AOS Window with CAF_optical and CAF_stable (AOS from ring area %)
+ Live AOS Prediction from CAF_stable with:
    - CAF_optical & CAF_stable on left Y axis
    - AOS_predicted (right Y axis, 0–1)
    - Live AOS_predicted in prediction table
    - Average AOS_predicted in info box under the image
    - Live AOS (from ring area) saved to AOS_live.csv (AOS_live + AOS_predicted)
+ Integrated Subject Position Calculator (Lmax • L2 • PD) driven by
  live AOS_exp (ring) and AOS_pred (CAF_stable)
+ NEW:
    - Small L2 plot under eye ring image (L2(+) and L2(−) vs frame)
    - L2_live.csv with columns:
      frame, L1_cm, L1_prime_cm, Lmax_cm, Lmax_prime_cm,
      L2_plus_cm, L2_plus_prime_cm, L2_minus_cm, L2_minus_prime_cm
+ NEW:
    - AOS_live & AOS_predicted vs Frame plot on the RIGHT of the ring image
      (full height, single Y axis 0–1)

Version: v4.6.6 + AOS vs Frame (side-by-side)
"""

import os
import re
import csv
import math
import time
import threading
from collections import deque
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinter import font as tkfont

import numpy as np
import cv2
from PIL import Image, ImageTk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.patches import Circle

try:
    # Optional Kinesis LP controller; provide this module on your system
    from kinesis_lp_controller import KinesisLPController
except Exception:
    KinesisLPController = None


APP_TITLE = "SLO+FLUO Live Convert+Align+Summaries (v4.6.18 + R2LP LP_best fail-safe + BLOCK-CAF AutoLP (non-overlapping N registered) + CAF-only moves)"
DEFAULT_POLL_MS = 700
SAVE_ALL_DEFAULT = True
SUM_INTERVAL_DEFAULT = 10
SAVE_16BIT_DEFAULT = True
PLOT_UPDATE_DEFAULT = 1

# ===== R2LP fail-safe timings (seconds) =====
# After sweep stop: wait so any queued/in-flight stage move cannot override LP_best.
R2LP_REST_AFTER_STOP_S = 10
# After reaching LP_best: wait for mechanical settling.
R2LP_REST_AFTER_LP_BEST_S = 5
# Enforcement window: total time reserved for a single check (and at most one correction).
R2LP_ENFORCE_WINDOW_S = 5
# LP_best enforcement tolerance (mm)
LP_BEST_TOL_MM = 0.5
# If LP at brightest frame and previous LP are within this distance, choose previous LP.
LP_PREV_RULE_MM = 2.0


def ensure_dir(d: str) -> None:
    os.makedirs(d, exist_ok=True)


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def to_uint16(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    mn = float(np.min(x))
    mx = float(np.max(x))
    if (mx - mn) < 1e-12:
        return np.zeros_like(x, dtype=np.uint16)
    y = (x - mn) / (mx - mn)
    return (y * 65535.0).astype(np.uint16)


def min_max_normalize(a, clip_low=None, clip_high=None, invert=False):
    a = np.asarray(a, dtype=np.float64)
    if clip_low is not None or clip_high is not None:
        lo = np.percentile(a, clip_low if clip_low is not None else 0.0)
        hi = np.percentile(a, clip_high if clip_high is not None else 100.0)
        if hi <= lo:
            lo, hi = float(np.min(a)), float(np.max(a))
        a = np.clip(a, lo, hi)
    amin, amax = float(np.min(a)), float(np.max(a))
    if amax == amin:
        return np.zeros_like(a, dtype=np.uint8)
    out = (255.0 * (a - amin) / (amax - amin))
    if invert:
        out = 255.0 - out
    return np.clip(out, 0, 255).astype(np.uint8)


def robust_loadtxt(path, max_retries=3, sleep_s=0.05):
    last = None
    data = None
    for _ in range(max_retries):
        try:
            data = np.loadtxt(path)
            last = None
            break
        except Exception as e:
            last = e
            time.sleep(sleep_s)
    if last is not None:
        raise ValueError(f"Could not read {os.path.basename(path)}: {last}")
    if data.ndim == 2:
        return data
    if data.ndim == 1:
        n = data.size
        h = int(np.sqrt(n))
        w = int(np.ceil(n / max(1, h)))
        return data.reshape((h, w))
    raise ValueError("Unsupported array dimension")


def imread_gray(p):
    img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"Failed to read image: {p}")
    return img


def clahe_enhance(img, clip=2.0, tiles=(8, 8)):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles).apply(img)


def normalize01(x):
    x = x.astype(np.float32)
    m = float(x.min())
    M = float(x.max())
    if (M - m) < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return (x - m) / (M - m)


def estimate_transform_ecc_affine(ref, img, max_iters=300, eps=1e-7):
    ref, img = normalize01(ref), normalize01(img)
    M = np.eye(2, 3, dtype=np.float32)
    try:
        cc, M = cv2.findTransformECC(
            ref,
            img,
            M,
            cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iters, eps),
            None,
            5,
        )
        return M, float(cc)
    except cv2.error:
        return None, 0.0


def normalized_cross_correlation(a, b):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    am, bm = a.mean(), b.mean()
    an = a - am
    bn = b - bm
    denom = np.sqrt(np.sum(an * an) * np.sum(bn * bn)) + 1e-8
    return float(np.sum(an * bn) / denom)


def warp_affine(img, M, shape):
    h, w = shape
    return cv2.warpAffine(
        img,
        M,
        (w, h),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT,
    )


class LiveMeanWindow(tk.Toplevel):
    def __init__(self, master):
        super().__init__(master)
        self.title(
            "Live Window: Means (normalized) + Displacement + Alpha (FLUO) + Sigma + f(M) + g(M)"
        )
        self.geometry("1250x900")
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._closed = False

        container = ttk.Frame(self)
        container.pack(fill=tk.BOTH, expand=True)
        left = ttk.Frame(container)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        right = ttk.LabelFrame(container, text="Live Metrics")
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=8, pady=8)

        # MeanSLO
        frame_slo = ttk.LabelFrame(left, text="MeanSLO (normalized 0-1)")
        frame_slo.pack(fill=tk.BOTH, expand=True, padx=8, pady=(8, 4))
        self.fig_slo = Figure(figsize=(8, 3), dpi=100)
        self.ax_slo = self.fig_slo.add_subplot(111)
        self.ax_slo.set_xlabel("Frame Number (1-N)")
        self.ax_slo.set_ylabel("MeanSLO norm")
        self.ax_slo.set_ylim(0, 1.05)
        self.ax_slo.grid(True, linestyle=":", linewidth=0.5)
        (self.line_slo,) = self.ax_slo.plot([], [])
        self.canvas_slo = FigureCanvasTkAgg(self.fig_slo, master=frame_slo)
        self.canvas_slo.draw()
        self.canvas_slo.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(self.canvas_slo, frame_slo, pack_toolbar=False).pack(
            fill=tk.X
        )

        # MeanFLUO
        frame_fluo = ttk.LabelFrame(left, text="MeanFLUO (normalized 0-1)")
        frame_fluo.pack(fill=tk.BOTH, expand=True, padx=8, pady=(4, 4))
        self.fig_fluo = Figure(figsize=(8, 3), dpi=100)
        self.ax_fluo = self.fig_fluo.add_subplot(111)
        self.ax_fluo.set_xlabel("Frame Number (1-N)")
        self.ax_fluo.set_ylabel("MeanFLUO norm")
        self.ax_fluo.set_ylim(0, 1.05)
        self.ax_fluo.grid(True, linestyle=":", linewidth=0.5)
        (self.line_fluo,) = self.ax_fluo.plot([], [])
        self.canvas_fluo = FigureCanvasTkAgg(self.fig_fluo, master=frame_fluo)
        self.canvas_fluo.draw()
        self.canvas_fluo.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(self.canvas_fluo, frame_fluo, pack_toolbar=False).pack(
            fill=tk.X
        )

        # Displacement
        frame_disp = ttk.LabelFrame(
            left, text="Displacement (x - x0) from aligned SLO"
        )
        frame_disp.pack(fill=tk.BOTH, expand=True, padx=8, pady=(4, 8))
        self.fig_disp = Figure(figsize=(8, 3), dpi=100)
        self.ax_disp = self.fig_disp.add_subplot(111)
        self.ax_disp.set_xlabel("Frame Number (1-N)")
        self.ax_disp.set_ylabel("x - x0 [px]")
        self.ax_disp.grid(True, linestyle=":", linewidth=0.5)
        (self.line_disp,) = self.ax_disp.plot([], [])
        self.canvas_disp = FigureCanvasTkAgg(self.fig_disp, master=frame_disp)
        self.canvas_disp.draw()
        self.canvas_disp.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(self.canvas_disp, frame_disp, pack_toolbar=False).pack(
            fill=tk.X
        )

        # Alpha
        self.alpha_fluo_img_var = tk.StringVar(value="-")
        self.alpha_fluo_csv_var = tk.StringVar(value="-")
        ttk.Label(
            right, text="Alpha (FLUO only)", font=("Times New Roman", 11, "bold")
        ).pack(anchor="w", padx=8, pady=(6, 4))
        grid_alpha = ttk.Frame(right)
        grid_alpha.pack(padx=8, pady=4, fill=tk.Y)
        ttk.Label(grid_alpha, text="• From FLUO image (spatial):").grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=2
        )
        ttk.Label(
            grid_alpha, textvariable=self.alpha_fluo_img_var, width=12
        ).grid(row=0, column=1, sticky="e", pady=2)
        ttk.Label(grid_alpha, text="• From MeanFLUO (CSV):").grid(
            row=1, column=0, sticky="w", padx=(0, 8), pady=2
        )
        ttk.Label(
            grid_alpha, textvariable=self.alpha_fluo_csv_var, width=12
        ).grid(row=1, column=1, sticky="e", pady=2)

        # Sigma
        ttk.Label(
            right, text="Sigma (from displacement)", font=("Times New Roman", 11, "bold")
        ).pack(anchor="w", padx=8, pady=(10, 4))
        grid_sigma = ttk.Frame(right)
        grid_sigma.pack(padx=8, pady=4, fill=tk.Y)
        self.sigma_mean_abs_var = tk.StringVar(value="-")
        self.sigma_std_var = tk.StringVar(value="-")
        ttk.Label(grid_sigma, text="• Sigma (mean abs):").grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=2
        )
        ttk.Label(
            grid_sigma, textvariable=self.sigma_mean_abs_var, width=12
        ).grid(row=0, column=1, sticky="e", pady=2)
        ttk.Label(grid_sigma, text="• Sigma (std):").grid(
            row=1, column=0, sticky="w", padx=(0, 8), pady=2
        )
        ttk.Label(
            grid_sigma, textvariable=self.sigma_std_var, width=12
        ).grid(row=1, column=1, sticky="e", pady=2)

        # f(M)
        frame_fm = ttk.LabelFrame(right, text="f(M) (live)")
        frame_fm.pack(padx=8, pady=(10, 8), fill=tk.BOTH, expand=True)
        self.fig_fm = Figure(figsize=(4.0, 3.2), dpi=100)
        self.ax_fm = self.fig_fm.add_subplot(111)
        self.ax_fm.set_xlabel("Frame Number (1-N)")
        self.ax_fm.set_ylabel("f(M)")
        self.ax_fm.grid(True, linestyle=":", linewidth=0.5)
        (self.line_fm,) = self.ax_fm.plot([], [])
        self.canvas_fm = FigureCanvasTkAgg(self.fig_fm, master=frame_fm)
        self.canvas_fm.draw()
        self.canvas_fm.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # g(M)
        frame_gm = ttk.LabelFrame(right, text="g(M) (live)")
        frame_gm.pack(padx=8, pady=(8, 10), fill=tk.BOTH, expand=True)
        self.fig_gm = Figure(figsize=(4.0, 3.2), dpi=100)
        self.ax_gm = self.fig_gm.add_subplot(111)
        self.ax_gm.set_xlabel("Frame Number (1-N)")
        self.ax_gm.set_ylabel("g(M)")
        self.ax_gm.grid(True, linestyle=":", linewidth=0.5)
        (self.line_gm,) = self.ax_gm.plot([], [])
        self.canvas_gm = FigureCanvasTkAgg(self.fig_gm, master=frame_gm)
        self.canvas_gm.draw()
        self.canvas_gm.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _on_close(self):
        self._closed = True
        self.destroy()

    def is_closed(self):
        return self._closed

    def update_series(
        self,
        frames,
        ms,
        mf,
        df,
        dv,
        alpha_img,
        alpha_csv,
        sigma_mean_abs,
        sigma_std,
        fm_frames,
        fm_values,
        gm_frames,
        gm_values,
    ):
        if frames:
            smax = max(ms) if ms else 1.0
            fmax = max(mf) if mf else 1.0
            sn = [(v / smax) if smax else 0.0 for v in ms]
            fn = [(v / fmax) if fmax else 0.0 for v in mf]
            self.line_slo.set_data(frames, sn)
            self.ax_slo.set_xlim(frames[0], frames[-1])
            self.ax_slo.set_ylim(0, 1.05)
            self.canvas_slo.draw_idle()

            self.line_fluo.set_data(frames, fn)
            self.ax_fluo.set_xlim(frames[0], frames[-1])
            self.ax_fluo.set_ylim(0, 1.05)
            self.canvas_fluo.draw_idle()

        if df and dv:
            self.line_disp.set_data(df, dv)
            self.ax_disp.set_xlim(df[0], df[-1])
            ymin, ymax = min(dv), max(dv)
            if ymax == ymin:
                ymin -= 1.0
                ymax += 1.0
            pad = 0.05 * (ymax - ymin)
            self.ax_disp.set_ylim(ymin - pad, ymax + pad)
            self.canvas_disp.draw_idle()

        try:
            self.alpha_fluo_img_var.set(
                f"{alpha_img:.4f}"
                if (alpha_img is not None and np.isfinite(alpha_img))
                else "-"
            )
            self.alpha_fluo_csv_var.set(
                f"{alpha_csv:.4f}"
                if (alpha_csv is not None and np.isfinite(alpha_csv))
                else "-"
            )
            self.sigma_mean_abs_var.set(
                f"{sigma_mean_abs:.4f}"
                if (sigma_mean_abs is not None and np.isfinite(sigma_mean_abs))
                else "-"
            )
            self.sigma_std_var.set(
                f"{sigma_std:.4f}"
                if (sigma_std is not None and np.isfinite(sigma_std))
                else "-"
            )
        except Exception:
            pass

        if fm_frames and fm_values:
            self.line_fm.set_data(fm_frames, fm_values)
            self.ax_fm.set_xlim(fm_frames[0], fm_frames[-1])
            ymin, ymax = min(fm_values), max(fm_values)
            if ymax == ymin:
                ymin -= 0.02
                ymax += 0.02
            pad = 0.05 * (ymax - ymin)
            self.ax_fm.set_ylim(ymin - pad, ymax + pad)
            self.canvas_fm.draw_idle()

        if gm_frames and gm_values:
            self.line_gm.set_data(gm_frames, gm_values)
            self.ax_gm.set_xlim(gm_frames[0], gm_frames[-1])
            ymin_g, ymax_g = min(gm_values), max(gm_values)
            if ymax_g == ymin_g:
                ymin_g -= 0.02
                ymax_g += 0.02
            padg = 0.05 * (ymax_g - ymin_g)
            self.ax_gm.set_ylim(ymin_g - padg, ymax_g + padg)
            self.canvas_gm.draw_idle()


class LiveAOSWindow(tk.Toplevel):
    """
    Live AOS window driven by FLUO_mean.png + CAF plots.

    - AOS from ring area (fit-to-image)
    - CAF_optical & CAF_stable vs frame
    - AOS_predicted vs frame (right Y in CAF plot, and own plot vs frame)
    - Subject Position calculator (L1/Lmax/L2/PD) using AOS_exp (ring) and AOS_pred
    - L2(+) and L2(−) vs frame plot
    - AOS_live & AOS_predicted vs Frame plot to the right of the ring image
    """

    def __init__(self, master):
        super().__init__(master)
        self.title("Live AOS + CAF + L2(±) + AOS vs Frame")
        self.geometry("1200x900")
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._closed = False

        self.frames = []
        self.result_aos = None
        self.result_intensity = None

        # CAF time series
        self.caf_frames = []
        self.caf_optical_vals = []
        self.caf_stable_vals = []

        # Live AOS (0-1) from ring area
        self.live_aos = 0.0

        # AOS vs frame (for live)
        self.aos_live_frames = []
        self.aos_live_values = []

        # Prediction time series (shared with CAF & AOS vs frame)
        self.pred_frames = []
        self.pred_aos_vals = []
        self.aos_predicted_live = None
        self.avg_aos_pred_live = None

        # L2 tracking (for plot & CSV)
        self.l2_frames = []
        self.l2_plus_values = []
        self.l2_minus_values = []
        self.l2_csv = None  # will be set by LiveApp.start

        root = ttk.Frame(self, padding=8)
        root.pack(fill=tk.BOTH, expand=True)

        # Top controls
        ctrl = ttk.Frame(root)
        ctrl.pack(fill=tk.X, pady=(0, 4))

        self.use_left_only = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            ctrl,
            text="Use left half on",
            variable=self.use_left_only
        ).pack(side=tk.LEFT, padx=(0, 12))

        ttk.Label(ctrl, text="AOS mode: x*y").pack(side=tk.LEFT, padx=(0, 12))
        ttk.Label(ctrl, text="Area threshold (>t):").pack(side=tk.LEFT, padx=(0, 4))
        self.thresh_val = tk.IntVar(value=1)
        tk.Spinbox(
            ctrl, from_=0, to=255, textvariable=self.thresh_val, width=4
        ).pack(side=tk.LEFT)

        ttk.Label(ctrl, text="Ring source: Auto (Fit-to-image)").pack(
            side=tk.LEFT, padx=(12, 12)
        )

        # Prediction range
        ttk.Label(ctrl, text="AOS_min(pred):").pack(side=tk.LEFT, padx=(12, 4))
        self.aos_min_var = tk.StringVar(value="0.1")
        tk.Entry(ctrl, textvariable=self.aos_min_var, width=5).pack(side=tk.LEFT)

        ttk.Label(ctrl, text="AOS_max(pred):").pack(side=tk.LEFT, padx=(6, 4))
        self.aos_max_var = tk.StringVar(value="1.0")
        tk.Entry(ctrl, textvariable=self.aos_max_var, width=5).pack(side=tk.LEFT)

        # PD, LP, d on top bar
        ttk.Label(ctrl, text="PD:").pack(side=tk.LEFT, padx=(12, 4))
        self.var_PD_meas = tk.StringVar(value="5.75")
        tk.Entry(ctrl, textvariable=self.var_PD_meas, width=5).pack(side=tk.LEFT)

        ttk.Label(ctrl, text="LP (cm):").pack(side=tk.LEFT, padx=(8, 4))
        self.var_LP = tk.StringVar(value="0.00")
        tk.Entry(ctrl, textvariable=self.var_LP, width=5).pack(side=tk.LEFT)

        ttk.Label(ctrl, text="d (cm):").pack(side=tk.LEFT, padx=(8, 4))
        self.var_d = tk.StringVar(value="3.60")
        tk.Entry(ctrl, textvariable=self.var_d, width=5).pack(side=tk.LEFT)

        # Live L1 display
        ttk.Label(ctrl, text="L1:").pack(side=tk.LEFT, padx=(8, 4))
        self.var_L1_top = tk.StringVar(value="--")
        ttk.Label(ctrl, textvariable=self.var_L1_top, width=8, foreground="blue").pack(side=tk.LEFT)

        # AOS used in CAF (editable)
        ttk.Label(ctrl, text="AOS (0-1) for CAF:").pack(side=tk.LEFT, padx=(12, 4))
        self.aos_var = tk.StringVar(value="0.0")
        tk.Entry(ctrl, textvariable=self.aos_var, width=6).pack(side=tk.LEFT)

        # Main split
        main = ttk.Frame(root)
        main.pack(fill=tk.BOTH, expand=True)

        # Left: ring + AOS vs frame + L2 plot
        left = ttk.LabelFrame(main, text="FLUO Mean + AOS Ring + AOS vs Frame")
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

        # Top split: ring (left) and AOS vs frame (right)
        top_left = ttk.Frame(left)
        top_left.pack(fill=tk.BOTH, expand=True)

        # Ring image on the LEFT
        ring_frame = ttk.Frame(top_left)
        ring_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.fig_img = Figure(figsize=(4.2, 4.2), dpi=100)
        self.ax_img = self.fig_img.add_subplot(111)
        self.ax_img.set_axis_off()
        self.canvas_img = FigureCanvasTkAgg(self.fig_img, master=ring_frame)
        self.canvas_img.draw()
        self.canvas_img.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # AOS vs Frame on the RIGHT (full height)
        aos_frame_panel = ttk.LabelFrame(top_left, text="AOS_live & AOS_predicted vs Frame")
        aos_frame_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(4, 0))

        self.fig_aos_frames = Figure(figsize=(3.8, 4.2), dpi=100)
        self.ax_aos_frames = self.fig_aos_frames.add_subplot(111)
        self.ax_aos_frames.set_xlabel("Frame")
        self.ax_aos_frames.set_ylabel("AOS (0–1)")
        self.ax_aos_frames.set_ylim(0.0, 1.0)
        self.ax_aos_frames.grid(True, alpha=0.4)
        (self.line_aos_live_plot,) = self.ax_aos_frames.plot([], [], label="AOS_live")
        (self.line_aos_pred_plot,) = self.ax_aos_frames.plot(
            [], [], linestyle="--", label="AOS_predicted"
        )
        self.ax_aos_frames.legend(loc="best", fontsize=7)
        self.canvas_aos_frames = FigureCanvasTkAgg(self.fig_aos_frames, master=aos_frame_panel)
        self.canvas_aos_frames.draw()
        self.canvas_aos_frames.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # L2 plot under the top split (smaller) + LP Suggestion on the right
        frame_l2 = ttk.LabelFrame(left, text="L2(+) and L2(−) vs Frame + LP Suggestion")
        frame_l2.pack(fill=tk.X, expand=False, padx=4, pady=4)

        l2_inner = ttk.Frame(frame_l2)
        l2_inner.pack(fill=tk.X, expand=False, padx=4, pady=4)

        # LEFT: L2 plot (smaller figure)
        l2_plot_frame = ttk.Frame(l2_inner)
        l2_plot_frame.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        self.fig_l2 = Figure(figsize=(3.4, 1.4), dpi=100)
        self.ax_l2 = self.fig_l2.add_subplot(111)
        self.ax_l2.set_xlabel("Frame")
        self.ax_l2.set_ylabel("L2 (cm)")
        self.ax_l2.grid(True, linestyle=":", alpha=0.5)
        (self.line_l2_plus,) = self.ax_l2.plot([], [], label="L2(+)")
        (self.line_l2_minus,) = self.ax_l2.plot([], [], label="L2(-)")
        self.ax_l2.legend(loc="best", fontsize=7)

        self.canvas_l2 = FigureCanvasTkAgg(self.fig_l2, master=l2_plot_frame)
        self.canvas_l2.draw()
        self.canvas_l2.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # RIGHT: wider LP Suggestion Box (based on L2 − L1)
        lp_sugg_frame = ttk.LabelFrame(l2_inner, text="LP Suggestion (from L2 − L1)")
        lp_sugg_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.lp_sugg_label = ttk.Label(
            lp_sugg_frame,
            foreground="purple",
            wraplength=340,   # wider text area
            justify="left",
        )
        self.lp_sugg_label.pack(anchor="nw", padx=6, pady=4)

        # Right: Intensity vs AOS + CAF + AOS_pred
        right = ttk.Frame(main)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(8, 0))

        # Top right: Intensity vs AOS
        right_top = ttk.LabelFrame(right, text="Intensity vs AOS (pixels)")
        right_top.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.fig_aos = Figure(figsize=(5, 3.2), dpi=100)
        self.ax_aos = self.fig_aos.add_subplot(111)
        self.ax_aos.set_xlabel("AOS (pixels)")
        self.ax_aos.set_ylabel("Intensity (a.u.)")
        self.ax_aos.grid(True, alpha=0.4)
        (self.line_aos,) = self.ax_aos.plot([], [])
        self.canvas_aos = FigureCanvasTkAgg(self.fig_aos, master=right_top)
        self.canvas_aos.draw()
        self.canvas_aos.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Bottom right: CAF + AOS_pred
        right_bottom = ttk.LabelFrame(
            right, text="CAF_optical & CAF_stable (left) + AOS_predicted (right)"
        )
        right_bottom.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True, pady=(4, 0))

        self.fig_caf = Figure(figsize=(5, 3.2), dpi=100)
        self.ax_caf = self.fig_caf.add_subplot(111)
        self.ax_caf2 = self.ax_caf.twinx()

        self.ax_caf.set_xlabel("Frame Number (1-N)")
        self.ax_caf.set_ylabel("CAF")
        self.ax_caf.grid(True, alpha=0.4)
        self.ax_caf.yaxis.set_label_position("left")
        self.ax_caf.yaxis.tick_left()

        self.ax_caf2.set_ylabel("AOS_predicted")
        self.ax_caf2.yaxis.set_label_position("right")
        self.ax_caf2.yaxis.tick_right()
        self.ax_caf2.grid(False)

        self.canvas_caf = FigureCanvasTkAgg(self.fig_caf, master=right_bottom)
        self.canvas_caf.draw()
        self.canvas_caf.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Info box (make it a bit shorter)
        self.info = tk.Text(root, height=6, wrap="word")
        self.info.pack(fill=tk.X, pady=(4, 0))
        self.info.configure(state=tk.DISABLED)

        # ===== Bottom panel: CAF prediction + Subject position SIDE-BY-SIDE =====
        bottom_panel = ttk.Frame(root)
        bottom_panel.pack(fill=tk.BOTH, expand=False, pady=(4, 4))

        # Prediction table (LEFT)
        pred_frame = ttk.LabelFrame(bottom_panel, text="CAF_stable based AOS Prediction")
        pred_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 4))

        table = ttk.Frame(pred_frame)
        table.pack(fill=tk.X, padx=6, pady=4)

        self.caf_mean_var = tk.StringVar(value="N/A")
        self.caf_std_var = tk.StringVar(value="N/A")
        self.s_index_var = tk.StringVar(value="N/A")
        self.aos_min_disp_var = tk.StringVar(value=self.aos_min_var.get())
        self.aos_max_disp_var = tk.StringVar(value=self.aos_max_var.get())
        self.aos_pred_var = tk.StringVar(value="N/A")

        ttk.Label(table, text="Metric", font=("Times New Roman", 10, "bold")).grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=1
        )
        ttk.Label(table, text="Value", font=("Times New Roman", 10, "bold")).grid(
            row=0, column=1, sticky="w", padx=(0, 8), pady=1
        )

        ttk.Label(table, text="CAF_stable_mean").grid(
            row=1, column=0, sticky="w", padx=(0, 8), pady=1
        )
        ttk.Label(table, textvariable=self.caf_mean_var).grid(
            row=1, column=1, sticky="w", padx=(0, 8), pady=1
        )

        ttk.Label(table, text="CAF_stable_std").grid(
            row=2, column=0, sticky="w", padx=(0, 8), pady=1
        )
        ttk.Label(table, textvariable=self.caf_std_var).grid(
            row=2, column=1, sticky="w", padx=(0, 8), pady=1
        )

        ttk.Label(table, text="Stability Index S").grid(
            row=3, column=0, sticky="w", padx=(0, 8), pady=1
        )
        ttk.Label(table, textvariable=self.s_index_var).grid(
            row=3, column=1, sticky="w", padx=(0, 8), pady=1
        )

        ttk.Label(table, text="AOS_min (pred)").grid(
            row=4, column=0, sticky="w", padx=(0, 8), pady=1
        )
        ttk.Label(table, textvariable=self.aos_min_disp_var).grid(
            row=4, column=1, sticky="w", padx=(0, 8), pady=1
        )

        ttk.Label(table, text="AOS_max (pred)").grid(
            row=5, column=0, sticky="w", padx=(0, 8), pady=1
        )
        ttk.Label(table, textvariable=self.aos_max_disp_var).grid(
            row=5, column=1, sticky="w", padx=(0, 8), pady=1
        )

        ttk.Label(table, text="AOS_predicted (next)").grid(
            row=6, column=0, sticky="w", padx=(0, 8), pady=1
        )
        ttk.Label(table, textvariable=self.aos_pred_var).grid(
            row=6, column=1, sticky="w", padx=(0, 8), pady=1
        )

        # Subject position (RIGHT) – live from AOS
        subj_frame = ttk.LabelFrame(bottom_panel, text="Subject Position (live from AOS)")
        subj_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(4, 0))

        pad = dict(padx=4, pady=1)

        self.var_use_derived_L1 = tk.IntVar(value=1)
        self.var_L1_direct = tk.StringVar(value="7.60")

        self.var_L_display = tk.StringVar(value="L = 4.0000 cm  (L = 4 − LP)")
        self.var_L1_used_display = tk.StringVar(value="L1 used: —")
        self.var_Lmax_display = tk.StringVar(value="Lmax: —")
        self.var_L2_plus_display = tk.StringVar(value="L2 (+): —")
        self.var_L2_minus_display = tk.StringVar(value="L2 (−): —")
        self.var_PD_plus_display = tk.StringVar(value="PD_expected (+): —")
        self.var_PD_minus_display = tk.StringVar(value="PD_expected (−): —")
        self.var_LP_adjust_display = tk.StringVar(value="LP adjustment: —")

        ttk.Label(subj_frame, text="PD_measured:").grid(
            row=0, column=0, sticky="e", **pad
        )
        ttk.Entry(subj_frame, textvariable=self.var_PD_meas, width=8).grid(
            row=0, column=1, sticky="w", **pad
        )

        ttk.Label(subj_frame, text="LP (cm from LP4):").grid(
            row=0, column=2, sticky="e", **pad
        )
        ttk.Entry(subj_frame, textvariable=self.var_LP, width=8).grid(
            row=0, column=3, sticky="w", **pad
        )

        ttk.Checkbutton(
            subj_frame,
            text="Use derived L1 = d + (4 − LP)",
            variable=self.var_use_derived_L1
        ).grid(row=1, column=0, columnspan=2, sticky="w", **pad)

        ttk.Label(subj_frame, text="d (cm):").grid(
            row=1, column=2, sticky="e", **pad
        )
        ttk.Entry(subj_frame, textvariable=self.var_d, width=8).grid(
            row=1, column=3, sticky="w", **pad
        )

        ttk.Label(subj_frame, text="L1 (direct, if unchecked):").grid(
            row=2, column=0, sticky="e", **pad
        )
        ttk.Entry(subj_frame, textvariable=self.var_L1_direct, width=8).grid(
            row=2, column=1, sticky="w", **pad
        )

        ttk.Label(subj_frame, textvariable=self.var_L_display, foreground="dim gray").grid(
            row=3, column=0, columnspan=2, sticky="w", **pad
        )
        ttk.Label(
            subj_frame,
            textvariable=self.var_L1_used_display,
            foreground="dim gray"
        ).grid(row=3, column=2, columnspan=2, sticky="w", **pad)

        ttk.Label(subj_frame, textvariable=self.var_Lmax_display, foreground="blue").grid(
            row=4, column=0, columnspan=2, sticky="w", **pad
        )
        ttk.Label(
            subj_frame,
            textvariable=self.var_L2_plus_display,
            foreground="blue"
        ).grid(row=4, column=2, columnspan=2, sticky="w", **pad)
        ttk.Label(
            subj_frame,
            textvariable=self.var_L2_minus_display,
            foreground="blue"
        ).grid(row=5, column=0, columnspan=2, sticky="w", **pad)

        ttk.Label(
            subj_frame,
            textvariable=self.var_PD_plus_display,
            foreground="green"
        ).grid(row=5, column=2, sticky="w", **pad)
        ttk.Label(
            subj_frame,
            textvariable=self.var_PD_minus_display,
            foreground="green"
        ).grid(row=5, column=3, sticky="w", **pad)

        # Attach LP adjustment variable to the LP Suggestion label above
        self.lp_sugg_label.configure(textvariable=self.var_LP_adjust_display)

        # (No extra LP frame at bottom – suggestion is in the L2 block)


    def _on_close(self):
        self._closed = True
        self.destroy()

    def is_closed(self):
        return self._closed

    def _set_info(self, text: str):
        self.info.configure(state=tk.NORMAL)
        self.info.delete("1.0", tk.END)
        self.info.insert(tk.END, text)
        self.info.configure(state=tk.DISABLED)

    @staticmethod
    def _normalize_to_8bit(arr: np.ndarray) -> np.ndarray:
        a = arr.astype(np.float64)
        a -= a.min()
        mx = a.max()
        if mx > 0:
            arr8 = (a * (255.0 / mx)).astype(np.uint8)
        else:
            arr8 = np.zeros_like(a, dtype=np.uint8)
        return arr8

    @staticmethod
    def _compute_aos_intensity(arr8: np.ndarray, use_left_half: bool = True):
        arr = arr8
        if use_left_half:
            h, w = arr.shape
            arr = arr[:, : (w // 2 if w > 1 else w)]
        y_idx, x_idx = np.meshgrid(
            np.arange(arr.shape[0]),
            np.arange(arr.shape[1]),
            indexing="ij",
        )
        aos_vals = (x_idx * y_idx).astype(np.int64)
        intensities = arr.astype(np.float64).flatten()
        aos_flat = aos_vals.flatten()
        order = np.argsort(aos_flat)
        aos_sorted = aos_flat[order]
        intensity_sorted = intensities[order]
        unique_aos, idx_starts = np.unique(aos_sorted, return_index=True)
        means = np.empty_like(unique_aos, dtype=np.float64)
        n = len(aos_sorted)
        for i, start in enumerate(idx_starts):
            end = idx_starts[i + 1] if i + 1 < len(idx_starts) else n
            means[i] = float(np.mean(intensity_sorted[start:end]))
        return unique_aos, means, arr

    def _update_aos_vs_frame_plot(self):
        """
        Update the AOS_live & AOS_predicted vs Frame plot on the right of the ring image.
        Single Y axis (0–1) for both.
        """
        if not hasattr(self, "ax_aos_frames"):
            return

        self.ax_aos_frames.clear()
        self.ax_aos_frames.set_xlabel("Frame")
        self.ax_aos_frames.set_ylabel("AOS (0–1)")
        self.ax_aos_frames.grid(True, alpha=0.4)
        self.ax_aos_frames.set_ylim(0.0, 1.0)

        frames_all = []

        # Plot AOS_live
        if self.aos_live_frames and self.aos_live_values:
            self.ax_aos_frames.plot(
                self.aos_live_frames,
                self.aos_live_values,
                label="AOS_live",
            )
            frames_all.extend(self.aos_live_frames)

        # Plot AOS_predicted
        if self.pred_frames and self.pred_aos_vals:
            self.ax_aos_frames.plot(
                self.pred_frames,
                self.pred_aos_vals,
                linestyle="--",
                label="AOS_predicted",
            )
            frames_all.extend(self.pred_frames)

        if frames_all:
            self.ax_aos_frames.set_xlim(min(frames_all), max(frames_all))

        self.ax_aos_frames.legend(loc="best", fontsize=7)
        self.canvas_aos_frames.draw_idle()

    def update_from_image(self, frame_number: int, img: np.ndarray):
        if img is None:
            return
        arr = img
        if arr.ndim == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        if arr.ndim != 2:
            return

        arr8 = self._normalize_to_8bit(arr)
        h, w = arr8.shape
        total_px = h * w

        cx = w / 2.0
        cy = h / 2.0
        rmax = min(cx, cy, w - cx, h - cy)
        if rmax < 0:
            rmax = 0.0

        use_left = self.use_left_only.get()
        aos, mean_intensity, used_arr = self._compute_aos_intensity(
            arr8, use_left_half=use_left
        )

        self.frames.append(frame_number)
        self.result_aos = aos
        self.result_intensity = mean_intensity

        # Ring image (left)
        self.ax_img.clear()
        disp = arr8.astype(np.float32)
        if disp.max() > disp.min():
            disp = (disp - disp.min()) / (disp.max() - disp.min())
        else:
            disp[:] = 0.0
        self.ax_img.imshow(disp, cmap="gray", vmin=0.0, vmax=1.0)
        circ = Circle((cx, cy), rmax, edgecolor="r", fill=False, linewidth=1.5)
        self.ax_img.add_patch(circ)
        self.ax_img.set_axis_off()
        self.fig_img.tight_layout()
        self.canvas_img.draw_idle()

        # Intensity vs AOS (top-right of main window)
        self.ax_aos.clear()
        self.ax_aos.set_xlabel("AOS (pixels)")
        self.ax_aos.set_ylabel("Intensity (a.u.)")
        self.ax_aos.grid(True, alpha=0.4)
        if aos.size > 0:
            self.ax_aos.plot(aos, mean_intensity)
            self.ax_aos.set_xlim(aos[0], aos[-1])
            ymin = float(mean_intensity.min())
            ymax = float(mean_intensity.max())
            if ymax == ymin:
                ymin -= 1.0
                ymax += 1.0
            pad = 0.05 * (ymax - ymin)
            self.ax_aos.set_ylim(ymin - pad, ymax + pad)
        self.canvas_aos.draw_idle()

        # Area stats
        t = self.thresh_val.get()
        full_pct = 0.0
        used_pct = 0.0
        ring_pct = 0.0

        if total_px > 0:
            full_pct = 100.0 * float((arr8 > t).sum()) / float(total_px)

        used_total = used_arr.size
        used_nonzero = int((used_arr > t).sum())
        if used_total > 0:
            used_pct = 100.0 * used_nonzero / float(used_total)

        if use_left:
            h_u, w_u = used_arr.shape
            cx_u = w_u / 2.0
            cy_u = h_u / 2.0
            r_u = min(cx_u, cy_u, w_u - cx_u, h_u - cy_u)
        else:
            h_u, w_u = used_arr.shape
            cx_u, cy_u, r_u = cx, cy, rmax

        Y_u, X_u = np.ogrid[:h_u, :w_u]
        mask_ring = (X_u - cx_u) ** 2 + (Y_u - cy_u) ** 2 <= r_u ** 2
        ring_px = int(mask_ring.sum())
        if ring_px > 0:
            ring_pct = (
                100.0
                * int(((used_arr > t) & mask_ring).sum())
                / float(ring_px)
            )

        self.live_aos = ring_pct / 100.0
        try:
            self.aos_var.set(f"{self.live_aos:.3f}")
        except Exception:
            pass

        info_lines = [
            f"Frame: {frame_number}",
            f"Full image area % (abs): {full_pct:.3f}% @>{t}",
            f"Used portion area % (abs): {used_pct:.3f}  ({used_nonzero}/{used_total} px @>{t})",
            f"Ring area % (abs): {ring_pct:.3f}%  (ring px={ring_px} @>{t})",
            f"Ring area AOS (0-1): {self.live_aos:.3f}",
            "Ring area % (relative to reference): -",
            f"Computed with mode=x*y. Points={len(aos)}",
        ]

        if self.aos_predicted_live is not None and np.isfinite(self.aos_predicted_live):
            info_lines.append(f"Predicted AOS (0-1): {self.aos_predicted_live:.3f}")
        else:
            info_lines.append("Predicted AOS (0-1): N/A")

        if self.avg_aos_pred_live is not None and np.isfinite(self.avg_aos_pred_live):
            info_lines.append(
                f"Average predicted AOS (0-1): {self.avg_aos_pred_live:.3f}"
            )
        else:
            info_lines.append("Average predicted AOS (0-1): N/A")

        self._set_info("\n".join(info_lines))

        # Update AOS_live vs frame series and plot
        try:
            self.aos_live_frames.append(frame_number)
            self.aos_live_values.append(self.live_aos)
            self._update_aos_vs_frame_plot()
        except Exception:
            pass

    def update_caf(self, frames, caf_optical_vals, caf_stable_vals):
        if not frames:
            return

        self.caf_frames = list(frames)
        self.caf_optical_vals = list(caf_optical_vals)
        self.caf_stable_vals = list(caf_stable_vals)

        self.ax_caf.clear()
        self.ax_caf2.clear()

        self.ax_caf.set_xlabel("Frame Number (1-N)")
        self.ax_caf.set_ylabel("CAF")
        self.ax_caf.grid(True, alpha=0.4)
        self.ax_caf.yaxis.set_label_position("left")
        self.ax_caf.yaxis.tick_left()

        self.ax_caf2.set_ylabel("AOS_predicted")
        self.ax_caf2.yaxis.set_label_position("right")
        self.ax_caf2.yaxis.tick_right()
        self.ax_caf2.grid(False)

        self.ax_caf.plot(self.caf_frames, self.caf_optical_vals, label="CAF_optical")
        self.ax_caf.plot(
            self.caf_frames,
            self.caf_stable_vals,
            linestyle="--",
            label="CAF_stable",
        )

        if self.pred_frames and self.pred_aos_vals:
            self.ax_caf2.plot(
                self.pred_frames,
                self.pred_aos_vals,
                linestyle=":",
                label="AOS_predicted",
            )
            self.ax_caf2.set_ylim(0.0, 1.0)

        if self.caf_frames:
            self.ax_caf.set_xlim(self.caf_frames[0], self.caf_frames[-1])

        all_caf_vals = np.array(
            self.caf_optical_vals + self.caf_stable_vals, dtype=float
        )
        finite_caf = all_caf_vals[np.isfinite(all_caf_vals)]
        if finite_caf.size > 0:
            ymin = float(finite_caf.min())
            ymax = float(finite_caf.max())
            if ymax == ymin:
                ymin -= 0.1
                ymax += 0.1
            pad = 0.05 * (ymax - ymin)
            self.ax_caf.set_ylim(ymin - pad, ymax + pad)

        lines1, labels1 = self.ax_caf.get_legend_handles_labels()
        lines2, labels2 = self.ax_caf2.get_legend_handles_labels()
        self.ax_caf.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=8)

        self.canvas_caf.draw_idle()

    def update_prediction_from_caf_stable(self, caf_stable_list, current_frame):
        if caf_stable_list is None or len(caf_stable_list) == 0:
            self.caf_mean_var.set("N/A")
            self.caf_std_var.set("N/A")
            self.s_index_var.set("N/A")
            self.aos_pred_var.set("N/A")
            self.aos_predicted_live = None
            self.avg_aos_pred_live = None
            return

        arr = np.array(caf_stable_list, dtype=float)
        finite = arr[np.isfinite(arr)]

        if finite.size == 0:
            self.caf_mean_var.set("N/A")
            self.caf_std_var.set("N/A")
            self.s_index_var.set("N/A")
            self.aos_pred_var.set("N/A")
            self.aos_predicted_live = None
            self.avg_aos_pred_live = None
            return

        mean_val = float(finite.mean())
        std_val = float(finite.std(ddof=1)) if finite.size >= 2 else 0.0
        S = mean_val / (std_val + 1e-6)

        try:
            aos_min = float(self.aos_min_var.get())
        except Exception:
            aos_min = 0.1
            self.aos_min_var.set("0.1")
        try:
            aos_max = float(self.aos_max_var.get())
        except Exception:
            aos_max = 1.0
            self.aos_max_var.set("1.0")

        if aos_max < aos_min:
            aos_min, aos_max = aos_max, aos_min
            self.aos_min_var.set(f"{aos_min:.3f}")
            self.aos_max_var.set(f"{aos_max:.3f}")

        AOS_raw = S / (S + 1.0) if np.isfinite(S) else float("nan")
        if np.isfinite(AOS_raw):
            AOS_pred = min(aos_max, max(aos_min, AOS_raw))
        else:
            AOS_pred = float("nan")

        self.caf_mean_var.set(f"{mean_val:.6f}")
        self.caf_std_var.set(f"{std_val:.6f}")
        self.s_index_var.set(f"{S:.6f}" if np.isfinite(S) else "N/A")
        self.aos_min_disp_var.set(f"{aos_min:.3f}")
        self.aos_max_disp_var.set(f"{aos_max:.3f}")

        if np.isfinite(AOS_pred):
            self.aos_pred_var.set(f"{AOS_pred:.6f}")
            self.aos_predicted_live = AOS_pred
            self.pred_frames.append(current_frame)
            self.pred_aos_vals.append(AOS_pred)
            self.avg_aos_pred_live = float(np.mean(self.pred_aos_vals))

            # Update subject position & L2 vs frame
            AOS_exp_live = getattr(self, "live_aos", float("nan"))
            if np.isfinite(AOS_exp_live) and AOS_exp_live > 0.0:
                self.update_subject_position_from_aos(current_frame, AOS_exp_live, AOS_pred)

            # Update AOS vs frame plot as well
            try:
                self._update_aos_vs_frame_plot()
            except Exception:
                pass

        else:
            self.aos_pred_var.set("N/A")
            self.aos_predicted_live = None
            self.avg_aos_pred_live = None

    def update_subject_position_from_aos(self, frame_number, AOS_exp, AOS_pred):
        try:
            AOS_exp = float(AOS_exp)
            AOS_pred = float(AOS_pred)
            PD_meas = float(self.var_PD_meas.get())
            LP_cm = float(self.var_LP.get())
        except Exception:
            return

        if not (0.0 <= LP_cm <= 1.0):
            return
        if AOS_exp <= 0.0:
            return
        if AOS_pred < 0.0:
            return

        L = 4.0 - LP_cm
        self.var_L_display.set(f"L = {L:.4f} cm  (L = 4 − LP)")

        L_ref = 7.5
        if self.var_use_derived_L1.get() == 1:
            try:
                d = float(self.var_d.get())
            except Exception:
                d = 0.0
            L1 = d + L
            self.var_L1_used_display.set(
                f"L1 used: {L1:.4f} cm  (derived d + 4 − LP)"
            )
        else:
            try:
                L1 = float(self.var_L1_direct.get())
            except Exception:
                return
            self.var_L1_used_display.set(f"L1 used: {L1:.4f} cm  (direct)")

        # Top L1 display
        try:
            self.var_L1_top.set(f"{L1:.3f}")
        except Exception:
            pass

        L1_p = L1 - L
        try:
            Lmax = L_ref + abs(L1 - L_ref) / math.sqrt(AOS_exp)
        except Exception:
            return
        Lmax_p = Lmax - L

        delta = (Lmax - L_ref) * math.sqrt(AOS_pred) if AOS_pred > 0.0 else 0.0
        L2_plus = L_ref + delta
        L2_minus = L_ref - delta
        L2_plus_p = L2_plus - L
        L2_minus_p = L2_minus - L

        denom = (L1 - L)
        if abs(denom) < 1e-12:
            PD_plus_str = "undefined (L1=L)"
            PD_minus_str = "undefined (L1=L)"
        else:
            PD_plus = ((L2_plus - L) / denom) * PD_meas
            PD_minus = ((L2_minus - L) / denom) * PD_meas
            PD_plus_str = f"{PD_plus:.4f}"
            PD_minus_str = f"{PD_minus:.4f}"

        self.var_Lmax_display.set(
            f"Lmax = {Lmax:.4f} cm  (Lmax' = {Lmax_p:.4f} cm)"
        )
        self.var_L2_plus_display.set(
            f"L2 (+) = {L2_plus:.4f} cm  (L2'(+)= {L2_plus_p:.4f} cm)"
        )
        self.var_L2_minus_display.set(
            f"L2 (−) = {L2_minus:.4f} cm  (L2'(−)= {L2_minus_p:.4f} cm)"
        )
        self.var_PD_plus_display.set(f"PD_expected (+) = {PD_plus_str}")
        self.var_PD_minus_display.set(f"PD_expected (−) = {PD_minus_str}")
        # NEW: LP adjustment recommendation text based on L2 − L1
        delta_plus = L2_plus - L1
        delta_minus = L2_minus - L1

        # Notify master (LiveApp) for possible auto LP adjustment using ΔLP
        try:
            if hasattr(self.master, "_handle_auto_lp_from_geometry"):
                self.master._handle_auto_lp_from_geometry(
                    frame_number, L1, float(delta_plus), float(delta_minus), LP_cm
                )
        except Exception:
            pass

        def _lp_dir_text(d):
            if not np.isfinite(d):
                return "N/A"
            if abs(d) < 1e-6:
                return "no change"
            if d < 0:
                # L2 − L1 < 0 → Increase LP by |Δ|
                return f"Increase LP by {abs(d):.3f} cm"
            else:
                # L2 − L1 > 0 → Decrease LP by |Δ|
                return f"Decrease LP by {abs(d):.3f} cm"

        try:
            txt_plus = _lp_dir_text(delta_plus)
            txt_minus = _lp_dir_text(delta_minus)
            self.var_LP_adjust_display.set(
                f"LP adjustment: L2(+): Δ={delta_plus:+.3f} cm → {txt_plus};   "
                f"L2(−): Δ={delta_minus:+.3f} cm → {txt_minus}"
            )
        except Exception:
            pass

        # Store L2± for plot + CSV
        try:
            self.l2_frames.append(frame_number)
            self.l2_plus_values.append(float(L2_plus))
            self.l2_minus_values.append(float(L2_minus))

            self.line_l2_plus.set_data(self.l2_frames, self.l2_plus_values)
            self.line_l2_minus.set_data(self.l2_frames, self.l2_minus_values)

            if self.l2_frames:
                xmin = min(self.l2_frames)
                xmax = max(self.l2_frames)
                self.ax_l2.set_xlim(xmin, xmax)

            all_vals = self.l2_plus_values + self.l2_minus_values
            finite_vals = [v for v in all_vals if np.isfinite(v)]
            if finite_vals:
                ymin = min(finite_vals)
                ymax = max(finite_vals)
                if ymin == ymax:
                    ymin -= 0.1
                    ymax += 0.1
                pad = 0.05 * (ymax - ymin)
                self.ax_l2.set_ylim(ymin - pad, ymax + pad)

            self.canvas_l2.draw_idle()

            # NEW: ΔL2 = L2 - L1 for + and − (used for LP adjustment and CSV)
            delta_plus = float(L2_plus - L1)
            delta_minus = float(L2_minus - L1)

            if self.l2_csv:
                with open(self.l2_csv, "a", newline="") as f:
                    csv.writer(f).writerow([
                        frame_number,
                        f"{L1:.6f}",
                        f"{L1_p:.6f}",
                        f"{Lmax:.6f}",
                        f"{Lmax_p:.6f}",
                        f"{L2_plus:.6f}",
                        f"{L2_plus_p:.6f}",
                        f"{L2_minus:.6f}",
                        f"{L2_minus_p:.6f}",
                        f"{delta_plus:.6f}",
                        f"{delta_minus:.6f}",
                    ])
        except Exception:
            pass


class LiveApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1200x850")
        self.minsize(1280, 920)
        try:
            f = tkfont.nametofont("TkDefaultFont")
            f.configure(family="Times New Roman", size=10)
            self.option_add("*Font", f)
        except Exception:
            pass

        # --- Kinesis LP stage control (optional) ---
        self.lp_stage = None          # KinesisLPController instance (if initialized)
        self.LP_MM_PER_CM = 10.0      # 1.0 cm LP corresponds to 10 mm stage travel
        self.lp_min_cm = 0.0          # min allowed LP (cm) -> 0 mm
        self.lp_max_cm = 1.0          # max allowed LP (cm) -> 10 mm
        self.lp_min_step_cm = 0.01    # minimum LP change (cm) for auto-move (~0.1 mm)
        self.auto_lp_enabled = tk.BooleanVar(value=False)  # Auto LP via Kinesis
        # --- CAF-windowed AutoLP (registered frames only) ---
        # AutoLP commands are generated ONLY after CAF computes on a full window of N registered frames.
        self.caf_window_N = 10
        self._caf_reg_count = 0
        self._caf_delta_window = deque(maxlen=self.caf_window_N)
        self._caf_autolp_last_cmd_time = None
        self._caf_autolp_cmd_interval_s = 1.0

        # ===== BLOCK-CAF AutoLP (non-overlapping) =====
        # One AutoLP command is generated per block of N REGISTERED frames.
        # This guarantees: total_moves = floor(total_registered / N).
        self.caf_block_N = 10  # default N; kept in sync with self.caf_window_N
        self._caf_block_id = 0
        self._caf_block_reg_count = 0
        self._caf_block_frames = []
        self._caf_block_delta_lp = []
        self._caf_block_caf_opt = []
        self._caf_block_caf_stb = []

        # Latest per-frame CAF values (for traceability)
        self._last_caf_opt = None
        self._last_caf_stb = None

        # AutoLP movement logs (one row per move)
        self.autolp_cmd_csv = None
        self.autolp_samples_csv = None
  # rate limit (s)

        # ===== BLOCK-CAF AutoLP (non-overlapping blocks of N REGISTERED frames) =====
        # Your rule: for N=10 and 90 registered frames -> 9 CAF commands -> 9 delta_LP_cmd values -> 9 AutoLP moves.
        self.caf_block_N = 10
        self._caf_block_id = 0
        self._caf_block_reg_count = 0
        self._caf_block_frames = []
        self._caf_block_dlp = []
        self._caf_block_caf_opt = []
        self._caf_block_caf_stb = []
        self._caf_block_branch = None  # lock branch per block once chosen
        # Latest CAF values per accepted frame (used to pair CAF with geometry deltas)
        self._last_caf_opt = float('nan')
        self._last_caf_stb = float('nan')
        self._last_rho_ex_sq = float('nan')

        # CSVs that record ONLY the data used for lens movement (1 row per command)
        self.autolp_cmd_csv = None
        self.autolp_samples_csv = None

        self.lp_branch_lock = None    # '+' or '-' once chosen for a subject
        # LP reference (subject-adjusted position) and offset window
        self.lp_reference_cm = tk.DoubleVar(value=0.00)      # default reference at LP4 (0.00 cm)
        self.lp_max_offset_cm = tk.DoubleVar(value=0.50)     # allowed ±offset (cm) from reference (default full range)

        # --- Non-blocking LP motion worker (keeps GUI responsive while stage moves) ---
        self._lp_worker_thread = None
        self._lp_worker_stop = threading.Event()
        self._lp_target_event = threading.Event()
        self._lp_target_lock = threading.Lock()
        self._lp_target_cm = None  # latest requested LP target (cm)

        # --- Fast LP readback cache (to avoid blocking the frame loop) ---
        self._lp_cached_cm = None
        self._lp_cached_mm = None
        self._lp_cache_lock = threading.Lock()
        self._lp_readback_stop = threading.Event()
        self._lp_readback_thread = None
        self._lp_readback_interval_s = 0.10  # 10 Hz readback


        # R2LP rate-limit for LP commands (seconds). Internal default ~1 s.
        self._r2lp_cmd_interval_s = 1.0
        self._r2lp_last_cmd_time = None

        # Fluorescence-based Auto-LP (pre-alignment) settings
        self.fluo_auto_lp_enabled = tk.BooleanVar(value=False)   # ON/OFF
        self.fluo_auto_lp_frames = tk.IntVar(value=30)           # how many frames to search
        self.fluo_auto_lp_step_mm = tk.DoubleVar(value=0.3)      # mm per frame step size


        

        # R2LP Time-Sweep Auto-LP (pre-alignment) settings (starts on FIRST accepted frame)
        self.r2lp_enabled = tk.BooleanVar(value=False)          # ON/OFF
        self.r2lp_sweep_time_s = tk.DoubleVar(value=40.0)       # Total sweep time (seconds)
        self.r2lp_max_frames = tk.IntVar(value=30)              # Hard stop by frames
        self.r2lp_lp_bin_cm = tk.DoubleVar(value=0.01)          # LP bin (cm) for averaging
        self.r2lp_settle_frames = tk.IntVar(value=8)            # CAF wait after R2LP (frames)

        # Motion model for R2LP (0–1 cm bounded oscillation)
        self.r2lp_lp_min_cm = tk.DoubleVar(value=0.0)
        self.r2lp_lp_max_cm = tk.DoubleVar(value=1.0)
        self.r2lp_cycle_time_s = tk.DoubleVar(value=24.08)      # 0->1->0 nominal cycle time
        self.r2lp_move_threshold_cm = tk.DoubleVar(value=0.01)  # minimum command change (cm) ~0.1 mm

        # Internal state for R2LP sweep
        self._r2lp_running = False
        self._r2lp_t0 = None
        self._r2lp_start_frame = None
        self._r2lp_frames_collected = 0
        self._r2lp_samples = []          # list of dicts: {t_s, frame, lp_cm, lp_mm, mean_fluo}
        # R2LP lag handling (1.31 s ≈ 1 frame): store previous raw MeanFLUO
        self._r2lp_prev_mean_fluo_raw = None

        self._r2lp_last_cmd_lp_cm = None
        self._r2lp_last_cmd_time = None
        self.r2lp_csv = None

        # --- R2LP LP_best fail-safe pipeline (time-based) ---
        # After sweep stop, enter a protected rest window, then compute LP_best (raw MeanFLUO rule),
        # move to LP_best, wait to settle, then enforce LP_best once before auto-starting CAF.
        self._r2lp_stop_rest_active = False
        self._r2lp_stop_rest_until = None
        self._r2lp_after_id_stop_rest = None

        self._lp_best_cm = None
        self._lp_best_move_started = False
        self._lp_best_move_after_id = None

        self._lp_best_settle_active = False
        self._lp_best_settle_until = None
        self._lp_best_after_id_settle = None

        self._lp_best_enforce_active = False
        self._lp_best_enforce_until = None
        self._lp_best_after_id_enforce = None
        self._lp_best_enforce_done = False
        self._lp_best_enforce_corrected_once = False

        # ===== CAF-windowed AutoLP control (registered frames only) =====
        # CAF must command AutoLP only after it has a full window of N registered frames at LP_best.
        self.caf_window_N = 10
        self._caf_reg_frame_count = 0
        self._caf_delta_buffer = deque(maxlen=self.caf_window_N)
        self._caf_autolp_last_cmd_time = None
        self._caf_autolp_cmd_interval_s = 1.0
# After Fluorescence Auto-LP finishes and moves to best LP,
        # wait this many accepted frames before enabling CAF/AOS processing.
        self.fluo_auto_lp_settle_frames = tk.IntVar(value=10)
        self._fluo_settle_remaining = 0
        # Internal state for fluorescence Auto-LP
        self._fluo_auto_lp_running = False
        self._fluo_auto_lp_start_frame = None
        self._fluo_auto_lp_best_frame = None
        self._fluo_auto_lp_best_mean_fluo = float("-inf")
        self._fluo_auto_lp_best_lp_cm = None
        self._fluo_auto_lp_direction = +1   # +1 or -1


        self.session_root = tk.StringVar()
        self.output_root = tk.StringVar()
        self.clip_low_var = tk.StringVar(value="")
        self.clip_high_var = tk.StringVar(value="")
        self.invert_var = tk.BooleanVar(value=False)
        self.overwrite_var = tk.BooleanVar(value=True)
        self.ncc_var = tk.DoubleVar(value=0.70)
        self.maxrot_var = tk.DoubleVar(value=12.0)
        self.maxshift_var = tk.DoubleVar(value=80.0)
        self.scale_lo_var = tk.DoubleVar(value=0.90)
        self.scale_hi_var = tk.DoubleVar(value=1.10)
        self.align_start_idx = tk.IntVar(value=1)
        self.save_all_var = tk.BooleanVar(value=SAVE_ALL_DEFAULT)
        self.disable_gates_var = tk.BooleanVar(value=True)
        self.save_16bit_var = tk.BooleanVar(value=SAVE_16BIT_DEFAULT)
        self.sum_interval = tk.IntVar(value=SUM_INTERVAL_DEFAULT)
        # Block size for FLUO block mean/std PNGs (independent of N)
        self.block_size = tk.IntVar(value=30)
        self.enable_plot = tk.BooleanVar(value=True)
        self.plot_update_every = tk.IntVar(value=PLOT_UPDATE_DEFAULT)
        self.poll_ms = tk.IntVar(value=DEFAULT_POLL_MS)

        self.out_slo = self.out_fluo = None
        self.aligned_slo = self.aligned_fluo = None
        self.aligned_slo_16 = self.aligned_fluo_16 = None
        self.seen_txt = {"SLO": set(), "FLUO": set()}
        self.file_meta = {}
        self.ref_slo = None
        self.ref_idx = None
        self.running = False
        self.after_id = None
        self.aligned_slo_stack = []
        self.aligned_fluo_stack = []

        self.frame_counter = 0
        # Block-wise FLUO storage (independent of N)
        self.block_fluo_stack = []
        self.block_index = 0

        self.frames = []
        self.mean_slo_list = []
        self.mean_fluo_list = []
        self._points_since_plot = 0

        self.disp_frames = []
        self.disp_values = []
        self.x0 = None

        self.fm_frames = []
        self.fm_values = []

        self.gm_frames = []
        self.gm_values = []
        self.gm_last_written_frame = 0

        self.caf_frames = []
        self.caf_optical_vals = []
        self.caf_stable_vals = []

        self.aos_live_csv = None
        self.l2_csv = None

        self.mean_win = None
        self.last_slo_img = None
        self.last_index = None
        self.aos_win = None

        self._build_ui()
        # Fit main window to screen so status bar (Ready/LP) is always visible
        self.after(150, self._fit_to_screen)
        self._update_buttons()
        self.bind("<r>", self._hot_set_ref_current)
        self.bind("<R>", self._hot_set_ref_current)

    def _fit_to_screen(self):
        """Resize the main GUI to fit within the current display.

        Keeps the bottom status bar (Ready + LP) visible.
        """
        try:
            self.update_idletasks()
            sw = int(self.winfo_screenwidth())
            sh = int(self.winfo_screenheight())
            # Leave margins for taskbar and window decorations
            max_w = max(900, sw - 40)
            max_h = max(700, sh - 120)
            # Requested size based on widgets
            req_w = int(self.winfo_reqwidth())
            req_h = int(self.winfo_reqheight())
            w = min(req_w, max_w)
            h = min(req_h, max_h)
            # Avoid an oversized window that would hide the bottom bar
            self.geometry(f"{w}x{h}")
        except Exception:
            pass


    # ===== Kinesis LP helper methods =====
    def _init_kinesis_lp(self):
        """Initialize Kinesis LP stage if available. Safe no-op if module not present."""
        if KinesisLPController is None:
            self._log("KinesisLPController not available (import failed) – LP auto control disabled.")
            self.lp_stage = None
            return

        # Create controller and connect + home once
        if self.lp_stage is None:
            try:
                SERIAL = "26001381"  # adjust if needed
                self.lp_stage = KinesisLPController(SERIAL, lp_min_mm=0.0, lp_max_mm=10.0)
                self._log(f"Kinesis LP stage initialized (SERIAL={SERIAL}).")

                # Connect and home stage
                self._log("[Kinesis] Connecting + homing stage...")
                self.lp_stage.connect_and_home()
                self._log("[Kinesis] Stage connected + homed (from GUI).")

                # Start non-blocking LP worker
                self._ensure_lp_worker()
                # Start fast LP readback cache
                self._start_lp_readback_thread()

            except Exception as e:
                self._log(f"[Kinesis] Failed to initialize LP stage: {e}")
                self.lp_stage = None
                return

        # Sync GUI LP from stage (after homing)
        lp_cm = self._get_lp_from_stage_cm()
        if lp_cm is not None and self.aos_win is not None and (not self.aos_win.is_closed()):
            try:
                self.aos_win.var_LP.set(f"{lp_cm:.3f}")
            except Exception:
                pass


    def _get_lp_from_stage_cm(self):
        """Read LP from stage in cm (0–1). Returns None if not available."""
        if self.lp_stage is None:
            return None
        try:
            pos_mm = float(self.lp_stage.get_position_mm())
        except Exception as e:
            self._log(f"[Kinesis] Failed to read stage position: {e}")
            return None

        # Clamp range and update LP mm status label if present
        pos_mm = max(0.0, min(10.0, pos_mm))
        try:
            if hasattr(self, "lp_status"):
                self.lp_status.configure(text=f"LP: {pos_mm:.3f} mm")
            
            # Also update the always-visible LP label on the control row
            try:
                if hasattr(self, "lp_live_top") and self.lp_live_top is not None:
                    self.lp_live_top.configure(text=f"LP: {pos_mm:.3f} mm")
            except Exception:
                pass
        except Exception:
            pass

        lp_cm = pos_mm / self.LP_MM_PER_CM
        return max(self.lp_min_cm, min(self.lp_max_cm, lp_cm))

    def _move_stage_to_lp_cm(self, target_lp_cm):
        """Move stage so that LP equals target_lp_cm (0–1 cm)."""
        # Ensure Kinesis is initialized
        if self.lp_stage is None:
            self._init_kinesis_lp()
            if self.lp_stage is None:
                self._log("[Kinesis] LP stage not available; cannot move.")
                return None

        lp_cm = max(self.lp_min_cm, min(self.lp_max_cm, float(target_lp_cm)))
        target_mm = lp_cm * self.LP_MM_PER_CM
        target_mm = max(0.0, min(10.0, target_mm))
        try:
            self.lp_stage.move_to_mm(target_mm)
            # read back
            new_lp_cm = self._get_lp_from_stage_cm()
        except Exception as e:
            self._log(f"[Kinesis] Failed to move stage: {e}")
            return None

        if new_lp_cm is None:
            new_lp_cm = lp_cm

        # Update AOS window LP display
        try:
            if self.aos_win is not None and (not self.aos_win.is_closed()):
                self.aos_win.var_LP.set(f"{new_lp_cm:.3f}")
        except Exception:
            pass

        self._log(f"[Kinesis] LP moved to {new_lp_cm:.3f} cm ({new_lp_cm * self.LP_MM_PER_CM:.2f} mm).")
        return new_lp_cm

    # ===== Non-blocking LP motion worker =====
    def _ensure_lp_worker(self):
        """Start a background worker thread for LP moves (latest-target-wins)."""
        if self.lp_stage is None:
            return
        if self._lp_worker_thread is not None and self._lp_worker_thread.is_alive():
            return
        # Clear any previous stop flag
        try:
            self._lp_worker_stop.clear()
        except Exception:
            pass
        t = threading.Thread(target=self._lp_worker_loop, daemon=True)
        self._lp_worker_thread = t
        t.start()


    # ===== Fast LP readback cache (non-blocking) =====
    def _start_lp_readback_thread(self):
        """Start a background thread that continuously reads LP position and caches it.
        This prevents frame drops because we do not call get_position_mm() inside the frame loop."""
        if self.lp_stage is None:
            return
        if self._lp_readback_thread is not None and self._lp_readback_thread.is_alive():
            return
        try:
            self._lp_readback_stop.clear()
        except Exception:
            pass
        t = threading.Thread(target=self._lp_readback_loop, daemon=True)
        self._lp_readback_thread = t
        t.start()

    def _stop_lp_readback_thread(self):
        """Stop the LP readback cache thread."""
        try:
            self._lp_readback_stop.set()
        except Exception:
            pass

    def _lp_readback_loop(self):
        """Continuously read stage position at ~10 Hz and cache it."""
        while True:
            try:
                if self._lp_readback_stop.is_set():
                    return
            except Exception:
                return
            try:
                pos_mm = float(self.lp_stage.get_position_mm())
                pos_mm = max(0.0, min(10.0, pos_mm))
                pos_cm = pos_mm / self.LP_MM_PER_CM
                with self._lp_cache_lock:
                    self._lp_cached_mm = pos_mm
                    self._lp_cached_cm = pos_cm
                # Update status label without blocking the frame loop
                try:
                    if hasattr(self, "lp_status"):
                        self.lp_status.configure(text=f"LP: {pos_mm:.3f} mm")
                except Exception:
                    pass
            except Exception:
                # ignore transient read errors
                pass
            time.sleep(self._lp_readback_interval_s)

    def _get_lp_cached_cm(self):
        """Get cached LP (cm). Returns None if not yet available."""
        try:
            with self._lp_cache_lock:
                return self._lp_cached_cm
        except Exception:
            return None


    def _lp_worker_loop(self):
        """Worker loop: executes blocking stage moves off the GUI thread."""
        while True:
            if self._lp_worker_stop.is_set():
                return
            # Wait for a target request
            self._lp_target_event.wait(timeout=0.1)
            if self._lp_worker_stop.is_set():
                return
            if not self._lp_target_event.is_set():
                continue
            # Clear event and fetch latest target
            self._lp_target_event.clear()
            with self._lp_target_lock:
                target_cm = self._lp_target_cm
                self._lp_target_cm = None
            if target_cm is None:
                continue
            # Execute move (blocking is fine here)
            try:
                self._move_stage_to_lp_cm(float(target_cm))
            except Exception:
                # Do not crash worker
                continue

    def _request_lp_move_nonblocking(self, target_lp_cm: float):
        """Request an LP move without blocking the GUI. Latest request wins."""
        if self.lp_stage is None:
            return
        # Clamp to allowed range
        try:
            lp_cm = max(self.lp_min_cm, min(self.lp_max_cm, float(target_lp_cm)))
        except Exception:
            return
        self._ensure_lp_worker()
        with self._lp_target_lock:
            self._lp_target_cm = lp_cm
        self._lp_target_event.set()

    def _clear_pending_lp_requests(self):
        """Clear queued non-blocking LP target to prevent stale moves."""
        try:
            with self._lp_target_lock:
                self._lp_target_cm = None
        except Exception:
            pass
        try:
            self._lp_target_event.clear()
        except Exception:
            pass

    def _caf_allowed_now(self) -> bool:
        """Return True only when CAF-side processing is allowed.

        CAF must be disabled during:
        - R2LP sweep
        - R2LP rest-after-stop window
        - LP_best move + settle + enforce windows
        - fluorescence Auto-LP pre-alignment
        - legacy frame-based settle window
        """
        if getattr(self, "_fluo_auto_lp_running", False):
            return False
        if getattr(self, "_r2lp_running", False):
            return False
        if getattr(self, "_r2lp_stop_rest_active", False):
            return False
        if getattr(self, "_lp_best_move_started", False):
            return False
        if getattr(self, "_lp_best_settle_active", False):
            return False
        if getattr(self, "_lp_best_enforce_active", False):
            return False
        if getattr(self, "_fluo_settle_remaining", 0) > 0:
            return False
        return True


    def _stop_lp_worker(self):
        """Stop the LP worker thread."""
        try:
            self._lp_worker_stop.set()
            self._lp_target_event.set()
        except Exception:
            pass

    def _set_lp_reference_from_stage(self):
        """Store the current stage LP as reference (subject-adjusted LP)."""
        if self.lp_stage is None:
            self._log("[Kinesis] Cannot set LP reference – stage not initialized.")
            return

        lp_cm = self._get_lp_from_stage_cm()
        if lp_cm is None:
            self._log("[Kinesis] Cannot read stage LP for reference.")
            return

        try:
            self.lp_reference_cm.set(lp_cm)
        except Exception:
            self.lp_reference_cm = tk.DoubleVar(value=lp_cm)
        # reset branch lock so auto-LP can re-decide around this reference
        self.lp_branch_lock = None
        self._log(f"[Kinesis] LP reference set at {lp_cm:.3f} cm (subject-adjusted).")


    def _handle_auto_lp_from_geometry(self, frame_number, L1, delta_plus, delta_minus, LP_cm_gui):
        """BLOCK-CAF AutoLP (non-overlapping).

        Rules:
        - Only run when CAF is allowed (_caf_allowed_now)
        - Only when AutoLP checkbox is ON
        - Only REGISTERED frames contribute (this function is called only from registered path)
        - Collect exactly N registered frames into a block
        - When the block reaches N, compute:
            (1) CAF (optical + stable) block stats
            (2) AOS_predicted (from CAF_stable mean/std block)
            (3) deltaLP_cmd = median(per-frame deltaLP)
          and send exactly ONE move to Kinesis via _request_lp_move_nonblocking.
        - Then RESET the block (no sliding windows).
        """
        # CAF-only gate (blocks R2LP, all rest/lock windows, pre-alignment modes)
        if not self._caf_allowed_now():
            return

        # Auto LP checkbox must be ON
        try:
            if not self.auto_lp_enabled.get():
                return
        except Exception:
            return

        if self.lp_stage is None:
            return

        # Read current LP from stage; fallback to GUI value
        lp_current_cm = self._get_lp_from_stage_cm()
        if lp_current_cm is None:
            try:
                lp_current_cm = float(LP_cm_gui)
            except Exception:
                return

        # Choose per-frame delta candidate (branch lock keeps sign consistent per subject)
        candidates = []  # list of (branch, delta)
        for branch, delta in (("+", float(delta_plus)), ("-", float(delta_minus))):
            if not np.isfinite(delta):
                continue
            if abs(delta) < float(self.lp_min_step_cm):
                continue
            candidates.append((branch, float(delta)))
        if not candidates:
            return

        if self.lp_branch_lock in ("+", "-"):
            candidates = [c for c in candidates if c[0] == self.lp_branch_lock]
            if not candidates:
                return
            branch, delta_sel = min(candidates, key=lambda c: abs(c[1]))
        else:
            branch, delta_sel = min(candidates, key=lambda c: abs(c[1]))
            self.lp_branch_lock = branch

        # Latest CAF values computed for this frame (set in _append_live_metrics)
        caf_opt = getattr(self, "_last_caf_opt", None)
        caf_stb = getattr(self, "_last_caf_stb", None)

        # Append to BLOCK buffers (registered-only)
        try:
            self._caf_block_frames.append(int(frame_number))
            self._caf_block_delta_lp.append(float(delta_sel))
            self._caf_block_caf_opt.append(float(caf_opt) if (caf_opt is not None and np.isfinite(caf_opt)) else float("nan"))
            self._caf_block_caf_stb.append(float(caf_stb) if (caf_stb is not None and np.isfinite(caf_stb)) else float("nan"))
            self._caf_block_reg_count += 1
        except Exception:
            return

        # Also store sample-level traceability (what was used)
        try:
            if self.autolp_samples_csv:
                with open(self.autolp_samples_csv, "a", newline="") as f:
                    csv.writer(f).writerow([
                        self._caf_block_id + 1,  # upcoming cmd id
                        int(frame_number),
                        f"{float(delta_sel):.6g}",
                        f"{float(caf_stb):.6g}" if (caf_stb is not None and np.isfinite(caf_stb)) else "",
                        f"{float(caf_opt):.6g}" if (caf_opt is not None and np.isfinite(caf_opt)) else "",
                    ])
        except Exception:
            pass

        # Determine N for this run
        try:
            N = int(self.caf_window_N)
        except Exception:
            N = 10
        if N <= 0:
            N = 10
        self.caf_block_N = N

        # Not enough registered frames for this block yet
        if self._caf_block_reg_count < N:
            return

        # BLOCK complete: compute AOS_predicted from CAF_stable block
        caf_stb_arr = np.array(self._caf_block_caf_stb, dtype=float)
        caf_stb_arr = caf_stb_arr[np.isfinite(caf_stb_arr)]
        caf_opt_arr = np.array(self._caf_block_caf_opt, dtype=float)
        caf_opt_arr = caf_opt_arr[np.isfinite(caf_opt_arr)]

        caf_stb_mean = float(np.mean(caf_stb_arr)) if caf_stb_arr.size else float("nan")
        caf_stb_std = float(np.std(caf_stb_arr, ddof=1)) if caf_stb_arr.size >= 2 else 0.0
        S_index = caf_stb_mean / (caf_stb_std + 1e-6) if np.isfinite(caf_stb_mean) else float("nan")

        # Read AOS_min/max from AOS window if available
        aos_min = 0.1
        aos_max = 1.0
        try:
            if (self.aos_win is not None) and (not self.aos_win.is_closed()):
                aos_min = float(self.aos_win.aos_min_var.get())
                aos_max = float(self.aos_win.aos_max_var.get())
        except Exception:
            aos_min, aos_max = 0.1, 1.0
        if aos_max < aos_min:
            aos_min, aos_max = aos_max, aos_min

        AOS_raw = S_index / (S_index + 1.0) if np.isfinite(S_index) else float("nan")
        AOS_pred = float(np.clip(AOS_raw, aos_min, aos_max)) if np.isfinite(AOS_raw) else float("nan")

        # deltaLP_cmd = median of per-frame deltas in this block
        dlp_arr = np.array(self._caf_block_delta_lp, dtype=float)
        dlp_arr = dlp_arr[np.isfinite(dlp_arr)]
        if dlp_arr.size == 0:
            # Reset and exit
            self._caf_block_frames.clear()
            self._caf_block_delta_lp.clear()
            self._caf_block_caf_opt.clear()
            self._caf_block_caf_stb.clear()
            self._caf_block_reg_count = 0
            return

        delta_cmd = float(np.median(dlp_arr))
        if (not np.isfinite(delta_cmd)) or (abs(delta_cmd) < float(self.lp_min_step_cm)):
            # Reset block, but no move
            self._caf_block_id += 1
            self._caf_block_frames.clear()
            self._caf_block_delta_lp.clear()
            self._caf_block_caf_opt.clear()
            self._caf_block_caf_stb.clear()
            self._caf_block_reg_count = 0
            return

        # Compute target LP
        cand_lp = float(lp_current_cm) + float(delta_cmd)
        cand_lp = max(self.lp_min_cm, min(self.lp_max_cm, cand_lp))

        # Respect LP reference and offset window
        try:
            max_off = float(self.lp_max_offset_cm.get())
        except Exception:
            max_off = 0.0
        try:
            lp_ref = float(self.lp_reference_cm.get())
        except Exception:
            lp_ref = None

        blocked_reason = ""
        move_sent = 0
        if lp_ref is not None and max_off > 0.0:
            if abs(cand_lp - lp_ref) > max_off:
                blocked_reason = "blocked_by_offset_window"
            else:
                move_sent = 1
        else:
            move_sent = 1

        # Log one row per command (this is your 9 rows for 90 frames)
        try:
            cmd_id = int(self._caf_block_id + 1)
            frame_start = int(self._caf_block_frames[0]) if self._caf_block_frames else ""
            frame_end = int(self._caf_block_frames[-1]) if self._caf_block_frames else int(frame_number)
            caf_opt_mean = float(np.mean(caf_opt_arr)) if caf_opt_arr.size else float("nan")
            if self.autolp_cmd_csv:
                with open(self.autolp_cmd_csv, "a", newline="") as f:
                    csv.writer(f).writerow([
                        cmd_id,
                        cmd_id,
                        frame_start,
                        frame_end,
                        N,
                        f"{float(lp_ref):.6g}" if (lp_ref is not None and np.isfinite(lp_ref)) else "",
                        f"{float(lp_current_cm):.6g}",
                        f"{float(delta_cmd):.6g}",
                        f"{float(cand_lp):.6g}",
                        f"{caf_opt_mean:.6g}" if np.isfinite(caf_opt_mean) else "",
                        f"{caf_stb_mean:.6g}" if np.isfinite(caf_stb_mean) else "",
                        f"{caf_stb_std:.6g}" if np.isfinite(caf_stb_std) else "",
                        f"{S_index:.6g}" if np.isfinite(S_index) else "",
                        f"{AOS_pred:.6g}" if np.isfinite(AOS_pred) else "",
                        int(move_sent),
                        blocked_reason,
                    ])
        except Exception:
            pass

        # Send move command (CAF-only, one per block)
        if move_sent == 1:
            self._request_lp_move_nonblocking(cand_lp)

        # Advance block id and RESET buffers (NO sliding window)
        self._caf_block_id += 1
        self._caf_block_frames.clear()
        self._caf_block_delta_lp.clear()
        self._caf_block_caf_opt.clear()
        self._caf_block_caf_stb.clear()
        self._caf_block_reg_count = 0


    def _handle_fluorescence_auto_lp(self, frame_number, mean_fluo):
        """Fluorescence-based Auto-LP pre-alignment.

        Runs for `fluo_auto_lp_frames` frames, moving LP by `fluo_auto_lp_step_mm`
        each accepted frame, searching for the LP that maximizes MeanFLUO.
        At the end, moves back to the best LP and sets it as LP reference.
        """
        # Is this mode enabled?
        try:
            if not self.fluo_auto_lp_enabled.get():
                return
        except Exception:
            return

        # Initialize Kinesis if needed
        if self.lp_stage is None:
            self._init_kinesis_lp()
            if self.lp_stage is None:
                return

        # Current LP from stage (fallbacks)
        lp_current = self._get_lp_from_stage_cm()
        if lp_current is None:
            try:
                if self.aos_win is not None and (not self.aos_win.is_closed()):
                    lp_current = float(self.aos_win.var_LP.get())
                else:
                    lp_current = 0.5
            except Exception:
                lp_current = 0.5

        # Initialize run on first call
        if not self._fluo_auto_lp_running:
            self._fluo_auto_lp_running = True
            self._fluo_auto_lp_start_frame = frame_number
            self._fluo_auto_lp_best_frame = frame_number
            self._fluo_auto_lp_best_mean_fluo = float(mean_fluo)
            self._fluo_auto_lp_best_lp_cm = lp_current
            self._fluo_auto_lp_direction = +1  # start moving in + direction
            self._log(
                f"[Fluo Auto-LP] Starting pre-alignment at frame {frame_number}, "
                f"LP={lp_current:.3f} cm, MeanFLUO={mean_fluo:.4f}"
            )
            return

        # Update best so far
        try:
            if np.isfinite(mean_fluo) and (mean_fluo > self._fluo_auto_lp_best_mean_fluo):
                self._fluo_auto_lp_best_mean_fluo = float(mean_fluo)
                self._fluo_auto_lp_best_frame = frame_number
                self._fluo_auto_lp_best_lp_cm = lp_current
        except Exception:
            pass

        # Check if we are done with the search
        try:
            max_frames = int(self.fluo_auto_lp_frames.get())
        except Exception:
            max_frames = 30
        if max_frames <= 0:
            max_frames = 30

        frames_elapsed = frame_number - (self._fluo_auto_lp_start_frame or frame_number)

        if frames_elapsed >= max_frames:
            # Finish search: move back to best LP and set as reference
            best_lp = self._fluo_auto_lp_best_lp_cm
            if best_lp is not None:
                self._log(
                    f"[Fluo Auto-LP] Finished search over {frames_elapsed} frames. "
                    f"Best MeanFLUO={self._fluo_auto_lp_best_mean_fluo:.4f} at "
                    f"frame {self._fluo_auto_lp_best_frame}, LP={best_lp:.3f} cm."
                )
                new_lp = self._move_stage_to_lp_cm(best_lp)
                if new_lp is not None:
                    # Also set this as LP reference for the rest of the session
                    try:
                        self.lp_reference_cm.set(new_lp)
                    except Exception:
                        self.lp_reference_cm = tk.DoubleVar(value=new_lp)
                    self._log(
                        f"[Fluo Auto-LP] LP reference updated to {new_lp:.3f} cm "
                        f"based on fluorescence optimization."
                    )

                    # Hold CAF/AOS processing for a short settle window at the best LP
                    try:
                        self._fluo_settle_remaining = int(self.fluo_auto_lp_settle_frames.get())
                    except Exception:
                        self._fluo_settle_remaining = 10
                    if self._fluo_settle_remaining > 0:
                        self._log(
                            f"[Fluo Auto-LP] Waiting {self._fluo_settle_remaining} frames at best LP before CAF/AOS processing."
                        )
            # Turn off this mode after one run
            self._fluo_auto_lp_running = False
            try:
                self.fluo_auto_lp_enabled.set(False)
            except Exception:
                pass
            return

        # If still searching: move one step
        try:
            step_mm = float(self.fluo_auto_lp_step_mm.get())
        except Exception:
            step_mm = 0.3
        if step_mm <= 0:
            step_mm = 0.3

        step_cm = step_mm / self.LP_MM_PER_CM  # 10 mm = 1 cm

        # Candidate next LP
        cand_lp = lp_current + self._fluo_auto_lp_direction * step_cm

        # Bounce off bounds [0,1] if needed
        if cand_lp < self.lp_min_cm or cand_lp > self.lp_max_cm:
            self._fluo_auto_lp_direction *= -1
            cand_lp = lp_current + self._fluo_auto_lp_direction * step_cm

        cand_lp = max(self.lp_min_cm, min(self.lp_max_cm, cand_lp))

        new_lp = self._move_stage_to_lp_cm(cand_lp)
        if new_lp is not None:
            self._log(
                f"[Fluo Auto-LP] frame {frame_number}: MeanFLUO={mean_fluo:.4f}, "
                f"moved LP to {new_lp:.3f} cm (step {step_mm:.2f} mm)."
            )


    # ===== R2LP: Time-based oscillatory sweep Auto-LP (starts on first accepted frame) =====
    def _r2lp_triangle_lp(self, t_s: float, lp_min: float, lp_max: float, cycle_time_s: float) -> float:
        """Triangle-wave LP between [lp_min, lp_max] with period=cycle_time_s."""
        if cycle_time_s <= 0:
            return lp_min
        frac = (t_s % cycle_time_s) / cycle_time_s
        # up for first half, down for second half
        u = (2.0 * frac) if (frac < 0.5) else (2.0 - 2.0 * frac)
        return lp_min + u * (lp_max - lp_min)

    def _handle_r2lp_time_sweep(self, frame_number: int, mean_fluo: float) -> None:
        """Run R2LP sweep if enabled. Lens motion starts ONLY after the first accepted frame."""
        try:
            if not self.r2lp_enabled.get():
                return
        except Exception:
            return

        # Ensure Kinesis is available
        if self.lp_stage is None:
            self._init_kinesis_lp()
            if self.lp_stage is None:
                return

        # Do not run together with legacy fluorescence Auto-LP
        try:
            if self.fluo_auto_lp_enabled.get():
                return
        except Exception:
            pass

        now = time.monotonic()

        # Start on FIRST accepted frame
        if not getattr(self, "_r2lp_running", False):
            self._r2lp_running = True
            self._r2lp_t0 = now
            self._r2lp_start_frame = frame_number
            self._r2lp_frames_collected = 0
            self._r2lp_samples = []
            self._r2lp_last_cmd_lp_cm = None
            self._r2lp_last_cmd_time = None
            self._r2lp_last_cmd_time = None
            self._log(f"[R2LP] Armed -> START at first frame={frame_number}. Beginning time-sweep (0↔1 cm).")

            # Prepare CSV header (once per run)
            if self.r2lp_csv and (not os.path.exists(self.r2lp_csv)):
                try:
                    with open(self.r2lp_csv, "w", newline="") as f:
                        csv.writer(f).writerow(["t_s", "frame", "LP_cm", "LP_mm", "MeanFLUO_raw", "MeanFLUO_lagged_used"])
                except Exception:
                    pass

        # Read LP (actual) - use cached readback to avoid blocking the frame loop
        lp_cm = self._get_lp_cached_cm()
        if lp_cm is None:
            lp_cm = self._get_lp_from_stage_cm()
        if lp_cm is None:
            try:
                if self.aos_win is not None and (not self.aos_win.is_closed()):
                    lp_cm = float(self.aos_win.var_LP.get())
            except Exception:
                lp_cm = None
        lp_mm = float(lp_cm) * self.LP_MM_PER_CM if (lp_cm is not None and np.isfinite(lp_cm)) else float("nan")


        # Record sample
        t_s = now - (self._r2lp_t0 if self._r2lp_t0 is not None else now)
        self._r2lp_frames_collected += 1
        mf_raw = float(mean_fluo)
        mf_lag = self._r2lp_prev_mean_fluo_raw
        # Update lag buffer for next frame
        self._r2lp_prev_mean_fluo_raw = mf_raw
        # Store both raw and lagged; lagged will be NaN for the first frame
        mf_lag_val = float(mf_lag) if (mf_lag is not None and np.isfinite(mf_lag)) else float("nan")
        self._r2lp_samples.append(
            {"t_s": float(t_s), "frame": int(frame_number), "lp_cm": lp_cm, "lp_mm": lp_mm,
             "mean_fluo_raw": mf_raw, "mean_fluo_lagged": mf_lag_val}
        )

        # Append to CSV
        try:
            if self.r2lp_csv:
                with open(self.r2lp_csv, "a", newline="") as f:
                    csv.writer(f).writerow([
                        f"{t_s:.3f}",
                        int(frame_number),
                        f"{lp_cm:.6g}" if (lp_cm is not None and np.isfinite(lp_cm)) else "",
                        f"{lp_mm:.6g}" if np.isfinite(lp_mm) else "",
                        f"{mf_raw:.6g}" if np.isfinite(mf_raw) else "",
                        f"{mf_lag_val:.6g}" if np.isfinite(mf_lag_val) else "",
                    ])
        except Exception:
            pass

        # Stop conditions
        try:
            max_frames = int(self.r2lp_max_frames.get())
        except Exception:
            max_frames = 30
        if max_frames <= 0:
            max_frames = 30

        try:
            sweep_time = float(self.r2lp_sweep_time_s.get())
        except Exception:
            sweep_time = 40.0
        if sweep_time <= 0:
            sweep_time = 40.0

        if (self._r2lp_frames_collected >= max_frames) or (t_s >= sweep_time):
            reason = "frames" if (self._r2lp_frames_collected >= max_frames) else "time"
            self._log(f"[R2LP] STOP ({reason}). Collected={self._r2lp_frames_collected}/{max_frames}, elapsed={t_s:.2f}/{sweep_time:.2f}s.")
            # Begin fail-safe stop pipeline:
            # 1) clear pending stage targets, 2) rest 10s, 3) compute LP_best (raw MeanFLUO rule),
            # 4) move to LP_best, 5) rest 5s, 6) enforce once (tol=0.5 mm), 7) auto-start CAF.
            self._r2lp_begin_stop_rest(reason=reason)
            return

        # Command next LP (time-based triangle wave)
        try:
            lp_min = float(self.r2lp_lp_min_cm.get())
            lp_max = float(self.r2lp_lp_max_cm.get())
            cycT = float(self.r2lp_cycle_time_s.get())
            thr = float(self.r2lp_move_threshold_cm.get())
        except Exception:
            lp_min, lp_max, cycT, thr = 0.0, 1.0, 24.08, 0.01

        # Safety clamp to configured bounds
        lp_min = max(self.lp_min_cm, min(self.lp_max_cm, lp_min))
        lp_max = max(self.lp_min_cm, min(self.lp_max_cm, lp_max))
        if lp_max < lp_min:
            lp_min, lp_max = lp_max, lp_min

        target_lp = float(self._r2lp_triangle_lp(t_s, lp_min, lp_max, cycT))

        # Reduce command spam: only move if target changed enough
        last_cmd = self._r2lp_last_cmd_lp_cm
        if (last_cmd is None) or (abs(target_lp - last_cmd) >= max(0.0, thr)):
            self._r2lp_last_cmd_lp_cm = target_lp
            # Non-blocking LP move request (rate-limited)
            now2 = time.monotonic()
            if (self._r2lp_last_cmd_time is None) or ((now2 - self._r2lp_last_cmd_time) >= self._r2lp_cmd_interval_s):
                self._r2lp_last_cmd_time = now2
                self._request_lp_move_nonblocking(target_lp)

    def _r2lp_begin_stop_rest(self, reason: str = "frames") -> None:
        """Fail-safe stop pipeline entrypoint.

        Sequence:
        1) STOP sweep (disable R2LP), 2) clear pending stage requests,
        3) rest R2LP_REST_AFTER_STOP_S, 4) compute LP_best (raw MeanFLUO rule + 2 mm prev rule),
        5) move to LP_best, 6) rest R2LP_REST_AFTER_LP_BEST_S, 7) enforcement window R2LP_ENFORCE_WINDOW_S
           with a single check (tol LP_BEST_TOL_MM) and at most one correction, 8) auto-start CAF.
        """
        # Stop R2LP sweep logic immediately
        self._r2lp_running = False
        try:
            self.r2lp_enabled.set(False)
        except Exception:
            pass

        # Clear any queued stage move so nothing can override LP_best
        self._clear_pending_lp_requests()

        # Cancel any previous scheduled callbacks
        for aid in (self._r2lp_after_id_stop_rest, self._lp_best_move_after_id, self._lp_best_after_id_settle, self._lp_best_after_id_enforce):
            if aid is not None:
                try:
                    self.after_cancel(aid)
                except Exception:
                    pass

        # Enter protected rest window after STOP
        self._r2lp_stop_rest_active = True
        self._r2lp_stop_rest_until = time.monotonic() + float(R2LP_REST_AFTER_STOP_S)
        self._log(f"[R2LP] Rest after STOP: {R2LP_REST_AFTER_STOP_S}s (fail-safe).")

        # Schedule end-of-rest callback (time-based, independent of frames)
        self._r2lp_after_id_stop_rest = self.after(int(R2LP_REST_AFTER_STOP_S * 1000), self._r2lp_after_stop_rest)

    def _r2lp_compute_lp_best(self):
        """Compute LP_best using ONLY raw MeanFLUO and LP, with your simple previous-LP rule."""
        samples = list(getattr(self, "_r2lp_samples", []) or [])
        if not samples:
            return None, None

        # Use mean_fluo_raw and lp_cm from the samples (order is acquisition order)
        lps = []
        fls = []
        frames = []
        for r in samples:
            try:
                lp = r.get("lp_cm", None)
                mf = r.get("mean_fluo_raw", None)
                fr = r.get("frame", None)
                if lp is None or (not np.isfinite(lp)):
                    continue
                if mf is None or (not np.isfinite(mf)):
                    continue
                lps.append(float(lp))
                fls.append(float(mf))
                frames.append(int(fr) if fr is not None else None)
            except Exception:
                continue

        if not fls:
            return None, None

        # Brightest frame index (k in 0-based)
        k = int(np.argmax(np.array(fls, dtype=float)))
        lp_k = float(lps[k])
        lp_prev = float(lps[k - 1]) if (k >= 1) else lp_k
        delta_mm = abs(lp_k - lp_prev) * self.LP_MM_PER_CM
        lp_best = lp_prev if (delta_mm <= float(LP_PREV_RULE_MM)) else lp_k

        # For logging
        try:
            fmax = float(fls[k])
        except Exception:
            fmax = None
        return lp_best, {
            "k_index": k,
            "frame": frames[k] if frames else None,
            "mean_fluo_max": fmax,
            "lp_k": lp_k,
            "lp_prev": lp_prev,
            "delta_mm": delta_mm,
            "lp_best": lp_best,
        }

    def _r2lp_after_stop_rest(self):
        """End of REST #1. Compute LP_best and start moving to it."""
        self._r2lp_after_id_stop_rest = None
        self._r2lp_stop_rest_active = False

        lp_best, info = self._r2lp_compute_lp_best()
        if lp_best is None:
            self._log("[R2LP] LP_best not found (no valid samples). R2LP disabled.")
            return

        self._lp_best_cm = float(lp_best)
        self._lp_best_enforce_done = False
        self._lp_best_enforce_corrected_once = False

        # ===== CAF-windowed AutoLP control (registered frames only) =====
        # CAF must command AutoLP only after it has a full window of N registered frames at LP_best.
        self.caf_window_N = 10
        self._caf_reg_frame_count = 0
        self._caf_delta_buffer = deque(maxlen=self.caf_window_N)
        self._caf_autolp_last_cmd_time = None
        self._caf_autolp_cmd_interval_s = 1.0

        if info is not None:
            fr = info.get("frame", None)
            self._log(
                f"[R2LP] LP_best computed (raw MeanFLUO): brightest_frame={fr}, "
                f"MeanFLUO_max={info.get('mean_fluo_max', float('nan')):.6g}, "
                f"LPk={info.get('lp_k', float('nan')):.6f} cm, "
                f"LPprev={info.get('lp_prev', float('nan')):.6f} cm, "
                f"dLP={info.get('delta_mm', float('nan')):.3f} mm, "
                f"LP_best={self._lp_best_cm:.6f} cm"
            )

        # Move to LP_best (non-blocking)
        self._clear_pending_lp_requests()
        self._lp_best_move_started = True
        self._request_lp_move_nonblocking(self._lp_best_cm)
        self._log(f"[R2LP] Moving lens to LP_best {self._lp_best_cm:.6f} cm...")

        # Poll until LP_best is reached (time-based)
        self._lp_best_move_after_id = self.after(200, self._r2lp_poll_lp_best_reached)

    def _r2lp_poll_lp_best_reached(self):
        """Poll stage position until it is close to LP_best, then start settle rest."""
        self._lp_best_move_after_id = None
        if self._lp_best_cm is None:
            return

        lp_now = self._get_lp_cached_cm()
        if lp_now is None:
            lp_now = self._get_lp_from_stage_cm()

        if lp_now is None or (not np.isfinite(lp_now)):
            self._lp_best_move_after_id = self.after(200, self._r2lp_poll_lp_best_reached)
            return

        # Consider reached if within 0.1 mm (0.01 cm)
        if abs(float(lp_now) - float(self._lp_best_cm)) <= 0.01:
            self._lp_best_move_started = False
            self._log(f"[R2LP] Reached LP_best {self._lp_best_cm:.6f} cm. Rest {R2LP_REST_AFTER_LP_BEST_S}s for settling.")
            self._lp_best_settle_active = True
            self._lp_best_settle_until = time.monotonic() + float(R2LP_REST_AFTER_LP_BEST_S)
            self._lp_best_after_id_settle = self.after(int(R2LP_REST_AFTER_LP_BEST_S * 1000), self._r2lp_after_lp_best_settle)
            return

        # keep polling
        self._lp_best_move_after_id = self.after(200, self._r2lp_poll_lp_best_reached)

    def _r2lp_after_lp_best_settle(self):
        """End of REST #2. Start enforcement window."""
        self._lp_best_after_id_settle = None
        self._lp_best_settle_active = False

        self._log(f"[R2LP] LP_best enforce window: {R2LP_ENFORCE_WINDOW_S}s (single check, tol={LP_BEST_TOL_MM} mm).")
        self._lp_best_enforce_active = True
        self._lp_best_enforce_until = time.monotonic() + float(R2LP_ENFORCE_WINDOW_S)
        self._lp_best_after_id_enforce = self.after(int(R2LP_ENFORCE_WINDOW_S * 1000), self._r2lp_after_enforce_window)

    def _r2lp_after_enforce_window(self):
        """End of enforcement window. Perform ONE check; at most ONE corrective move; then auto-start CAF."""
        self._lp_best_after_id_enforce = None
        self._lp_best_enforce_active = False

        if self._lp_best_cm is None:
            return

        lp_now = self._get_lp_cached_cm()
        if lp_now is None:
            lp_now = self._get_lp_from_stage_cm()

        if lp_now is None or (not np.isfinite(lp_now)):
            lp_now = float(self._lp_best_cm)

        delta_mm = abs(float(lp_now) - float(self._lp_best_cm)) * self.LP_MM_PER_CM

        if (delta_mm > float(LP_BEST_TOL_MM)) and (not self._lp_best_enforce_corrected_once):
            self._lp_best_enforce_corrected_once = True
            self._log(
                f"[WARNING] LP drift detected after LP_best settle. "
                f"dLP={delta_mm:.3f} mm > {LP_BEST_TOL_MM} mm. Reasserting LP_best ONCE."
            )
            self._clear_pending_lp_requests()
            self._request_lp_move_nonblocking(float(self._lp_best_cm))
            # Wait a short moment for the corrective move to complete, then finalize
            self.after(1000, self._r2lp_finalize_and_start_caf)
            return

        self._r2lp_finalize_and_start_caf()

    def _r2lp_finalize_and_start_caf(self):
        """Set LP reference and allow CAF to run (auto-start behavior stays unchanged)."""
        if self._lp_best_cm is None:
            return

        # Set LP reference to LP_best (authoritative)
        try:
            self.lp_reference_cm.set(float(self._lp_best_cm))
        except Exception:
            self.lp_reference_cm = tk.DoubleVar(value=float(self._lp_best_cm))

        # Ensure no pending moves can override
        self._clear_pending_lp_requests()

        # Reset CAF window buffers so AutoLP commands start only after N registered frames
        try:
            self._caf_reg_count = 0
            self._caf_delta_buffer.clear()
            self._caf_autolp_last_cmd_t = None
        except Exception:
            pass

        # Unblock CAF (CAF auto-runs in the existing pipeline)
        self._lp_best_enforce_done = True
        self._log(f"[R2LP] LP_best locked at {float(self._lp_best_cm):.6f} cm. CAF auto-start enabled.")

    def _build_ui(self):
        root = ttk.Frame(self, padding=12)
        root.pack(fill=tk.BOTH, expand=True)

        # Author and contact details displayed in the main CAF window.
        ttk.Label(
            root,
            text=(
                "Atul Kumar Dubey, Ph.D. | Beckman Postdoctoral Fellow\n"
                "University of California, Irvine (UCI)\n"
                "UCI: atulkumd@hs.uci.edu | Gmail: atuldubey413@gmail.com"
            ),
            justify=tk.LEFT,
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 10))

        f_paths = ttk.LabelFrame(root, text="Folders")
        f_paths.pack(fill=tk.X, pady=(0, 10))
        self._row_browse(
            f_paths,
            "Session Root (auto-discovers SLO/FLUO):",
            self.session_root,
        )
        self._row_browse(
            f_paths,
            "Output Root (creates SLO / FLUO / aligned_*):",
            self.output_root,
        )

        f_opts = ttk.LabelFrame(root, text="TXT->PNG Options")
        f_opts.pack(fill=tk.X, pady=(0, 10))
        r1 = ttk.Frame(f_opts)
        r1.pack(fill=tk.X, padx=8, pady=6)
        ttk.Label(r1, text="Clip low %:").pack(side=tk.LEFT)
        ttk.Entry(r1, textvariable=self.clip_low_var, width=6).pack(
            side=tk.LEFT, padx=(6, 18)
        )
        ttk.Label(r1, text="Clip high %:").pack(side=tk.LEFT)
        ttk.Entry(r1, textvariable=self.clip_high_var, width=6).pack(
            side=tk.LEFT, padx=(6, 18)
        )
        ttk.Checkbutton(
            r1, text="Invert grayscale", variable=self.invert_var
        ).pack(side=tk.LEFT, padx=(6, 18))
        ttk.Checkbutton(
            r1,
            text="Overwrite if file exists",
            variable=self.overwrite_var,
        ).pack(side=tk.LEFT, padx=(6, 18))

        r2 = ttk.Frame(f_opts)
        r2.pack(fill=tk.X, padx=8, pady=(0, 8))
        ttk.Label(r2, text="Poll interval (ms):").pack(side=tk.LEFT)
        ttk.Spinbox(
            r2,
            from_=100,
            to=10000,
            increment=100,
            textvariable=self.poll_ms,
            width=8,
        ).pack(side=tk.LEFT, padx=(6, 18))

        f_reg = ttk.LabelFrame(root, text="Registration")
        f_reg.pack(fill=tk.X, pady=(0, 10))
        g = ttk.Frame(f_reg)
        g.pack(fill=tk.X, padx=8, pady=6)
        ttk.Label(g, text="Start aligning from index ≥").grid(
            row=0, column=0, sticky="e"
        )
        ttk.Spinbox(
            g,
            from_=1,
            to=100000,
            textvariable=self.align_start_idx,
            width=8,
        ).grid(row=0, column=1, padx=(6, 18))
        ttk.Label(g, text="NCC ≥").grid(row=0, column=2, sticky="e")
        ttk.Entry(g, textvariable=self.ncc_var, width=6).grid(row=0, column=3)
        ttk.Label(g, text="Max rot (deg)").grid(row=0, column=4, sticky="e")
        ttk.Entry(g, textvariable=self.maxrot_var, width=6).grid(row=0, column=5)
        ttk.Label(g, text="Max shift (px)").grid(row=0, column=6, sticky="e")
        ttk.Entry(g, textvariable=self.maxshift_var, width=6).grid(
            row=0, column=7
        )
        ttk.Label(g, text="Scale [lo,hi]").grid(row=0, column=8, sticky="e")
        ttk.Entry(g, textvariable=self.scale_lo_var, width=6).grid(
            row=0, column=9
        )
        ttk.Entry(g, textvariable=self.scale_hi_var, width=6).grid(
            row=0, column=10
        )

        rref = ttk.Frame(f_reg)
        rref.pack(fill=tk.X, padx=8, pady=6)
        ttk.Checkbutton(
            rref,
            text="Save aligned SLO/FLUO for EVERY frame",
            variable=self.save_all_var,
        ).pack(side=tk.LEFT, padx=(0, 18))
        ttk.Checkbutton(
            rref,
            text="Disable blink/NCC/rot/shift/scale gates (register all)",
            variable=self.disable_gates_var,
        ).pack(side=tk.LEFT, padx=(0, 18))
        ttk.Checkbutton(
            rref,
            text="Also save 16-bit aligned frames",
            variable=self.save_16bit_var,
        ).pack(side=tk.LEFT)

        f_sum = ttk.LabelFrame(root, text="Live Summaries")
        f_sum.pack(fill=tk.X, pady=(0, 10))
        rsum = ttk.Frame(f_sum)
        rsum.pack(fill=tk.X, padx=8, pady=6)
        ttk.Label(
            rsum, text="Update mean/median/std every N aligned frames:"
        ).pack(side=tk.LEFT)
        ttk.Spinbox(
            rsum, from_=1, to=120, textvariable=self.sum_interval, width=6
        ).pack(side=tk.LEFT, padx=(6, 18))
        ttk.Label(rsum, text="FLUO block size (frames):").pack(side=tk.LEFT, padx=(12, 4))
        ttk.Spinbox(
            rsum, from_=1, to=1000, textvariable=self.block_size, width=6
        ).pack(side=tk.LEFT, padx=(4, 18))
        ttk.Label(
            rsum, text="Hotkey: press R to set current SLO as new reference"
        ).pack(side=tk.LEFT)

        f_plotctl = ttk.LabelFrame(root, text="Live Mean + Displacement (Pop-out)")
        f_plotctl.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(
            f_plotctl,
            text=(
                "Before Start Live, click Open Live Mean Window and Open Live AOS Window.\n"
                "Keep both windows open during processing. CAF/AOS calculations require the AOS window."
            ),
            justify=tk.LEFT,
            anchor="w",
            foreground="#8A3B00",
            wraplength=1100,
        ).pack(fill=tk.X, padx=8, pady=(6, 2))
        p1 = ttk.Frame(f_plotctl)
        p1.pack(fill=tk.X, padx=8, pady=6)
        ttk.Checkbutton(
            p1, text="Enable live update", variable=self.enable_plot
        ).pack(side=tk.LEFT)
        ttk.Label(p1, text="Update every N accepted frames:").pack(
            side=tk.LEFT, padx=(12, 4)
        )
        ttk.Spinbox(
            p1,
            from_=1,
            to=50,
            textvariable=self.plot_update_every,
            width=6,
        ).pack(side=tk.LEFT)
        ttk.Button(
            p1, text="Open Live Mean Window", command=self._open_mean_window
        ).pack(side=tk.LEFT, padx=12)
        ttk.Button(
            p1, text="Open Live AOS Window", command=self._open_aos_window
        ).pack(side=tk.LEFT, padx=12)
        ttk.Label(p1, text="g(M) window:").pack(side=tk.LEFT, padx=(12, 4))
        self.gm_window = tk.IntVar(value=5)
        ttk.Spinbox(
            p1, from_=1, to=99, textvariable=self.gm_window, width=4
        ).pack(side=tk.LEFT)
        ttk.Checkbutton(
            p1, text="Auto LP (Kinesis, min |ΔLP|)", variable=self.auto_lp_enabled
        ).pack(side=tk.LEFT, padx=(12, 4))
        # LP offset and reference controls
        ttk.Label(p1, text="LP offset (±cm):").pack(side=tk.LEFT, padx=(12, 4))
        ttk.Spinbox(
            p1, from_=0.0, to=0.5, increment=0.01, textvariable=self.lp_max_offset_cm, width=6
        ).pack(side=tk.LEFT)
        ttk.Button(
            p1, text="Set LP reference", command=self._set_lp_reference_from_stage
        ).pack(side=tk.LEFT, padx=(8, 4))

        # Fluorescence-based Auto-LP (pre-alignment) controls
        p2 = ttk.Frame(f_plotctl)
        p2.pack(fill=tk.X, padx=8, pady=(4, 6))

        ttk.Checkbutton(
            p2,
            text="Fluorescence Auto-LP (pre-alignment)",
            variable=self.fluo_auto_lp_enabled
        ).pack(side=tk.LEFT)

        ttk.Label(p2, text="Frames for search:").pack(side=tk.LEFT, padx=(12, 4))
        ttk.Spinbox(
            p2,
            from_=5,
            to=200,
            textvariable=self.fluo_auto_lp_frames,
            width=6
        ).pack(side=tk.LEFT)

        ttk.Label(p2, text="LP step (mm/frame):").pack(side=tk.LEFT, padx=(12, 4))
        ttk.Spinbox(
            p2,
            from_=0.05,
            to=1.0,
            increment=0.05,
            textvariable=self.fluo_auto_lp_step_mm,
            width=6
        ).pack(side=tk.LEFT)


        ttk.Label(p2, text="CAF wait after best LP (frames):").pack(side=tk.LEFT, padx=(12, 4))
        ttk.Spinbox(
            p2,
            from_=0,
            to=200,
            textvariable=self.fluo_auto_lp_settle_frames,
            width=6
        ).pack(side=tk.LEFT)


        # R2LP time-sweep Auto-LP (pre-alignment) controls (starts on first accepted frame)
        p3 = ttk.Frame(f_plotctl)
        p3.pack(fill=tk.X, padx=8, pady=(0, 6))

        ttk.Checkbutton(
            p3,
            text="R2LP Time Sweep Auto-LP (starts on 1st frame)",
            variable=self.r2lp_enabled
        ).pack(side=tk.LEFT)

        ttk.Label(p3, text="Total sweep time (s):").pack(side=tk.LEFT, padx=(12, 4))
        ttk.Spinbox(
            p3,
            from_=1,
            to=300,
            increment=1,
            textvariable=self.r2lp_sweep_time_s,
            width=6
        ).pack(side=tk.LEFT)

        ttk.Label(p3, text="Max frames:").pack(side=tk.LEFT, padx=(12, 4))
        ttk.Spinbox(
            p3,
            from_=1,
            to=200,
            increment=1,
            textvariable=self.r2lp_max_frames,
            width=6
        ).pack(side=tk.LEFT)

        ttk.Label(p3, text="LP bin (cm):").pack(side=tk.LEFT, padx=(12, 4))
        ttk.Spinbox(
            p3,
            from_=0.001,
            to=0.05,
            increment=0.001,
            textvariable=self.r2lp_lp_bin_cm,
            width=7
        ).pack(side=tk.LEFT)

        ttk.Label(p3, text="CAF wait after R2LP (frames):").pack(side=tk.LEFT, padx=(12, 4))
        ttk.Spinbox(
            p3,
            from_=0,
            to=200,
            increment=1,
            textvariable=self.r2lp_settle_frames,
            width=6
        ).pack(side=tk.LEFT)

        ttk.Label(p3, text="Cycle ≈24.08 s (auto)").pack(side=tk.LEFT, padx=(12, 0))

        # Live LP readout (always visible even if status bar is near bottom)
        self.lp_live_top = ttk.Label(p3, text="LP: -- mm", anchor="e")
        self.lp_live_top.pack(side=tk.RIGHT, padx=(8, 0))

        f_ctrl = ttk.Frame(root)
        f_ctrl.pack(fill=tk.X, pady=(0, 10))
        self.btn_start = ttk.Button(f_ctrl, text="Start Live", command=self.start)
        self.btn_stop = ttk.Button(f_ctrl, text="Stop", command=self.stop)
        self.btn_start.pack(side=tk.LEFT)
        self.btn_stop.pack(side=tk.LEFT, padx=8)

        f_lp = ttk.Frame(root)
        f_lp.pack(fill=tk.BOTH, expand=True)
        self.progress = ttk.Progressbar(f_lp, mode="indeterminate")
        self.progress.pack(fill=tk.X)
        self.log = tk.Text(f_lp, height=12, wrap="word")
        self.log.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        self.log.configure(state=tk.DISABLED)

        f_prev = ttk.Frame(root)
        f_prev.pack(fill=tk.X)
        self.prev_raw = self._preview_block(f_prev, "Latest RAW (SLO | FLUO)")
        self.prev_algn = self._preview_block(f_prev, "Latest ALIGNED (SLO | FLUO)")
        self.prev_fluo_sum = self._preview_block(
            f_prev, "Live FLUO Summaries (mean | std)"
        )

        self.status_frame = ttk.Frame(self)
        self.status_frame.pack(fill=tk.X, side=tk.BOTTOM)
        self.statusbar = ttk.Label(self.status_frame, text="Ready", anchor="w")
        self.statusbar.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.lp_status = ttk.Label(self.status_frame, text="LP: -- mm", anchor="e")
        self.lp_status.pack(side=tk.RIGHT)

    def _open_mean_window(self):
        if self.mean_win is None or self.mean_win.is_closed():
            self.mean_win = LiveMeanWindow(self)
        else:
            try:
                self.mean_win.lift()
            except Exception:
                self.mean_win = LiveMeanWindow(self)

    def _open_aos_window(self):
        if self.aos_win is None or self.aos_win.is_closed():
            self.aos_win = LiveAOSWindow(self)
            if self.l2_csv:
                self.aos_win.l2_csv = self.l2_csv
        else:
            try:
                self.aos_win.lift()
            except Exception:
                self.aos_win = LiveAOSWindow(self)
                if self.l2_csv:
                    self.aos_win.l2_csv = self.l2_csv

    def _preview_block(self, parent, title):
        lf = ttk.LabelFrame(parent, text=title)
        lf.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))
        grid = ttk.Frame(lf)
        grid.pack(padx=8, pady=8)
        labels = []
        for i in range(2):
            lbl = ttk.Label(grid)
            lbl.grid(row=0, column=i, padx=6)
            labels.append(lbl)
        return {"frame": lf, "labels": labels}

    def _row_browse(self, parent, label, var):
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, padx=8, pady=4)
        ttk.Label(row, text=label).pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=var).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=8
        )
        ttk.Button(
            row, text="Browse…", command=lambda v=var: self._browse_dir(v)
        ).pack(side=tk.LEFT)

    def _browse_dir(self, var):
        d = filedialog.askdirectory(title="Select folder")
        if d:
            var.set(d)

    def start(self):
        sess = self.session_root.get().strip()
        out_root = self.output_root.get().strip()
        if not sess or not os.path.isdir(sess):
            messagebox.showerror(APP_TITLE, "Please choose a valid Session Root folder.")
            return
        if not out_root:
            messagebox.showerror(APP_TITLE, "Please choose an Output Root folder.")
            return
        ensure_dir(out_root)
        self.out_slo = os.path.join(out_root, "SLO")
        ensure_dir(self.out_slo)
        self.out_fluo = os.path.join(out_root, "FLUO")
        ensure_dir(self.out_fluo)
        self.aligned_slo = os.path.join(out_root, "aligned_SLO")
        ensure_dir(self.aligned_slo)
        self.aligned_fluo = os.path.join(out_root, "aligned_FLUO")
        ensure_dir(self.aligned_fluo)
        self.aligned_slo_16 = os.path.join(out_root, "aligned_SLO_16bit")
        ensure_dir(self.aligned_slo_16)
        self.aligned_fluo_16 = os.path.join(out_root, "aligned_FLUO_16bit")
        ensure_dir(self.aligned_fluo_16)

        self.metrics_csv = os.path.join(out_root, "live_transforms_and_metrics.csv")
        self.mean_csv = os.path.join(out_root, "mean_signal_live.csv")
        self.lp_mean_csv = os.path.join(out_root, "lp_mean_signal_live.csv")
        self.mean_norm_csv = os.path.join(out_root, "mean_signal_live_normalized.csv")
        self.disp_csv = os.path.join(out_root, "displacement_results_live.csv")
        self.fm_csv = os.path.join(out_root, "fM_live.csv")
        self.gm_csv = os.path.join(out_root, "gM_live.csv")
        self.alpha_csv = os.path.join(out_root, "alpha_values.csv")
        self.sigma_csv = os.path.join(out_root, "sigma_values.csv")
        self.caf_csv = os.path.join(out_root, "CAF_live.csv")
        self.aos_live_csv = os.path.join(out_root, "AOS_live.csv")
        self.l2_csv = os.path.join(out_root, "L2_live.csv")

        # BLOCK-CAF AutoLP movement logs
        self.autolp_cmd_csv = os.path.join(out_root, "AutoLP_LensMove_Commands.csv")
        self.autolp_samples_csv = os.path.join(out_root, "AutoLP_LensMove_SamplesUsed.csv")


        # BLOCK-CAF AutoLP: files that store ONLY lens-move data (1 row per command)
        self.autolp_cmd_csv = os.path.join(out_root, 'AutoLP_LensMove_Commands.csv')
        self.autolp_samples_csv = os.path.join(out_root, 'AutoLP_LensMove_SamplesUsed.csv')

        # R2LP sweep CSV (LP vs MeanFLUO during time-sweep)
        self.r2lp_csv = os.path.join(out_root, "R2LP_time_sweep.csv")
        if not os.path.exists(self.r2lp_csv):
            try:
                with open(self.r2lp_csv, "w", newline="") as f:
                    csv.writer(f).writerow(["t_s", "frame", "LP_cm", "LP_mm", "MeanFLUO_raw", "MeanFLUO_lagged_used"])
            except Exception:
                pass

        # L2 CSV: full geometry + LP-shift deltas
        if not os.path.exists(self.l2_csv):
            with open(self.l2_csv, "w", newline="") as f:
                csv.writer(f).writerow([
                    "frame",
                    "L1_cm",
                    "L1_prime_cm",
                    "Lmax_cm",
                    "Lmax_prime_cm",
                    "L2_plus_cm",
                    "L2_plus_prime_cm",
                    "L2_minus_cm",
                    "L2_minus_prime_cm",
                    "Delta_L2_plus_minus_L1_cm",
                    "Delta_L2_minus_minus_L1_cm",
                ])

        if not os.path.exists(self.metrics_csv):
            with open(self.metrics_csv, "w", newline="") as f:
                csv.writer(f).writerow(
                    [
                        "frame",
                        "method",
                        "ecc_cc",
                        "ncc_before",
                        "ncc_after",
                        "accepted",
                        "tx",
                        "ty",
                        "rot_deg",
                        "scale",
                    ]
                )
        if not os.path.exists(self.mean_csv):
            with open(self.mean_csv, "w", newline="") as f:
                csv.writer(f).writerow(["frame", "MeanSLO", "MeanFLUO"])
        if not os.path.exists(self.lp_mean_csv):
            with open(self.lp_mean_csv, "w", newline="") as f:
                csv.writer(f).writerow(["frame", "LP_cm", "LP_mm", "MeanSLO_raw", "MeanFLUO_raw"])
        if not os.path.exists(self.mean_norm_csv):
            with open(self.mean_norm_csv, "w", newline="") as f:
                csv.writer(f).writerow(
                    ["frame", "MeanSLO_norm", "MeanFLUO_norm"]
                )
        if not os.path.exists(self.disp_csv):
            with open(self.disp_csv, "w", newline="") as f:
                csv.writer(f).writerow(["frame", "x_minus_x0"])
        if not os.path.exists(self.fm_csv):
            with open(self.fm_csv, "w", newline="") as f:
                csv.writer(f).writerow(["frame", "fM"])
        if not os.path.exists(self.gm_csv):
            with open(self.gm_csv, "w", newline="") as f:
                csv.writer(f).writerow(["frame", "gM"])
        if not os.path.exists(self.alpha_csv):
            with open(self.alpha_csv, "w", newline="") as f:
                csv.writer(f).writerow(["frame", "alpha_img", "alpha_csv"])
        if not os.path.exists(self.sigma_csv):
            with open(self.sigma_csv, "w", newline="") as f:
                csv.writer(f).writerow(
                    ["frame", "sigma_mean_abs", "sigma_std"]
                )
        if not os.path.exists(self.caf_csv):
            with open(self.caf_csv, "w", newline="") as f:
                csv.writer(f).writerow(
                    ["frame", "CAF_optical", "CAF_stable"]
                )
        if not os.path.exists(self.aos_live_csv):
            with open(self.aos_live_csv, "w", newline="") as f:
                csv.writer(f).writerow(["frame", "AOS_live", "AOS_predicted"])

        # One row per AutoLP move command (so for 90 registered frames and N=10, you get 9 rows)
        if self.autolp_cmd_csv and (not os.path.exists(self.autolp_cmd_csv)):
            try:
                with open(self.autolp_cmd_csv, "w", newline="" ) as f:
                    csv.writer(f).writerow([
                        "cmd_id",
                        "block_id",
                        "frame_start",
                        "frame_end",
                        "N_registered_used",
                        "LP_best_cm",
                        "LP_before_cm",
                        "deltaLP_cmd_cm",
                        "LP_target_cm",
                        "CAF_optical_mean",
                        "CAF_stable_mean",
                        "CAF_stable_std",
                        "S_index",
                        "AOS_predicted",
                        "move_sent",
                        "blocked_reason",
                    ])
            except Exception:
                pass

        # N rows per command (stores the samples used to compute the command)
        if self.autolp_samples_csv and (not os.path.exists(self.autolp_samples_csv)):
            try:
                with open(self.autolp_samples_csv, "w", newline="" ) as f:
                    csv.writer(f).writerow([
                        "next_cmd_id",
                        "frame",
                        "deltaLP_frame_cm",
                        "CAF_stable_frame",
                        "CAF_optical_frame",
                    ])
            except Exception:
                pass

        # AutoLP command truth table: exactly 1 row per move command
        if self.autolp_cmd_csv and (not os.path.exists(self.autolp_cmd_csv)):
            try:
                with open(self.autolp_cmd_csv, 'w', newline='') as f:
                    csv.writer(f).writerow([
                        'cmd_id',
                        'frame_start',
                        'frame_end',
                        'N_registered_used',
                        'LP_best_cm',
                        'LP_before_cm',
                        'deltaLP_cmd_cm',
                        'LP_target_cm',
                        'CAF_stable_mean_block',
                        'CAF_stable_std_block',
                        'S_index_block',
                        'AOS_predicted_block',
                        'move_sent',
                    ])
            except Exception:
                pass

        # AutoLP samples used: N rows per command, allowing full reconstruction
        if self.autolp_samples_csv and (not os.path.exists(self.autolp_samples_csv)):
            try:
                with open(self.autolp_samples_csv, 'w', newline='') as f:
                    csv.writer(f).writerow([
                        'cmd_id',
                        'frame',
                        'deltaLP_frame_cm',
                        'CAF_optical_frame',
                        'CAF_stable_frame',
                    ])
            except Exception:
                pass

        
        # Reset geometry-based auto LP state each run
        self.lp_branch_lock = None
        try:
            self.auto_lp_enabled.set(self.auto_lp_enabled.get())
        except Exception:
            pass

        # Reset fluorescence Auto-LP internal state each run
        self._fluo_auto_lp_running = False
        self._fluo_auto_lp_start_frame = None
        self._fluo_auto_lp_best_frame = None
        self._fluo_auto_lp_best_mean_fluo = float("-inf")
        self._fluo_auto_lp_best_lp_cm = None
        self._fluo_auto_lp_direction = +1


        self._fluo_settle_remaining = 0
        # Reset R2LP sweep internal state each run
        self._r2lp_running = False
        self._r2lp_t0 = None
        self._r2lp_start_frame = None
        self._r2lp_frames_collected = 0
        self._r2lp_samples = []
        self._r2lp_prev_mean_fluo_raw = None
        self._r2lp_last_cmd_lp_cm = None
        self._r2lp_last_cmd_time = None

        # If R2LP is enabled, disable legacy fluorescence Auto-LP to avoid conflicts
        try:
            if self.r2lp_enabled.get():
                self.fluo_auto_lp_enabled.set(False)
        except Exception:
            pass

        # Initialize Kinesis LP stage (optional)
        self._init_kinesis_lp()

        # After homing, move lens to current LP reference (if defined)
        try:
            lp_ref = float(self.lp_reference_cm.get())
        except Exception:
            lp_ref = None
        if lp_ref is not None and 0.0 <= lp_ref <= 1.0:
            self._log(f"[Kinesis] Moving lens to LP reference {lp_ref:.3f} cm.")
            self._move_stage_to_lp_cm(lp_ref)

# pass L2 CSV path into AOS window if open
        if self.aos_win is not None and not self.aos_win.is_closed():
            self.aos_win.l2_csv = self.l2_csv

        self.frame_counter = 0
        self.frames.clear()
        self.mean_slo_list.clear()
        self.mean_fluo_list.clear()
        self.disp_frames.clear()
        self.disp_values.clear()
        self.x0 = None
        self._points_since_plot = 0
        self.fm_frames.clear()
        self.fm_values.clear()
        self.gm_frames.clear()
        self.gm_values.clear()
        self.gm_last_written_frame = 0
        self.caf_frames.clear()
        self.caf_optical_vals.clear()
        self.caf_stable_vals.clear()

        # Reset BLOCK-CAF AutoLP state
        self._caf_block_id = 0
        self._caf_block_reg_count = 0
        self._caf_block_frames = []
        self._caf_block_delta_lp = []
        self._caf_block_caf_opt = []
        self._caf_block_caf_stb = []
        self._last_caf_opt = None
        self._last_caf_stb = None

        # Reset BLOCK-CAF accumulators each run
        try:
            self._reset_caf_block()
            self._caf_block_id = 0
        except Exception:
            pass
        # Reset FLUO block storage
        self.block_fluo_stack = []
        self.block_index = 0

        try:
            self.clip_lo = self._parse_pct(self.clip_low_var.get())
            self.clip_hi = self._parse_pct(self.clip_high_var.get())
            if (
                self.clip_lo is not None
                and self.clip_hi is not None
                and self.clip_lo >= self.clip_hi
            ):
                raise ValueError("Clip low % must be < high %.")
            self.invert = self.invert_var.get()
            self.overwrite = self.overwrite_var.get()
        except Exception as e:
            messagebox.showerror(
                APP_TITLE, f"Invalid clipping settings\n{e}"
            )
            return

        self.running = True
        self.progress.start(10)
        self._update_buttons()
        self._log("Live started…")
        self._tick()

    def stop(self):
        self.running = False
        if self.after_id is not None:
            try:
                self.after_cancel(self.after_id)
            except Exception:
                pass
            self.after_id = None
        self.progress.stop()
        self._update_buttons()
        self._stop_lp_worker()
        self._stop_lp_readback_thread()
        self._log("Stopped.")
        self.statusbar.configure(text="Stopped")

    def _update_buttons(self):
        self.btn_start.configure(state=tk.DISABLED if self.running else tk.NORMAL)
        self.btn_stop.configure(state=tk.NORMAL if self.running else tk.DISABLED)

    def _parse_pct(self, s):
        s = s.strip()
        if not s:
            return None
        v = float(s)
        if not (0.0 <= v <= 100.0):
            raise ValueError("Percent must be in [0,100].")
        return v

    def _tick(self):
        if not self.running:
            return
        try:
            self._discover_and_convert()
            self._try_align_new_pairs()
        except Exception as e:
            self._log(f"[ERROR] {e}")
        finally:
            self.after_id = self.after(int(self.poll_ms.get()), self._tick)

    def _discover_stream_dirs(self):
        root = self.session_root.get().strip()
        if not root or not os.path.isdir(root):
            return None, None
        cands = [
            os.path.join(root, n)
            for n in os.listdir(root)
            if os.path.isdir(os.path.join(root, n))
        ]
        slo = [
            d
            for d in cands
            if "slo" in os.path.basename(d).casefold()
            or "ref" in os.path.basename(d).casefold()
        ]
        fl = [
            d
            for d in cands
            if "fluo" in os.path.basename(d).casefold()
            or "fluor" in os.path.basename(d).casefold()
        ]
        return (slo[0] if slo else None, fl[0] if fl else None)

    def _file_stable(self, path):
        try:
            st = os.stat(path)
        except Exception:
            return False
        key = os.path.abspath(path)
        meta = (st.st_size, st.st_mtime)
        if key not in self.file_meta:
            self.file_meta[key] = meta
            return False
        ok = self.file_meta[key] == meta
        self.file_meta[key] = meta
        return ok

    def _gather_txt(self, in_dir):
        return [f for f in os.listdir(in_dir) if f.lower().endswith(".txt")]

    def _convert_new_txt(self, label, in_dir, out_dir):
        ensure_dir(out_dir)
        seen = self.seen_txt[label]
        all_txt = sorted(self._gather_txt(in_dir), key=natural_key)
        new_files = [f for f in all_txt if f not in seen]
        if not new_files:
            return
        next_idx = self._next_index(out_dir)
        map_path = os.path.join(out_dir, "mapping.csv")
        new_map = not os.path.exists(map_path)
        for fname in new_files:
            in_path = os.path.join(in_dir, fname)
            if not self._file_stable(in_path):
                continue
            try:
                data = robust_loadtxt(in_path)
                norm = min_max_normalize(
                    data, self.clip_lo, self.clip_hi, self.invert
                )
                out_name = f"{next_idx}.png"
                out_path = os.path.join(out_dir, out_name)
                Image.fromarray(norm, mode="L").save(out_path)
                with open(map_path, "a", encoding="utf-8") as f:
                    if new_map:
                        f.write("output_index,input_filename,output_filename\n")
                        new_map = False
                    f.write(f"{next_idx},{fname},{out_name}\n")
                self._log(f"{label}: wrote {out_name} from {fname}")
                seen.add(fname)
                next_idx += 1
            except Exception as e:
                self._log(f"[ERROR] {label} {fname}: {e}")

    def _next_index(self, out_dir):
        pngs = [f for f in os.listdir(out_dir) if f.lower().endswith(".png")]
        if not pngs:
            return 1
        pngs.sort(key=natural_key)
        last = pngs[-1]
        m = re.match(r"(\d+)\.png$", last, re.IGNORECASE)
        return int(m.group(1)) + 1 if m else len(pngs) + 1

    def _discover_and_convert(self):
        slo_dir, fluo_dir = self._discover_stream_dirs()
        if slo_dir:
            self._convert_new_txt("SLO", slo_dir, self.out_slo)
        if fluo_dir:
            self._convert_new_txt("FLUO", fluo_dir, self.out_fluo)

    def _try_align_new_pairs(self):
        start_k = int(self.align_start_idx.get())
        slo_pngs = sorted(
            [f for f in os.listdir(self.out_slo) if f.lower().endswith(".png")],
            key=natural_key,
        )
        fl_pngs = sorted(
            [f for f in os.listdir(self.out_fluo) if f.lower().endswith(".png")],
            key=natural_key,
        )
        ks = set(
            [
                int(os.path.splitext(x)[0])
                for x in slo_pngs
                if x.split(".")[0].isdigit()
                and int(os.path.splitext(x)[0]) >= start_k
            ]
        )
        kf = set(
            [
                int(os.path.splitext(x)[0])
                for x in fl_pngs
                if x.split(".")[0].isdigit()
                and int(os.path.splitext(x)[0]) >= start_k
            ]
        )
        cands = sorted(list(ks.intersection(kf)))
        done = set(
            [
                int(re.findall(r"(\d+)", x)[0])
                for x in os.listdir(self.aligned_slo)
                if x.lower().endswith(".png") and re.findall(r"(\d+)", x)
            ]
        )
        for k in cands:
            if k in done:
                continue
            self._align_one(k)

    def _choose_auto_reference(self, start_k):
        names = sorted(
            [n for n in os.listdir(self.out_slo) if n.lower().endswith(".png")],
            key=natural_key,
        )
        cand = []
        for name in names:
            stem = os.path.splitext(name)[0]
            if not stem.isdigit():
                continue
            k = int(stem)
            if k < start_k:
                continue
            p = os.path.join(self.out_slo, name)
            img = imread_gray(p)
            eq = clahe_enhance(img)
            mean = float(np.mean(img))
            if 20 <= mean <= 235:
                ee = float(
                    np.mean(
                        np.sqrt(
                            cv2.Sobel(eq, cv2.CV_32F, 1, 0, ksize=3) ** 2
                            + cv2.Sobel(eq, cv2.CV_32F, 0, 1, ksize=3) ** 2
                        )
                    )
                )
                cand.append((ee, k, img))
            if len(cand) >= 15:
                break
        if not cand:
            return None
        cand.sort(key=lambda t: t[0], reverse=True)
        self.ref_idx = cand[0][1]
        self._log(f"Auto-selected SLO reference at index {self.ref_idx}")
        return cand[0][2]

    def _align_one(self, k):
        sp = os.path.join(self.out_slo, f"{k}.png")
        fp = os.path.join(self.out_fluo, f"{k}.png")
        if (not os.path.exists(sp)) or (not os.path.exists(fp)):
            return
        slo = imread_gray(sp)
        fluo = imread_gray(fp)
        self.last_slo_img = slo.copy()
        self.last_index = k

        if self.ref_slo is None:
            self.ref_slo = self._choose_auto_reference(
                int(self.align_start_idx.get())
            )
            if self.ref_slo is None:
                self.ref_slo = slo.copy()
                self.ref_idx = k
                self._log(f"Reference fallback set to SLO index {k}")

        ref_eq = clahe_enhance(self.ref_slo)
        slo_eq = clahe_enhance(slo)
        ncc_before = normalized_cross_correlation(ref_eq, slo_eq)

        M, cc = estimate_transform_ecc_affine(ref_eq, slo_eq, 300, 1e-7)
        method = "ecc"
        if M is None:
            (dx, dy), _ = cv2.phaseCorrelate(
                slo_eq.astype(np.float32), ref_eq.astype(np.float32)
            )
            M = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
            method = "phasecorr"
            cc = 0.0

        slo_al = warp_affine(slo, M, self.ref_slo.shape)
        fl_al = warp_affine(fluo, M, self.ref_slo.shape)
        ncc_after = normalized_cross_correlation(
            ref_eq, clahe_enhance(slo_al)
        )

        a, b, tx, ty = M[0, 0], M[0, 1], M[0, 2], M[1, 2]
        rot = float(np.degrees(np.arctan2(b, a)))
        scale = float(np.sqrt(a * a + b * b))

        accept = (
            ncc_after >= float(self.ncc_var.get())
            and abs(tx) <= float(self.maxshift_var.get())
            and abs(ty) <= float(self.maxshift_var.get())
            and abs(rot) <= float(self.maxrot_var.get())
            and float(self.scale_lo_var.get()) <= scale <= float(
                self.scale_hi_var.get()
            )
        )
        if self.disable_gates_var.get():
            accept = True
        if accept or self.save_all_var.get():
            # Always allow saving aligned frames if requested
            cv2.imwrite(
                os.path.join(self.aligned_slo, f"slo_{k:04d}.png"), slo_al
            )
            cv2.imwrite(
                os.path.join(self.aligned_fluo, f"fluo_{k:04d}.png"), fl_al
            )
            if self.save_16bit_var.get():
                cv2.imwrite(
                    os.path.join(self.aligned_slo_16, f"slo_{k:04d}.png"),
                    to_uint16(slo_al.astype(np.float32)),
                )
                cv2.imwrite(
                    os.path.join(self.aligned_fluo_16, f"fluo_{k:04d}.png"),
                    to_uint16(fl_al.astype(np.float32)),
                )
            self._update_preview_pair(self.prev_algn, slo_al, fl_al)

            # IMPORTANT: CAF uses REGISTERED frames only.
            # Only when `accept==True` do we append metrics, CAF buffers, and live summaries.
            if accept:
                self.aligned_slo_stack.append(slo_al.astype(np.float32))
                self.aligned_fluo_stack.append(fl_al.astype(np.float32))
                self._append_live_metrics(slo_al, fl_al, fl_al, fluo_raw=fluo)
                # New: independent FLUO block saving (mean/std PNGs) controlled by block_size
                self._update_fluo_blocks(fl_al)
                self._maybe_update_summaries()


        self._append_metrics(
            1 if (accept or self.save_all_var.get()) else 0,
            method,
            cc,
            ncc_before,
            ncc_after,
            1 if accept else 0,
            tx,
            ty,
            rot,
            scale,
        )
        self._update_preview_pair(self.prev_raw, slo, fluo)

    def _append_live_metrics(self, slo_al, fl_al, fl_al_for_alpha, fluo_raw=None):
        self.frame_counter += 1
        frame = self.frame_counter
        self.frames.append(frame)

        ms = float(np.mean(slo_al))
        mf = float(np.mean(fl_al))
        # Raw FLUO mean for R2LP (coarse pre-CAF alignment)
        try:
            mf_r2lp_raw = float(np.mean(fluo_raw)) if fluo_raw is not None else mf
        except Exception:
            mf_r2lp_raw = mf
        self.mean_slo_list.append(ms)
        self.mean_fluo_list.append(mf)

        # Record LP position together with raw mean intensities (per accepted frame)
        # IMPORTANT: use cached LP readback to avoid blocking the frame loop.
        lp_cm = self._get_lp_cached_cm()
        if lp_cm is None:
            # fallback: try GUI value (non-hardware)
            try:
                if self.aos_win is not None and (not self.aos_win.is_closed()):
                    lp_cm = float(self.aos_win.var_LP.get())
            except Exception:
                lp_cm = None
        lp_mm = float(lp_cm) * self.LP_MM_PER_CM if (lp_cm is not None and np.isfinite(lp_cm)) else float('nan')
        try:
            if hasattr(self, 'lp_mean_csv') and self.lp_mean_csv:
                with open(self.lp_mean_csv, 'a', newline='') as f_lp:
                    csv.writer(f_lp).writerow([
                        frame,
                        f"{lp_cm:.6g}" if (lp_cm is not None and np.isfinite(lp_cm)) else "",
                        f"{lp_mm:.6g}" if np.isfinite(lp_mm) else "",
                        f"{ms:.6g}",
                        f"{mf:.6g}",
                    ])
        except Exception:
            pass
        # Pre-alignment Auto-LP (choose ONE):
        #  - R2LP time-sweep (recommended): starts on first accepted frame, stops by time or max frames
        #  - Legacy fluorescence Auto-LP (step-based): frame-by-frame stepping
        try:
            if hasattr(self, "r2lp_enabled") and self.r2lp_enabled.get():
                self._handle_r2lp_time_sweep(frame, mf_r2lp_raw)
            else:
                self._handle_fluorescence_auto_lp(frame, mf)
        except Exception:
            pass
        with open(self.mean_csv, "a", newline="") as f:
            csv.writer(f).writerow([frame, f"{ms:.6g}", f"{mf:.6g}"])

        smax = max(self.mean_slo_list) if self.mean_slo_list else 1.0
        fmax = max(self.mean_fluo_list) if self.mean_fluo_list else 1.0
        with open(self.mean_norm_csv, "a", newline="") as f:
            csv.writer(f).writerow(
                [
                    frame,
                    f"{(ms / smax if smax else 0):.6g}",
                    f"{(mf / fmax if fmax else 0):.6g}",
                ]
            )

        proj = np.sum(slo_al.astype(np.float64), axis=0)
        x = int(np.argmax(proj))
        if self.x0 is None:
            self.x0 = x
        dx = float(x - self.x0)
        self.disp_frames.append(frame)
        self.disp_values.append(dx)
        with open(self.disp_csv, "a", newline="") as f:
            csv.writer(f).writerow([frame, f"{dx:.6g}"])

        try:
            mu = float(np.mean(fl_al_for_alpha))
            sigma_px = float(np.std(fl_al_for_alpha, ddof=1))
            alpha_img = (sigma_px / mu) if mu != 0 else float("nan")
        except Exception:
            alpha_img = float("nan")

        alpha_csv = float("nan")
        try:
            if os.path.exists(self.mean_csv):
                vals = []
                with open(self.mean_csv, "r", newline="") as f:
                    reader = csv.reader(f)
                    header = next(reader, None)
                    for row in reader:
                        if len(row) >= 3:
                            try:
                                vals.append(float(row[2]))
                            except Exception:
                                pass
                if len(vals) >= 2 and np.mean(vals) != 0:
                    alpha_csv = float(np.std(vals, ddof=1) / np.mean(vals))
                elif len(vals) == 1 and vals[0] != 0:
                    alpha_csv = 0.0
        except Exception:
            alpha_csv = float("nan")

        try:
            if len(self.disp_values) >= 1:
                arr = np.array(self.disp_values, dtype=float)
                sigma_mean_abs = float(np.mean(np.abs(arr)))
                sigma_std = (
                    float(np.std(arr, ddof=1))
                    if len(arr) >= 2
                    else 0.0
                )
            else:
                sigma_mean_abs = float("nan")
                sigma_std = float("nan")
        except Exception:
            sigma_mean_abs = float("nan")
            sigma_std = float("nan")

        try:
            if (
                sigma_std is not None
                and np.isfinite(sigma_std)
                and sigma_std > 0
                and np.isfinite(alpha_csv)
            ):
                fm_val = 1.0 - float(alpha_csv) * math.exp(
                    - (dx * dx) / (sigma_std * sigma_std)
                )
            else:
                fm_val = 1.0 - (
                    float(alpha_csv) if np.isfinite(alpha_csv) else 0.0
                )
        except Exception:
            fm_val = float("nan")
        self.fm_frames.append(frame)
        self.fm_values.append(fm_val)

        # Compute g(M) (CAF-only; keep off during R2LP + rest windows)
        if self._caf_allowed_now():
            try:
                frames_list = []
                slo_norm = []
                with open(self.mean_norm_csv, "r", newline="") as rf:
                    rdr = csv.reader(rf)
                    _ = next(rdr, None)
                    for row in rdr:
                        if len(row) >= 2:
                            try:
                                fr = int(float(row[0]))
                                ir = float(row[1])
                            except Exception:
                                continue
                            frames_list.append(fr)
                            slo_norm.append(ir)

                if frames_list:
                    w = int(self.gm_window.get()) if hasattr(self, "gm_window") else 5
                    if w < 1:
                        w = 1
                    n = len(slo_norm)
                    gm_vals = []
                    for i in range(n):
                        lo = max(0, i - w // 2)
                        hi = min(n, i + (w - w // 2))
                        win = slo_norm[lo:hi]
                        if not win:
                            gm_vals.append(0.0)
                            continue
                        m = sum(win) / len(win)
                        ir = slo_norm[i]
                        gv = 0.0 if ir == 0 else ((ir - m) ** 2) / (ir ** 2)
                        gm_vals.append(gv)

                    for fr, gv in zip(frames_list, gm_vals):
                        if fr > self.gm_last_written_frame:
                            with open(self.gm_csv, "a", newline="") as fcsv:
                                wtr = csv.writer(fcsv)
                                wtr.writerow([int(fr), f"{gv:.6g}"])
                                try:
                                    fcsv.flush()
                                    os.fsync(fcsv.fileno())
                                except Exception:
                                    pass
                            try:
                                self._log(f"[g(M)] frame {int(fr)} -> {gv:.6g}")
                            except Exception:
                                pass
                            self.gm_last_written_frame = int(fr)
                            self.gm_frames.append(int(fr))
                            self.gm_values.append(float(gv))
            except Exception:
                pass

        try:
            with open(self.alpha_csv, "a", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    [frame, f"{alpha_img:.6g}", f"{alpha_csv:.6g}"]
                )
                try:
                    f.flush()
                    os.fsync(f.fileno())
                except Exception:
                    pass
        except Exception:
            pass

        try:
            with open(self.sigma_csv, "a", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        frame,
                        f"{sigma_mean_abs:.6g}",
                        f"{sigma_std:.6g}",
                    ]
                )
                try:
                    f.flush()
                    os.fsync(f.fileno())
                except Exception:
                    pass
        except Exception:
            pass

        try:
            with open(self.fm_csv, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([frame, f"{fm_val:.6g}"])
                try:
                    f.flush()
                    os.fsync(f.fileno())
                except Exception:
                    pass
        except Exception:
            pass

        try:
            if self.mean_win is not None and (not self.mean_win.is_closed()):
                self.mean_win.update_series(
                    self.frames,
                    self.mean_slo_list,
                    self.mean_fluo_list,
                    self.disp_frames,
                    self.disp_values,
                    alpha_img,
                    alpha_csv,
                    sigma_mean_abs,
                    sigma_std,
                    self.fm_frames,
                    self.fm_values,
                    self.gm_frames,
                    self.gm_values,
                )
        except Exception:
            pass

        # CAF + AOS_live / AOS_predicted + saving AOS_live.csv
        try:
            # During fluorescence Auto-LP pre-alignment, R2LP sweep, and for a short settle window
            # after moving to best LP, skip CAF/AOS processing.
            if (
                getattr(self, "_fluo_auto_lp_running", False)
                or getattr(self, "_r2lp_running", False)
                or getattr(self, "_r2lp_stop_rest_active", False)
                or getattr(self, "_lp_best_move_started", False)
                or getattr(self, "_lp_best_settle_active", False)
                or getattr(self, "_lp_best_enforce_active", False)
            ):
                return
            if getattr(self, "_fluo_settle_remaining", 0) > 0:

                try:
                    self._fluo_settle_remaining -= 1
                except Exception:
                    pass
                return
            if (self.aos_win is not None) and (not self.aos_win.is_closed()):
                aos_val = getattr(self.aos_win, "live_aos", float("nan"))

                if (not np.isfinite(aos_val)) or (aos_val <= 0):
                    try:
                        aos_val = float(self.aos_win.aos_var.get())
                    except Exception:
                        aos_val = float("nan")

                if (
                    aos_val is not None
                    and np.isfinite(aos_val)
                    and aos_val > 0
                ):
                    rho_ex_sq = 1.0 / (aos_val * aos_val)
                else:
                    rho_ex_sq = float("nan")

                IR = ms
                IF = mf

                if self.gm_values:
                    gM_current = float(self.gm_values[-1])
                else:
                    gM_current = float("nan")

                fM_current = float(fm_val)

                caf_opt = float("nan")
                caf_stb = float("nan")

                try:
                    if (
                        IR is not None
                        and rho_ex_sq is not None
                        and np.isfinite(IR)
                        and np.isfinite(rho_ex_sq)
                        and IR != 0
                    ):
                        caf_opt = IF / (IR * IR * rho_ex_sq)
                except Exception:
                    caf_opt = float("nan")

                try:
                    denom = rho_ex_sq * fM_current - gM_current
                    if (
                        IR is not None
                        and np.isfinite(IR)
                        and IR != 0
                        and np.isfinite(denom)
                        and denom != 0
                    ):
                        caf_stb = (IF / (IR * IR)) / denom
                except Exception:
                    caf_stb = float("nan")                # Cache latest CAF values (paired with this accepted frame)
                try:
                    self._last_caf_opt = float(caf_opt)
                    self._last_caf_stb = float(caf_stb)
                    self._last_rho_ex_sq = float(rho_ex_sq)
                except Exception:
                    pass

                self.caf_frames.append(frame)
                self.caf_optical_vals.append(caf_opt)
                self.caf_stable_vals.append(caf_stb)

                # Store latest CAF values for BLOCK-CAF AutoLP traceability
                self._last_caf_opt = caf_opt
                self._last_caf_stb = caf_stb


                try:
                    with open(self.caf_csv, "a", newline="") as f:
                        w = csv.writer(f)
                        w.writerow(
                            [
                                frame,
                                f"{caf_opt:.6g}",
                                f"{caf_stb:.6g}",
                            ]
                        )
                        try:
                            f.flush()
                            os.fsync(f.fileno())
                        except Exception:
                            pass
                except Exception:
                    pass

                try:
                    self.aos_win.update_prediction_from_caf_stable(
                        self.caf_stable_vals, frame
                    )
                except Exception:
                    pass

                try:
                    self.aos_win.update_caf(
                        self.caf_frames,
                        self.caf_optical_vals,
                        self.caf_stable_vals,
                    )
                except Exception:
                    pass

                try:
                    if self.aos_live_csv is not None and np.isfinite(aos_val):
                        aos_pred_val = getattr(
                            self.aos_win, "aos_predicted_live", float("nan")
                        )
                        pred_str = f"{aos_pred_val:.6g}" if np.isfinite(aos_pred_val) else ""
                        with open(self.aos_live_csv, "a", newline="") as f:
                            csv.writer(f).writerow(
                                [frame, f"{aos_val:.6g}", pred_str]
                            )
                except Exception:
                    pass
        except Exception:
            pass

    def _update_fluo_blocks(self, fl_al):
        """
        Maintain independent FLUO blocks and save mean/std PNGs for each block
        of length `block_size` into OutputRoot/FLUO_blocks, without changing
        existing summary logic (N).
        """
        try:
            bsize = int(self.block_size.get())
        except Exception:
            bsize = 30
        if bsize <= 0:
            return

        if fl_al is None:
            return

        try:
            self.block_fluo_stack.append(fl_al.astype(np.float32))
        except Exception:
            return

        if len(self.block_fluo_stack) < bsize:
            return

        # We have a full block; compute mean/std and save
        try:
            stack = np.stack(self.block_fluo_stack).astype(np.float32)
        except Exception:
            self.block_fluo_stack = []
            return

        fl_mean_block = np.mean(stack, axis=0)
        if stack.shape[0] >= 2:
            fl_std_block = np.std(stack, axis=0, ddof=1)
        else:
            fl_std_block = np.zeros_like(fl_mean_block, dtype=np.float32)

        out_root = self.output_root.get().strip()
        if out_root:
            fluo_block_dir = os.path.join(out_root, "FLUO_blocks")
            ensure_dir(fluo_block_dir)
            self.block_index += 1
            base = f"FLUO_block_{self.block_index:03d}"
            try:
                cv2.imwrite(
                    os.path.join(fluo_block_dir, base + "_mean.png"),
                    to_uint16(fl_mean_block),
                )
                cv2.imwrite(
                    os.path.join(fluo_block_dir, base + "_std.png"),
                    to_uint16(fl_std_block),
                )
            except Exception:
                pass

        # Clear for next block
        self.block_fluo_stack = []

    def _maybe_update_summaries(self):
        N = int(self.sum_interval.get())
        if N <= 0 or (len(self.aligned_slo_stack) % N) != 0:
            return
        slo_stack = np.stack(self.aligned_slo_stack).astype(np.float32)
        fl_stack = np.stack(self.aligned_fluo_stack).astype(np.float32)
        out_root = self.output_root.get().strip()
        cv2.imwrite(
            os.path.join(out_root, "SLO_mean.png"),
            to_uint16(np.mean(slo_stack, axis=0)),
        )
        cv2.imwrite(
            os.path.join(out_root, "SLO_median.png"),
            to_uint16(np.median(slo_stack, axis=0)),
        )
        cv2.imwrite(
            os.path.join(out_root, "SLO_std.png"),
            to_uint16(np.std(slo_stack, axis=0, ddof=1)),
        )
        fl_mean = np.mean(fl_stack, axis=0)
        fl_med = np.median(fl_stack, axis=0)
        fl_std = np.std(fl_stack, axis=0, ddof=1)
        fl_mean_path = os.path.join(out_root, "FLUO_mean.png")
        cv2.imwrite(fl_mean_path, to_uint16(fl_mean))
        cv2.imwrite(
            os.path.join(out_root, "FLUO_median.png"),
            to_uint16(fl_med),
        )
        cv2.imwrite(
            os.path.join(out_root, "FLUO_std.png"),
            to_uint16(fl_std),
        )

        try:
            self._update_preview_pair(self.prev_fluo_sum, fl_mean, fl_std)
        except Exception:
            pass

        self._update_aos_from_mean(fl_mean_path)

        self._log(f"Updated live summaries (every {N} frames)")

    def _update_aos_from_mean(self, fl_mean_path: str):
        if self.aos_win is None or self.aos_win.is_closed():
            return
        if not os.path.exists(fl_mean_path):
            return
        img = cv2.imread(fl_mean_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            return
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        try:
            self.aos_win.update_from_image(self.frame_counter, img)
        except Exception:
            pass

    def _append_metrics(
        self, frame_flag, method, ecc_cc, ncc_b, ncc_a, acc, tx, ty, rot, scale
    ):
        with open(self.metrics_csv, "a", newline="") as f:
            csv.writer(f).writerow(
                [
                    self.frame_counter if frame_flag else "",
                    method,
                    f"{ecc_cc:.6g}",
                    f"{ncc_b:.6g}",
                    f"{ncc_a:.6g}",
                    acc,
                    f"{tx:.3f}",
                    f"{ty:.3f}",
                    f"{rot:.3f}",
                    f"{scale:.6g}",
                ]
            )

    def _update_preview_pair(self, pane, imgA, imgB, side=256):
        def to_photo(img):
            im8 = cv2.normalize(
                img, None, 0, 255, cv2.NORM_MINMAX
            ).astype(np.uint8)
            im = Image.fromarray(im8)
            w, h = im.size
            if max(w, h) > side:
                s = side / float(max(w, h))
                im = im.resize((int(w * s), int(h * s)), Image.LANCZOS)
            return ImageTk.PhotoImage(im)

        try:
            pA = to_photo(imgA)
            pB = to_photo(imgB)
            pane["labels"][0].configure(image=pA)
            pane["labels"][0].image = pA
            pane["labels"][1].configure(image=pB)
            pane["labels"][1].image = pB
        except Exception:
            pass

    def _hot_set_ref_current(self, event=None):
        if self.last_slo_img is None:
            self._log("No current SLO frame to set as reference yet.")
            return
        self.ref_slo = self.last_slo_img.copy()
        self._log("Reference set to CURRENT SLO frame via hotkey R")

    def _log(self, msg):
        self.log.configure(state=tk.NORMAL)
        self.log.insert(tk.END, msg + "\n")
        self.log.see(tk.END)
        self.log.configure(state=tk.DISABLED)
        self.statusbar.configure(text=msg)
        self.update_idletasks()


def main():
    LiveApp().mainloop()


if __name__ == "__main__":
    main()