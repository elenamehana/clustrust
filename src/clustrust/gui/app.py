"""ClusTrust main window: data options, settings, background runs, evidence verdict, export."""
import os
import queue
import shutil
import threading
import time
import warnings
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from sklearn.decomposition import PCA

from clustrust.core.algorithms import ALGORITHMS, SEED
from clustrust.core.consensus import consensus, point_confidence
from clustrust.core.defaults import DEFAULTS, PRESETS, value
from clustrust.core.evidence import evidence_profile, summarize, criteria
from clustrust.core.indices import silhouette_band
from clustrust.core.profiles import cluster_profiles
from clustrust.core.runner import sweep, stability_sweep
from clustrust.core.stability import cluster_jaccard, jaccard_band
from clustrust.core.tendency import tendency_check
from clustrust.gui.tooltip import Tooltip
from clustrust.io.export import build_config, save_json, save_script
from clustrust.io.loaders import load_csv, prepare, numeric_frame

MAX_ROWS_CONSENSUS = 2000   # the co-association matrix has n x n entries
VERDICT_COLORS = {"No evidence of clusters": "firebrick",
                  "Weak or ambiguous structure": "darkorange",
                  "Clear structure": "forestgreen"}


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ClusTrust")
        self.geometry("1280x800")
        self.df = self.X = self.num = self.csv_path = None
        self.cols = []
        self.queue = queue.Queue()
        self.run_id = 0
        self.tab_frames = {}
        self._busy = False
        self._busy_since = 0.0
        self._busy_label = ""
        self._tick_id = None
        self._clear_results()
        self._figs = []
        self._settings_hidden = False
        try:
            self.state("zoomed")        # start maximised on Windows
        except tk.TclError:
            pass        
        self._build()

    def _clear_results(self):
        self.results = self.stab = self.prof = self.cal = None
        self.summary = self.cons = self.jac = self.ev_used = None

    # ================= layout helpers =================
    def _combo(self, parent, label, var, values, row, col, width=11):
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="e", padx=(8, 2), pady=2)
        w = ttk.Combobox(parent, values=values, textvariable=var, width=width, state="readonly")
        w.grid(row=row, column=col + 1, sticky="w", pady=2)
        return w

    def _spin(self, parent, label, var, lo, hi, row, col, width=6, step=1, fmt=None):
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="e", padx=(8, 2), pady=2)
        kw = {"format": fmt} if fmt else {}
        w = ttk.Spinbox(parent, from_=lo, to=hi, increment=step, width=width,
                        textvariable=var, **kw)
        w.grid(row=row, column=col + 1, sticky="w", pady=2)
        return w

    def _tip(self, widget, text, key=None):
        if key:
            d = DEFAULTS[key]
            text += f"\nDefault: {d['value']} ({d['kind']}: {d['source']})"
        Tooltip(widget, text)

    def _tree(self, parent, height=8):
        wrap = ttk.Frame(parent)
        tree = ttk.Treeview(wrap, show="headings", height=height)
        ys = ttk.Scrollbar(wrap, orient="vertical", command=tree.yview)
        xs = ttk.Scrollbar(wrap, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        tree.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        wrap.rowconfigure(0, weight=1)
        wrap.columnconfigure(0, weight=1)
        return wrap, tree
    
    @staticmethod
    def _fill_tree(tree, columns, rows, width=95):
        tree.delete(*tree.get_children())
        tree["columns"] = list(columns)
        for c in columns:
            tree.heading(c, text=str(c))
            tree.column(c, width=width, anchor="center", stretch=False)
        for r in rows:
            tree.insert("", "end", values=list(r))

    def _tab(self, title):
        frame = ttk.Frame(self.tabs)
        self.tabs.add(frame, text=title)
        self.tab_frames[title] = frame
        return frame

    def _plot_tab(self, title, size=(6, 5)):
        frame = self._tab(title)
        fig = Figure(figsize=size, dpi=100)
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self._figs.append((fig, canvas))
        return fig, canvas

    @staticmethod
    def _tidy(fig):
        """tight_layout without the warning when the figure is momentarily too small."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fig.tight_layout()
            except Exception:
                pass

    def _relayout(self):
        """Re-fit the plots of the tab that is now visible."""
        for fig, cv in self._figs:
            if cv.get_tk_widget().winfo_ismapped():
                self._tidy(fig)
                cv.draw_idle()

    def toggle_settings(self):
        if self._settings_hidden:
            self.data_box.pack(fill="x", before=self.bar)
            self.settings_box.pack(fill="x", pady=(4, 0), before=self.bar)
            self.btn_hide.config(text="Hide settings")
        else:
            self.data_box.pack_forget()
            self.settings_box.pack_forget()
            self.btn_hide.config(text="Show settings")
        self._settings_hidden = not self._settings_hidden
        self.after(80, self._relayout)
        
    def _show_tab(self, title):
        self.tabs.select(self.tab_frames[title])

    # ================= layout =================
    def _build(self):
        top = ttk.Frame(self, padding=6)
        top.pack(fill="x")
        self._build_data_box(top)
        self._build_settings_box(top)
        self._build_buttons(top)

        self.status = ttk.Label(self, text="Ready", padding=(8, 0))
        self.status.pack(fill="x")
        self.progress = ttk.Progressbar(self, mode="indeterminate")
        self.progress.pack(fill="x", padx=8, pady=4)

        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True, padx=8, pady=8)
        self.tabs.bind("<<NotebookTabChanged>>", lambda _e: self.after(80, self._relayout))
        self._build_tabs()
        
    def _build_data_box(self, parent):
        box = ttk.LabelFrame(parent, text="1. Data", padding=6)
        box.pack(fill="x")
        self.data_box = box
        top_row = ttk.Frame(box)
        top_row.pack(fill="x")
        ttk.Button(top_row, text="Load CSV", command=self.load_file).pack(side="left", padx=4)
        self.file_label = ttk.Label(top_row, text="No file loaded", wraplength=1000,
                                    justify="left")
        self.file_label.pack(side="left", padx=8, fill="x", expand=True)

        opts = ttk.Frame(box)
        opts.pack(fill="x", pady=(4, 0))
        self.scale_var = tk.StringVar(value="standard")
        self.missing_var = tk.StringVar(value="drop")
        self.pca_var = tk.IntVar(value=0)
        self.log1p_var = tk.BooleanVar(value=False)
        cb_scale = self._combo(opts, "Scaling", self.scale_var,
                               ["standard", "robust", "minmax", "none"], 0, 0)
        cb_missing = self._combo(opts, "Missing values", self.missing_var,
                                 ["drop", "median"], 0, 2, 8)
        sp_pca = self._spin(opts, "PCA components (0 = off)", self.pca_var, 0, 50, 0, 4, width=4)
        ck_log = ttk.Checkbutton(opts, text="log(1 + x) first", variable=self.log1p_var)
        ck_log.grid(row=0, column=6, padx=8)
        ttk.Button(opts, text="Apply to data", command=self.apply_prep).grid(
            row=0, column=7, padx=8)

        self._tip(cb_scale, "Standard: mean 0, spread 1. Robust: uses the median, less sensitive to "
                            "outliers. MinMax: squeezes every column to 0-1.")
        self._tip(cb_missing, "Drop removes rows with missing values. Median fills them with the "
                              "column median.")
        self._tip(sp_pca, "Reduces the data to this many components before clustering. 0 = no reduction.")
        self._tip(ck_log, "Applies log(1 + x) to every column first. Useful for skewed, non-negative "
                          "data such as spending.")
        
    def _build_settings_box(self, parent):
        box = ttk.LabelFrame(parent, text="2. Settings", padding=6)
        self.settings_box = box
        box.pack(fill="x", pady=(4, 0))
        self.algo_vars = {}
        for i, name in enumerate(ALGORITHMS):
            var = tk.BooleanVar(value=True)
            self.algo_vars[name] = var
            ttk.Checkbutton(box, text=name, variable=var).grid(row=0, column=i, padx=4, sticky="w")
        self.kmin, self.kmax = tk.IntVar(value=2), tk.IntVar(value=8)
        self.seed = tk.IntVar(value=SEED)
        self._spin(box, "k min", self.kmin, 2, 30, 0, 3, width=4)
        self._spin(box, "k max", self.kmax, 3, 30, 0, 5, width=4)
        sp_seed = self._spin(box, "seed", self.seed, 0, 999999, 0, 7, width=8)
        self._tip(sp_seed, "One random seed is used for every random step, so a run can be repeated exactly.")

        # run size
        self.preset_var = tk.StringVar(value="quick")
        self.n_rounds_var = tk.IntVar(value=PRESETS["quick"]["n_rounds"])
        self.n_null_var = tk.IntVar(value=PRESETS["quick"]["n_null"])
        self.null_var = tk.StringVar(value=PRESETS["quick"]["null_model"])
        self.jobs_var = tk.IntVar(value=1)
        cb_preset = self._combo(box, "Run size", self.preset_var, ["quick", "literature"], 1, 0, 10)
        cb_preset.bind("<<ComboboxSelected>>", lambda _e: self._apply_preset(self.preset_var.get()))
        sp_rounds = self._spin(box, "Resamples", self.n_rounds_var, 5, 1000, 1, 2)
        sp_null = self._spin(box, "Null sets", self.n_null_var, 5, 1000, 1, 4)
        cb_null = self._combo(box, "Null model", self.null_var,
                              ["gaussian", "pca_uniform", "both"], 1, 6)
        sp_jobs = self._spin(box, "Parallel jobs", self.jobs_var, 1, 8, 1, 8, width=3)
        self._tip(cb_preset, "Quick: 20 resamples, 20 null sets, Gaussian null. For exploring.\n"
                             "Literature: 100 resamples, 100 null sets, both nulls. Much slower.")
        self._tip(sp_rounds, "How many times the data is resampled for stability and consensus.",
                  "n_rounds")
        self._tip(sp_null, "How many structureless datasets each score is compared with.", "n_null")
        self._tip(cb_null, "Structureless reference data. Gaussian keeps the data's means and "
                           "correlations; pca_uniform is uniform in the box around the principal axes; "
                           "both requires a result to beat both.", "null_model")
        self._tip(sp_jobs, "Null datasets run in parallel. Keep at 1 unless you have tested more on "
                           "your computer.")

        # verdict thresholds
        self.z_var = tk.DoubleVar(value=value("z_cutoff"))
        self.minidx_var = tk.IntVar(value=value("min_indices"))
        self.stab_var = tk.DoubleVar(value=value("stability_ari"))
        self.agree_var = tk.DoubleVar(value=value("agreement_ari"))
        sp_z = self._spin(box, "z cutoff", self.z_var, 0.5, 10, 2, 0, 5, 0.5, "%.1f")
        sp_mi = self._spin(box, "Indices needed", self.minidx_var, 1, 3, 2, 2, width=3)
        sp_st = self._spin(box, "Stability min", self.stab_var, 0, 1, 2, 4, 5, 0.05, "%.2f")
        sp_ag = self._spin(box, "Agreement min", self.agree_var, 0, 1, 2, 6, 5, 0.05, "%.2f")
        ttk.Button(box, text="Update verdict", command=self._refresh_verdict).grid(
            row=2, column=8, padx=6)
        ttk.Button(box, text="Literature defaults", command=self.literature_defaults).grid(
            row=2, column=9, padx=6)
        self._tip(sp_z, "A score beats the null data when its z-score is above this. "
                        "Two standard deviations is a statistical convention.", "z_cutoff")
        self._tip(sp_mi, "How many of the 3 indices must beat the null for a k to count.", "min_indices")
        self._tip(sp_st, "Minimum mean agreement (adjusted Rand index) between resampled solutions.",
                  "stability_ari")
        self._tip(sp_ag, "Minimum mean agreement (adjusted Rand index) between algorithms.",
                  "agreement_ari")

        # consensus
        self.cons_algo = tk.StringVar(value=ALGORITHMS[0])
        self.cons_k = tk.IntVar(value=3)
        cb_ca = self._combo(box, "Consensus algorithm", self.cons_algo, list(ALGORITHMS), 3, 0, 14)
        sp_ck = self._spin(box, "Consensus k", self.cons_k, 2, 30, 3, 2, width=4)
        self._tip(cb_ca, "Algorithm used for the resamples behind consensus, PAC and point confidence.")
        self._tip(sp_ck, "Number of groups for the consensus clustering. Filled in with the best "
                         "supported k after an evidence run.")
        
        self.rule_var = tk.StringVar(value=value("k_rule"))
        cb_rule = self._combo(box, "Preferred-k rule", self.rule_var,
                      ["z", "pac", "vote", "smallest_stable"], 3, 4, 14)
        self._tip(cb_rule, "How the preferred k is chosen among the k that pass. The passing set is the "
                   "main result; this is only a tie-break. z = highest mean calibrated z.", "k_rule")



    def _build_buttons(self, parent):
        bar = ttk.Frame(parent)
        self.bar = bar
        bar.pack(fill="x", pady=(6, 0))
        self.btn_tend = ttk.Button(bar, text="Check tendency", command=self.run_tendency)
        self.btn_indices = ttk.Button(bar, text="Run indices", command=self.run_indices)
        self.btn_stab = ttk.Button(bar, text="Run stability", command=self.run_stability)
        self.btn_cons = ttk.Button(bar, text="Run consensus", command=self.run_consensus)
        self.btn_ev = ttk.Button(bar, text="Run evidence analysis", command=self.run_evidence)
        self.btn_export = ttk.Button(bar, text="Export session", command=self.export_session)
        self.btn_stop = ttk.Button(bar, text="Stop waiting", command=self.stop_waiting,
                                   state="disabled")
        self._run_buttons = [self.btn_tend, self.btn_indices, self.btn_stab, self.btn_cons,
                             self.btn_ev, self.btn_export]
        for b in self._run_buttons + [self.btn_stop]:
            b.pack(side="left", padx=4)
        self.btn_hide = ttk.Button(bar, text="Hide settings", command=self.toggle_settings)
        self.btn_hide.pack(side="right", padx=4)
        self._tip(self.btn_tend, "Tests whether the data has any group structure before clustering. "
                                 "A Hopkins statistic above 0.75 suggests clustering tendency.",
                  "hopkins_tendency")
        self._tip(self.btn_indices, "Scores every algorithm for every k. Silhouette and "
                                    "Calinski-Harabasz: higher is better. Davies-Bouldin: lower is better.")
        self._tip(self.btn_stab, "Re-clusters random 80% samples and checks whether the groups stay "
                                 "the same. Close to 1 means reproducible.", "subsample_fraction")
        self._tip(self.btn_cons, "Counts how often each pair of rows lands in the same group across "
                                 "resamples, and builds a final grouping, a confidence per point and "
                                 "a stability per cluster.")
        self._tip(self.btn_ev, "Compares every score with random data that has no groups, adds "
                               "stability, PAC and agreement between algorithms, and gives a verdict.")
        self._tip(self.btn_export, "Saves the settings, parameter sources, results and a script that "
                                   "repeats the analysis.")
        self._tip(self.btn_stop, "Stops waiting for the current run. The computation finishes quietly "
                                 "in the background and its result is thrown away.")

    def _build_tabs(self):
        idx = self._tab("Indices")
        wrap, self.table = self._tree(idx, height=8)
        wrap.pack(fill="x", padx=6, pady=4)
        self.fig_idx = Figure(figsize=(6, 5), dpi=100)
        self.cv_idx = FigureCanvasTkAgg(self.fig_idx, master=idx)
        self.cv_idx.get_tk_widget().pack(fill="both", expand=True)
        self._figs.append((self.fig_idx, self.cv_idx))

        self.fig_stab, self.cv_stab = self._plot_tab("Stability")
        self.fig_cons, self.cv_cons = self._plot_tab("Consensus")

        ev = self._tab("Evidence")
        self.verdict_label = ttk.Label(ev, text="Run the evidence analysis to see the verdict.",
                                       font=("TkDefaultFont", 12, "bold"), padding=(8, 6),
                                       wraplength=900)
        self.verdict_label.pack(fill="x")
        self.reason_label = ttk.Label(ev, text="", wraplength=900, padding=(8, 0))
        self.reason_label.pack(fill="x")
        wrap, self.ev_table = self._tree(ev, height=12)
        wrap.pack(fill="both", expand=True, padx=6, pady=4)
        self.fig_ev, self.cv_ev = self._plot_tab("Evidence plots", (6, 6))

        tend = self._tab("Tendency")
        self.tend_label = ttk.Label(tend, wraplength=900, padding=8,
                                    text="Press 'Check tendency' to test whether the data has any "
                                         "group structure.")
        self.tend_label.pack(fill="x")
        self.fig_tend = Figure(figsize=(6, 4), dpi=100)
        self.cv_tend = FigureCanvasTkAgg(self.fig_tend, master=tend)
        self.cv_tend.get_tk_widget().pack(fill="both", expand=True)
        self._figs.append((self.fig_tend, self.cv_tend))

        prof = self._tab("Profiles")
        self.prof_label = ttk.Label(prof, wraplength=900, padding=8,
                                    text="Run consensus to see what each cluster looks like and "
                                         "how far to trust it.")
        self.prof_label.pack(fill="x")
        wrap, self.prof_table = self._tree(prof, height=12)
        wrap.pack(fill="both", expand=True, padx=6, pady=4)
 
    # ================= data =================
    def load_file(self):
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if not path:
            return
        try:
            df = load_csv(path)
            self._prepare(df)
        except Exception as e:
            messagebox.showerror("Could not load file", str(e))
            return
        self.df, self.csv_path = df, path
        self._clear_results()
        self._show_data_label()
        self.status.config(text="File loaded. Choose settings and run.")

    def _prepare(self, df):
        missing = self.missing_var.get()
        X, cols = prepare(df, scale=self.scale_var.get(), missing=missing,
                          pca=self.pca_var.get() or None, log1p=self.log1p_var.get())
        self.num = numeric_frame(df, missing)      # original units, used by the Profiles tab
        self.X, self.cols = X, cols

    def _show_data_label(self):
        cols = list(self.cols)
        shown = ", ".join(cols[:8]) + (f", ... (+{len(cols) - 8} more)" if len(cols) > 8 else "")
        self.file_label.config(text=f"{self.csv_path}  |  {self.X.shape[0]} rows, "
                                    f"{len(cols)} columns used: {shown}")
        
    def apply_prep(self):
        if self.df is None:
            messagebox.showinfo("No data", "Load a CSV file first.")
            return
        try:
            self._prepare(self.df)
        except Exception as e:
            messagebox.showerror("Could not apply options", str(e))
            return
        self._clear_results()
        self._show_data_label()
        self.status.config(text="Data options applied. Earlier results used the old options; run again.")

    # ================= settings =================
    def _apply_preset(self, name):
        p = PRESETS[name]
        self.n_rounds_var.set(p["n_rounds"])
        self.n_null_var.set(p["n_null"])
        self.null_var.set(p["null_model"])

    def literature_defaults(self):
        self.preset_var.set("literature")
        self._apply_preset("literature")
        self.z_var.set(value("z_cutoff"))
        self.minidx_var.set(value("min_indices"))
        self.stab_var.set(value("stability_ari"))
        self.agree_var.set(value("agreement_ari"))
        self.rule_var.set(value("k_rule"))
        self.status.config(text="Literature defaults restored. Sources are in the tooltips and session.json.")

    def _read_settings(self):
        if self.X is None:
            messagebox.showinfo("No data", "Load a CSV file first.")
            return None
        algos = [n for n, v in self.algo_vars.items() if v.get()]
        if not algos:
            messagebox.showinfo("No algorithm", "Select at least one algorithm.")
            return None
        try:
            s = {"algos": algos, "kmin": self.kmin.get(), "kmax": self.kmax.get(),
                 "seed": self.seed.get(), "n_rounds": self.n_rounds_var.get(),
                 "n_null": self.n_null_var.get(), "null": self.null_var.get(),
                 "jobs": self.jobs_var.get()}
        except tk.TclError:
            messagebox.showerror("Invalid input", "k range, seed, resamples, null sets and jobs "
                                                  "must be whole numbers.")
            return None
        if s["kmin"] < 2 or s["kmax"] <= s["kmin"] or s["kmax"] >= len(self.X):
            messagebox.showerror("Invalid k range", "Need 2 <= k min < k max < number of rows.")
            return None
        if s["n_rounds"] < 5 or s["n_null"] < 5 or s["jobs"] < 1:
            messagebox.showerror("Invalid input", "Use at least 5 resamples, 5 null sets and 1 job.")
            return None
        return s

    def _read_thresholds(self):
        try:
            thr = {"z": self.z_var.get(), "min_indices": self.minidx_var.get(),
                   "stability": self.stab_var.get(), "agreement": self.agree_var.get()}
        except tk.TclError:
            messagebox.showerror("Invalid input", "Thresholds must be numbers.")
            return None
        if not (1 <= thr["min_indices"] <= 3):
            messagebox.showerror("Invalid input", "Indices needed must be 1, 2 or 3.")
            return None
        return thr

    def _too_many_rows(self):
        if len(self.X) > MAX_ROWS_CONSENSUS:
            messagebox.showinfo("Too many rows",
                                f"Consensus builds an n x n matrix. The limit is {MAX_ROWS_CONSENSUS} "
                                f"rows (this file has {len(self.X)}). Use a smaller sample.")
            return True
        return False

    # ================= background runs =================
    def _set_busy(self, busy, text=None):
        self._busy = busy
        for b in self._run_buttons:
            b.config(state="disabled" if busy else "normal")
        self.btn_stop.config(state="normal" if busy else "disabled")
        if busy:
            self._busy_label = text or "Running..."
            self._busy_since = time.time()
            self.progress.start(10)
            self._tick()
        else:
            self.progress.stop()
            if self._tick_id is not None:
                self.after_cancel(self._tick_id)
                self._tick_id = None
            if text:
                self.status.config(text=text)

    def _tick(self):
        if not self._busy:
            return
        self.status.config(text=f"{self._busy_label}  [{int(time.time() - self._busy_since)} s]")
        self._tick_id = self.after(1000, self._tick)

    def _start(self, label, func, on_done):
        """Run func() in a background thread; call on_done(result) in the GUI thread."""
        self.run_id += 1
        rid = self.run_id
        self._set_busy(True, label)

        def worker():  # background thread: never touch the GUI here
            try:
                self.queue.put((rid, "done", func(), on_done))
            except Exception as e:
                self.queue.put((rid, "error", str(e), None))

        threading.Thread(target=worker, daemon=True).start()
        self.after(100, self._poll)

    def _poll(self):
        try:
            rid, kind, payload, on_done = self.queue.get_nowait()
        except queue.Empty:
            self.after(100, self._poll)
            return
        if rid != self.run_id:          # a run the user stopped waiting for: discard it
            return
        elapsed = time.time() - self._busy_since
        self._set_busy(False)
        if kind == "error":
            self.status.config(text="Error")
            messagebox.showerror("Run failed", payload)
        else:
            on_done(payload)
            self.status.config(text=self.status.cget("text") + f"  ({elapsed:.0f} s)")

    def stop_waiting(self):
        self.run_id += 1
        self._set_busy(False, "Stopped waiting. The background job finishes quietly and its "
                              "result is discarded.")

    # ================= indices =================
    def run_indices(self):
        s = self._read_settings()
        if s is None:
            return
        X = self.X
        self._start("Running indices...",
                    lambda: sweep(X, algorithms=s["algos"],
                                  k_range=range(s["kmin"], s["kmax"] + 1), seed=s["seed"]),
                    self._show_indices)

    def _show_indices(self, res):
        self.results = res
        self.status.config(text=f"Indices done: {len(res)} clusterings scored.")
        rows = [(r["algorithm"], int(r["k"]), f"{r['silhouette']:.3f}",
                 silhouette_band(r["silhouette"]), f"{r['calinski_harabasz']:.1f}",
                 f"{r['davies_bouldin']:.3f}")
                for _, r in res.sort_values("silhouette", ascending=False).iterrows()]
        self._fill_tree(self.table, ("algorithm", "k", "silhouette", "meaning",
                                     "calinski_harabasz", "davies_bouldin"), rows, 88)
        self.fig_idx.clear()
        metrics = [("silhouette", "higher is better"), ("calinski_harabasz", "higher is better"),
                   ("davies_bouldin", "lower is better")]
        for i, (m, note) in enumerate(metrics, start=1):
            ax = self.fig_idx.add_subplot(3, 1, i)
            for name, grp in res.groupby("algorithm"):
                ax.plot(grp["k"], grp[m], marker="o", label=name)
            ax.set_ylabel(m, fontsize=8)
            ax.set_title(note, fontsize=8)
            ax.set_xlabel("k" if i == 3 else "")
            if i == 1:
                ax.legend(fontsize=7)
        self._tidy(self.fig_idx)
        self.cv_idx.draw()
        self._show_tab("Indices")

    # ================= stability =================
    def run_stability(self):
        s = self._read_settings()
        if s is None:
            return
        X = self.X
        self._start("Running stability (resampling)...",
                    lambda: stability_sweep(X, algorithms=s["algos"],
                                            k_range=range(s["kmin"], s["kmax"] + 1),
                                            n_rounds=s["n_rounds"], seed=s["seed"]),
                    self._show_stability)

    def _show_stability(self, res):
        self.stab = res
        self.status.config(text="Stability done. Values near 1 mean the groups are reproducible.")
        self.fig_stab.clear()
        ax = self.fig_stab.add_subplot(1, 1, 1)
        for name, grp in res.groupby("algorithm"):
            ax.errorbar(grp["k"], grp["stability_mean"], yerr=grp["stability_std"],
                        marker="o", capsize=3, label=name)
        ax.axhline(self.stab_var.get(), color="gray", linestyle="--", linewidth=0.8)
        ax.set_xlabel("k")
        ax.set_ylabel("stability (mean ARI over resamples)")
        ax.set_title("Higher = groups change less when the data changes (dashed: minimum)")
        ax.set_ylim(min(0.0, res["stability_mean"].min() - 0.1), 1.05)
        ax.legend(fontsize=8)
        self._tidy(self.fig_stab)
        self.cv_stab.draw()
        self._show_tab("Stability")

    # ================= consensus, point confidence, profiles =================
    def run_consensus(self):
        s = self._read_settings()
        if s is None or self._too_many_rows():
            return
        try:
            k = self.cons_k.get()
        except tk.TclError:
            messagebox.showerror("Invalid input", "Consensus k must be a whole number.")
            return
        if k < 2 or k >= len(self.X):
            messagebox.showerror("Invalid k", "Need 2 <= k < number of rows.")
            return
        algo, X, num = self.cons_algo.get(), self.X, self.num

        def job():
            labels, C = consensus(algo, X, k, n_rounds=s["n_rounds"], seed=s["seed"])
            jac = cluster_jaccard(algo, X, k, n_rounds=s["n_rounds"], seed=s["seed"],
                                  reference=labels)
            return labels, C, jac

        self._start("Running consensus...", job,
                    lambda res: self._show_consensus(res, algo, k, X, num))

    def _show_consensus(self, res, algo, k, X, num):
        labels, C, jac = res
        conf = point_confidence(C, labels)
        self.cons = {"labels": labels, "C": C, "conf": conf, "algo": algo, "k": k}
        self.jac = jac
        order = np.argsort(labels, kind="stable")
        self.status.config(text=f"Consensus done ({algo}, k={k}). "
                                f"Group sizes: {np.bincount(labels).tolist()}")
        self.fig_cons.clear()
        ax = self.fig_cons.add_subplot(1, 2, 1)
        im = ax.imshow(C[np.ix_(order, order)], vmin=0, vmax=1, cmap="viridis")
        ax.set_title("Co-association matrix\nbright blocks = trustworthy groups", fontsize=8)
        ax.set_xlabel("rows sorted by group", fontsize=8)
        self.fig_cons.colorbar(im, ax=ax, fraction=0.046)
        ax2 = self.fig_cons.add_subplot(1, 2, 2)
        if X.shape[1] >= 2:
            P = PCA(n_components=2).fit_transform(X)
            sc = ax2.scatter(P[:, 0], P[:, 1], c=conf, cmap="RdYlGn", vmin=0, vmax=1, s=10)
            ax2.set_xlabel("PC1", fontsize=8)
            ax2.set_ylabel("PC2", fontsize=8)
            self.fig_cons.colorbar(sc, ax=ax2, fraction=0.046)
        ax2.set_title("Point confidence\n(1 = always with its group)", fontsize=8)
        self._tidy(self.fig_cons)
        self.cv_cons.draw()
        self._show_profiles(num, labels, conf, jac, k)
        self._show_tab("Consensus")

    def _show_profiles(self, num, labels, conf, jac, k):
        means, sep = cluster_profiles(num, labels)
        mean_conf = pd.Series(conf).groupby(labels).mean()
        jac = jac.set_index("cluster")
        features = list(means.columns[1:])
        columns = ["cluster", "size", "confidence", "jaccard", "trust"] + features
        rows = []
        for cl, row in means.iterrows():
            j = float(jac.loc[cl, "mean_jaccard"]) if cl in jac.index else float("nan")
            c = mean_conf.get(cl, float("nan"))
            rows.append([int(cl), int(row["size"]), f"{c:.2f}", f"{j:.2f}",
                         jaccard_band(j) if j == j else "n/a"] + [f"{row[f]:.3f}" for f in features])
        self._fill_tree(self.prof_table, columns, rows, 88)
        top = ", ".join(f"{n} ({v:.2f})" for n, v in sep.head(3).items())
        dissolved = [int(c) for c in jac.index if bool(jac.loc[c, "dissolved"])]
        msg = (f"k = {k}. Feature means are in original units. Features that best separate the "
               f"clusters (share of variance explained): {top}.")
        if dissolved:
            msg += f" Dissolved clusters, do not rely on them: {dissolved}."
        verdict = self.summary["verdict"] if self.summary else None
        if verdict is None:
            lead, color = ("The evidence analysis has not been run, so it is not known whether "
                           "these clusters are real.", "darkorange")
        elif verdict == "No evidence of clusters":
            lead, color = ("WARNING: the evidence analysis found no evidence of clusters in this "
                           "data. These groups only come from forcing k clusters; high stability "
                           "or confidence here does not show that real clusters exist.", "firebrick")
        else:
            lead, color = (f"Evidence verdict: {verdict}.", "black")
        self.prof_label.config(text=f"{lead} {msg}", foreground=color)

    # ================= tendency =================
    def run_tendency(self):
        if self.X is None:
            messagebox.showinfo("No data", "Load a CSV file first.")
            return
        try:
            n_null, seed = self.n_null_var.get(), self.seed.get()
        except tk.TclError:
            messagebox.showerror("Invalid input", "Null sets and seed must be whole numbers.")
            return
        X = self.X
        self._start("Checking clustering tendency...",
                    lambda: tendency_check(X, n_null=n_null, seed=seed),
                    lambda t: self._show_tendency(t, X))

    def _show_tendency(self, t, X):
        cutoff, zcut = value("hopkins_tendency"), self.z_var.get()
        h, z = t["hopkins"], t["hopkins_z"]
        beats_null = bool(np.isfinite(z) and z > zcut)
        lines = [f"Hopkins statistic: {h:.3f}. The literature reads values above {cutoff} as "
                 "clustering tendency; that rule assumes evenly spread (uniform) data as the baseline.",
                 f"Structureless data with the same means and correlations scores "
                 f"{t['null_mean']:.3f} +/- {t['null_std']:.3f} (z = {z:.1f})."]
        if t["dip_p"] is not None:
            lines.append(f"Dip test on the first principal component: p = {t['dip_p']:.3f}")
        else:
            lines.append("Dip test not run (package diptest is not installed).")
        if h > cutoff and beats_null:
            lines.append("Clustering tendency: above the literature cutoff and above structureless data.")
            color = "forestgreen"
        elif h > cutoff:
            lines.append("Above the literature cutoff, but structureless data with the same means and "
                         "correlations scores about as high, so this is not evidence of clusters.")
            color = "darkorange"
        elif beats_null:
            lines.append("Below the literature cutoff, but more clustered than structureless data.")
            color = "darkorange"
        else:
            lines.append("No clear clustering tendency. Be careful with any clusters found.")
            color = "firebrick"
        self.tend_label.config(text="\n".join(lines), foreground=color)
        self.fig_tend.clear()
        ax = self.fig_tend.add_subplot(1, 1, 1)
        if X.shape[1] >= 2:
            P = PCA(n_components=2).fit_transform(X)
            ax.scatter(P[:, 0], P[:, 1], s=8, alpha=0.6)
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
        else:
            ax.hist(X[:, 0], bins=30)
        ax.set_title("Look for visible groups", fontsize=9)
        self._tidy(self.fig_tend)
        self.cv_tend.draw()
        self.status.config(text="Tendency check done.")
        self._show_tab("Tendency")

    # ================= evidence =================
    def run_evidence(self):
        s = self._read_settings()
        if s is None or self._too_many_rows():
            return
        X, cons_algo = self.X, self.cons_algo.get()
        label = (f"Running evidence analysis ({s['n_null']} null sets, {s['n_rounds']} resamples, "
                 f"{s['null']} null)...")
        self._start(label,
                    lambda: evidence_profile(X, algorithms=s["algos"],
                                             k_range=range(s["kmin"], s["kmax"] + 1),
                                             n_null=s["n_null"], n_rounds=s["n_rounds"],
                                             seed=s["seed"], cons_algo=cons_algo,
                                             null=s["null"], n_jobs=s["jobs"]),
                    lambda res: self._show_evidence(res, dict(s, cons_algo=cons_algo)))

    def _show_evidence(self, res, used):
        self.prof, self.cal = res
        self.ev_used = used
        self._refresh_verdict()
        self._show_tab("Evidence")

    def _refresh_verdict(self):
        if self.prof is None:
            messagebox.showinfo("No evidence yet", "Run the evidence analysis first.")
            return
        thr = self._read_thresholds()
        if thr is None:
            return
        s = summarize(self.prof, rule=self.rule_var.get(), **thr)
        crit = criteria(self.prof, **thr)
        self.summary = s
        best = (f" (preferred k = {s['best_k']}, rule: {s['rule']}; passing: {s['candidates']})" if s["best_k"] is not None else "")
        self.verdict_label.config(text=s["verdict"] + best, foreground=VERDICT_COLORS.get(s["verdict"], "black"))
        self.reason_label.config(text=s["reason"])
        if s["best_k"] is not None:
            self.cons_k.set(s["best_k"])

        zcols = [c for c in self.prof.columns if c.endswith("_z")]
        rows = []
        for i, r in self.prof.iterrows():
            mark = "yes" if bool(crit.loc[i, "passes"]) else "no"
            if s["best_k"] is not None and int(r["k"]) == s["best_k"]:
                mark += " *"
            agr = "n/a" if pd.isna(r["agreement"]) else f"{r['agreement']:.2f}"
            rows.append([int(r["k"])] + [f"{r[c]:.1f}" for c in zcols] +
                        [f"{r['stability']:.2f}", f"{r['pac']:.3f}", agr, mark])
        self._fill_tree(self.ev_table, ["k"] + [c[:-2] + " z" for c in zcols] +
                        ["stability", "PAC", "agreement", "passes (* = preferred)"], rows, 115)

        grid = self.prof.set_index("k")[zcols].T
        self.fig_ev.clear()
        ax = self.fig_ev.add_subplot(2, 1, 1)
        im = ax.imshow(grid.to_numpy(), aspect="auto", cmap="RdYlGn", vmin=-5, vmax=10)
        ax.set_xticks(range(grid.shape[1]))
        ax.set_xticklabels(list(grid.columns))
        ax.set_yticks(range(grid.shape[0]))
        ax.set_yticklabels([c[:-2] for c in grid.index], fontsize=8)
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                ax.text(j, i, f"{grid.iat[i, j]:.1f}", ha="center", va="center", fontsize=8)
        ax.set_title(f"z-score against null data (above {thr['z']} beats noise; "
                     "Davies-Bouldin flipped)", fontsize=8)
        self.fig_ev.colorbar(im, ax=ax, fraction=0.046)
        ax2 = self.fig_ev.add_subplot(2, 1, 2)
        ks = self.prof["k"]
        ax2.plot(ks, self.prof["stability"], marker="o", label="stability")
        ax2.plot(ks, self.prof["agreement"], marker="s", label="agreement")
        ax2.plot(ks, self.prof["pac"], marker="^", linestyle=":", label="PAC (lower is better)")
        ax2.axhline(thr["stability"], color="C0", linestyle="--", linewidth=0.8)
        ax2.axhline(thr["agreement"], color="C1", linestyle="--", linewidth=0.8)
        ax2.set_xlabel("k")
        ax2.set_ylim(-0.05, 1.05)
        ax2.legend(fontsize=7)
        self._tidy(self.fig_ev)
        self.cv_ev.draw()
        self.status.config(text=f"Verdict: {s['verdict']}")

    # ================= export =================
    def _changed_since_evidence(self, s):
        cur = dict(s, cons_algo=self.cons_algo.get())
        used = {k: v for k, v in self.ev_used.items() if k != "jobs"}
        return any(cur.get(k) != v for k, v in used.items())

    def export_session(self):
        s = self._read_settings()
        if s is None:
            return
        thr = self._read_thresholds()
        if thr is None:
            return
        if self.ev_used is not None and self._changed_since_evidence(s):
            if not messagebox.askyesno("Settings changed",
                                       "The settings changed since the last evidence run, so the "
                                       "replay script will not match the results shown. "
                                       "Export the current settings anyway?"):
                return
        folder = filedialog.askdirectory(title="Choose a folder for the export")
        if not folder:
            return
        cons_algo = self.cons["algo"] if self.cons else self.cons_algo.get()
        cons_k = self.cons["k"] if self.cons else self.cons_k.get()
        try:
            dest = os.path.join(folder, os.path.basename(self.csv_path))
            if os.path.abspath(dest) != os.path.abspath(self.csv_path):
                shutil.copy2(self.csv_path, dest)      # the data travels with the export
            cfg = build_config(os.path.basename(self.csv_path), self.cols, self.scale_var.get(),
                               s["algos"], s["kmin"], s["kmax"], s["seed"], s["n_null"],
                               cons_algo, cons_k, missing=self.missing_var.get(),
                               pca=self.pca_var.get() or None, log1p=self.log1p_var.get(),
                               n_rounds=s["n_rounds"], null=s["null"], thresholds=thr,
                               preset=self.preset_var.get(),
                               k_rule=self.rule_var.get())
            save_json(cfg, os.path.join(folder, "session.json"), self.summary)
            save_script(cfg, os.path.join(folder, "replay.py"))
            for name, df in (("indices.csv", self.results), ("stability.csv", self.stab),
                             ("evidence_profile.csv", self.prof), ("calibrated.csv", self.cal),
                             ("cluster_trust.csv", self.jac)):
                if df is not None:
                    df.to_csv(os.path.join(folder, name), index=False)
            if self.cons is not None and len(self.cons["labels"]) == len(self.num):
                out = self.num.copy()
                out["cluster"] = self.cons["labels"]
                out["confidence"] = self.cons["conf"]
                out.to_csv(os.path.join(folder, "labels.csv"), index=False)
        except Exception as e:
            messagebox.showerror("Export failed", str(e))
            return
        self.status.config(text=f"Exported to {folder}")


def main():
    App().mainloop()