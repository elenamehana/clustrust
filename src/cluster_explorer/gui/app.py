"""Main window: load a CSV, run indices, stability and consensus in background threads."""
import queue
import threading
import shutil
import tkinter as tk
from tkinter import ttk, filedialog, messagebox   # already there

import os

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from cluster_explorer.core.algorithms import ALGORITHMS, SEED
from cluster_explorer.core.runner import sweep, stability_sweep
from cluster_explorer.core.consensus import consensus
from cluster_explorer.io.loaders import load_csv, prepare
from cluster_explorer.core.calibrate import calibrated_sweep, verdict, INDEX_COLS
from cluster_explorer.io.export import build_config, save_json, save_script

MAX_ROWS_CONSENSUS = 2000  # the co-association matrix has n x n entries


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Clustering Validity Explorer")
        self.geometry("1200x700")
        self.X = None
        self.results = None
        self.stab = None
        self.cal = None
        self.csv_path = None
        self.cols = []
        self.queue = queue.Queue()
        self._build()

    # ---------- layout ----------
    def _build(self):
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")

        ttk.Button(top, text="Load CSV", command=self.load_file).grid(row=0, column=0, padx=4)
        self.file_label = ttk.Label(top, text="No file loaded")
        self.file_label.grid(row=0, column=1, columnspan=9, sticky="w")

        # row 1: shared settings
        self.algo_vars = {}
        for i, name in enumerate(ALGORITHMS):
            var = tk.BooleanVar(value=True)
            self.algo_vars[name] = var
            ttk.Checkbutton(top, text=name, variable=var).grid(row=1, column=i, padx=4, pady=6)

        ttk.Label(top, text="k min").grid(row=1, column=3)
        self.kmin = tk.IntVar(value=2)
        ttk.Spinbox(top, from_=2, to=30, width=4, textvariable=self.kmin).grid(row=1, column=4)
        ttk.Label(top, text="k max").grid(row=1, column=5)
        self.kmax = tk.IntVar(value=8)
        ttk.Spinbox(top, from_=3, to=30, width=4, textvariable=self.kmax).grid(row=1, column=6)
        ttk.Label(top, text="seed").grid(row=1, column=7)
        self.seed = tk.IntVar(value=SEED)
        ttk.Entry(top, width=6, textvariable=self.seed).grid(row=1, column=8, padx=4)

        self.btn_indices = ttk.Button(top, text="Run indices", command=self.run_indices)
        self.btn_indices.grid(row=1, column=9, padx=6)
        self.btn_stab = ttk.Button(top, text="Run stability", command=self.run_stability)
        self.btn_stab.grid(row=1, column=10, padx=6)

        # row 2: consensus settings
        ttk.Label(top, text="Consensus:").grid(row=2, column=0, sticky="e")
        self.cons_algo = tk.StringVar(value=ALGORITHMS[0])
        ttk.Combobox(top, values=list(ALGORITHMS), textvariable=self.cons_algo,
                     width=14, state="readonly").grid(row=2, column=1, columnspan=2, padx=4)
        ttk.Label(top, text="k").grid(row=2, column=3)
        self.cons_k = tk.IntVar(value=4)
        ttk.Spinbox(top, from_=2, to=30, width=4, textvariable=self.cons_k).grid(row=2, column=4)
        self.btn_cons = ttk.Button(top, text="Run consensus", command=self.run_consensus)
        self.btn_cons.grid(row=2, column=5, columnspan=2, padx=6)
        
        # the button and the number of null datasets
        ttk.Label(top, text="Null sets").grid(row=2, column=7)
        self.n_null = tk.IntVar(value=20)
        ttk.Spinbox(top, from_=5, to=100, width=4,
                    textvariable=self.n_null).grid(row=2, column=8)
        self.btn_cal = ttk.Button(top, text="Run calibrated analysis",
                                  command=self.run_calibrated)
        ttk.Button(top, text="Export session", command=self.export_session).grid(
        row=1, column=11, padx=6)
        self.btn_cal.grid(row=2, column=9, columnspan=2, padx=6)
        
        self.status = ttk.Label(self, text="Ready", padding=(8, 0))
        self.status.pack(fill="x")
        self.progress = ttk.Progressbar(self, mode="indeterminate")
        self.progress.pack(fill="x", padx=8, pady=4)

        body = ttk.PanedWindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=8, pady=8)

        # left: results table
        cols = ("algorithm", "k", "silhouette", "calinski_harabasz", "davies_bouldin")
        self.table = ttk.Treeview(body, columns=cols, show="headings", height=20)
        for c in cols:
            self.table.heading(c, text=c)
            self.table.column(c, width=95, anchor="center")
        body.add(self.table, weight=1)

        # right: three tabs, each with its own plot
        self.tabs = ttk.Notebook(body)
        body.add(self.tabs, weight=2)
        self.fig_idx, self.cv_idx = self._make_tab("Indices")
        self.fig_stab, self.cv_stab = self._make_tab("Stability")
        self.fig_cons, self.cv_cons = self._make_tab("Consensus")
        # the evidence tab
        ev = ttk.Frame(self.tabs)
        self.tabs.add(ev, text="Evidence")
        self.verdict_label = ttk.Label(ev, text="Run the calibrated analysis to see the verdict.",
                                       wraplength=520, font=("TkDefaultFont", 11, "bold"),
                                       padding=8)
        self.verdict_label.pack(fill="x")
        self.fig_ev = Figure(figsize=(6, 4), dpi=100)
        self.cv_ev = FigureCanvasTkAgg(self.fig_ev, master=ev)
        self.cv_ev.get_tk_widget().pack(fill="both", expand=True)
        
    def _make_tab(self, title):
        frame = ttk.Frame(self.tabs)
        self.tabs.add(frame, text=title)
        fig = Figure(figsize=(6, 5), dpi=100)
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        return fig, canvas

    # ---------- shared helpers ----------
    def load_file(self):
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if not path:
            return
        try:
            df = load_csv(path)
            self.X, cols = prepare(df)
            self.csv_path, self.cols = path, cols
        except Exception as e:
            messagebox.showerror("Could not load file", str(e))
            return
        self.file_label.config(
            text=f"{path}  |  {self.X.shape[0]} rows, columns used: {', '.join(cols)}")
        self.status.config(text="File loaded. Choose settings and run.")

    def _read_settings(self):
        """Validate the shared settings. Returns (algos, kmin, kmax, seed) or None."""
        if self.X is None:
            messagebox.showinfo("No data", "Load a CSV file first.")
            return None
        algos = [n for n, v in self.algo_vars.items() if v.get()]
        if not algos:
            messagebox.showinfo("No algorithm", "Select at least one algorithm.")
            return None
        try:
            kmin, kmax, seed = self.kmin.get(), self.kmax.get(), self.seed.get()
        except tk.TclError:
            messagebox.showerror("Invalid input", "k min, k max and seed must be whole numbers.")
            return None
        if kmin < 2 or kmax <= kmin or kmax >= len(self.X):
            messagebox.showerror("Invalid k range",
                                 "Need 2 <= k min < k max < number of rows.")
            return None
        return algos, kmin, kmax, seed

    def _set_busy(self, busy, text=None):
        state = "disabled" if busy else "normal"
        for b in (self.btn_indices, self.btn_stab, self.btn_cons, self.btn_cal):
            b.config(state=state)
        if busy:
            self.progress.start(10)
        else:
            self.progress.stop()
        if text:
            self.status.config(text=text)

    def _start(self, label, func, on_done):
        """Run func() in a background thread; call on_done(result) in the GUI thread."""
        self._set_busy(True, label)

        def worker():  # background thread: never touch the GUI here
            try:
                self.queue.put(("done", func(), on_done))
            except Exception as e:
                self.queue.put(("error", str(e), None))

        threading.Thread(target=worker, daemon=True).start()
        self.after(100, self._poll)

    def _poll(self):
        try:
            kind, payload, on_done = self.queue.get_nowait()
        except queue.Empty:
            self.after(100, self._poll)
            return
        self._set_busy(False)
        if kind == "error":
            self.status.config(text="Error")
            messagebox.showerror("Run failed", payload)
        else:
            on_done(payload)

    # ---------- indices ----------
    def run_indices(self):
        s = self._read_settings()
        if s is None:
            return
        algos, kmin, kmax, seed = s
        X = self.X
        self._start("Running indices...",
                    lambda: sweep(X, algorithms=algos, k_range=range(kmin, kmax + 1), seed=seed),
                    self._show_indices)

    def _show_indices(self, res):
        self.results = res
        self.status.config(text=f"Indices done: {len(res)} clusterings scored.")
        self.table.delete(*self.table.get_children())
        for _, r in res.sort_values("silhouette", ascending=False).iterrows():
            self.table.insert("", "end", values=(
                r["algorithm"], int(r["k"]), f"{r['silhouette']:.3f}",
                f"{r['calinski_harabasz']:.1f}", f"{r['davies_bouldin']:.3f}"))

        self.fig_idx.clear()
        metrics = [("silhouette", "higher is better"),
                   ("calinski_harabasz", "higher is better"),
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
        self.fig_idx.tight_layout()
        self.cv_idx.draw()
        self.tabs.select(0)

    # ---------- stability ----------
    def run_stability(self):
        s = self._read_settings()
        if s is None:
            return
        algos, kmin, kmax, seed = s
        X = self.X
        self._start("Running stability (resampling)...",
                    lambda: stability_sweep(X, algorithms=algos,
                                            k_range=range(kmin, kmax + 1), seed=seed),
                    self._show_stability)

    def _show_stability(self, res):
        self.stab = res
        self.status.config(text="Stability done. Values near 1 mean the groups are reproducible.")
        self.fig_stab.clear()
        ax = self.fig_stab.add_subplot(1, 1, 1)
        for name, grp in res.groupby("algorithm"):
            ax.errorbar(grp["k"], grp["stability_mean"], yerr=grp["stability_std"],
                        marker="o", capsize=3, label=name)
        ax.set_xlabel("k")
        ax.set_ylabel("stability (mean ARI over resamples)")
        ax.set_title("Higher = groups change less when the data changes")
        ax.set_ylim(min(0.0, res["stability_mean"].min() - 0.1), 1.05)
        ax.legend(fontsize=8)
        self.fig_stab.tight_layout()
        self.cv_stab.draw()
        self.tabs.select(1)

    # ---------- consensus ----------
    def run_consensus(self):
        if self.X is None:
            messagebox.showinfo("No data", "Load a CSV file first.")
            return
        n = len(self.X)
        if n > MAX_ROWS_CONSENSUS:
            messagebox.showinfo(
                "Too many rows",
                f"Consensus builds an n x n matrix. Limit is {MAX_ROWS_CONSENSUS} rows "
                f"(this file has {n}). Use a smaller sample.")
            return
        try:
            k, seed = self.cons_k.get(), self.seed.get()
        except tk.TclError:
            messagebox.showerror("Invalid input", "k and seed must be whole numbers.")
            return
        if k < 2 or k >= n:
            messagebox.showerror("Invalid k", "Need 2 <= k < number of rows.")
            return
        algo, X = self.cons_algo.get(), self.X
        self._start("Running consensus...",
                    lambda: consensus(algo, X, k, seed=seed),
                    lambda res: self._show_consensus(res, algo, k))

    def _show_consensus(self, res, algo, k):
        labels, C = res
        order = np.argsort(labels, kind="stable")
        sizes = np.bincount(labels)
        self.status.config(text=f"Consensus done ({algo}, k={k}). Group sizes: {sizes.tolist()}")
        self.fig_cons.clear()
        ax = self.fig_cons.add_subplot(1, 1, 1)
        im = ax.imshow(C[np.ix_(order, order)], vmin=0, vmax=1, cmap="viridis")
        ax.set_title(f"Co-association matrix ({algo}, k={k})\n"
                     "sharp bright blocks = trustworthy groups", fontsize=9)
        ax.set_xlabel("rows (sorted by consensus group)")
        ax.set_ylabel("rows (sorted by consensus group)")
        self.fig_cons.colorbar(im, ax=ax, fraction=0.046)
        self.fig_cons.tight_layout()
        self.cv_cons.draw()
        self.tabs.select(2)

    # ---------- calibrated evidence ----------
    def run_calibrated(self):
        s = self._read_settings()
        if s is None:
            return
        algos, kmin, kmax, seed = s
        try:
            n_null = self.n_null.get()
        except tk.TclError:
            messagebox.showerror("Invalid input", "Null sets must be a whole number.")
            return
        if n_null < 5:
            messagebox.showerror("Invalid input", "Use at least 5 null datasets.")
            return
        X = self.X
        self._start(f"Running calibrated analysis ({n_null} null datasets)...",
                    lambda: calibrated_sweep(X, algorithms=algos,
                                             k_range=range(kmin, kmax + 1),
                                             n_null=n_null, seed=seed),
                    self._show_calibrated)

    def _show_calibrated(self, cal):
        self.cal = cal
        v, reason = verdict(cal)
        colors = {"No evidence of clusters": "firebrick",
                  "Weak or ambiguous structure": "darkorange",
                  "Clear structure": "forestgreen"}
        self.verdict_label.config(text=f"{v}\n{reason}", foreground=colors.get(v, "black"))
        self.status.config(text=f"Calibrated analysis done. Verdict: {v}")

        zcols = [c + "_z" for c in INDEX_COLS]
        grid = cal.groupby("k")[zcols].mean().T          # rows = index, columns = k
        self.fig_ev.clear()
        ax = self.fig_ev.add_subplot(1, 1, 1)
        im = ax.imshow(grid.to_numpy(), aspect="auto", cmap="RdYlGn", vmin=-5, vmax=10)
        ax.set_xticks(range(len(grid.columns)))
        ax.set_xticklabels(grid.columns)
        ax.set_yticks(range(len(grid.index)))
        ax.set_yticklabels([c[:-2] for c in grid.index], fontsize=8)
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                ax.text(j, i, f"{grid.iat[i, j]:.1f}", ha="center", va="center", fontsize=8)
        ax.set_xlabel("k")
        ax.set_title("z-score against structureless null data (average over algorithms)\n"
                     "above about 2 = beats noise; Davies-Bouldin is flipped so higher is better",
                     fontsize=8)
        self.fig_ev.colorbar(im, ax=ax, fraction=0.046)
        self.fig_ev.tight_layout()
        self.cv_ev.draw()
        self.tabs.select(3)
        
    def export_session(self):
        s = self._read_settings()
        if s is None:
            return
        algos, kmin, kmax, seed = s
        folder = filedialog.askdirectory(title="Choose a folder for the export")
        if not folder:
            return
        dest = os.path.join(folder, os.path.basename(self.csv_path))
        if os.path.abspath(dest) != os.path.abspath(self.csv_path):
            shutil.copy2(self.csv_path, dest)      # the data travels with the export
        cfg = build_config(os.path.basename(self.csv_path), self.cols, "standard", algos,
                           kmin, kmax, seed, self.n_null.get(),
                           self.cons_algo.get(), self.cons_k.get())
        v = reason = None
        if self.cal is not None:
            v, reason = verdict(self.cal)
        try:
            save_json(cfg, os.path.join(folder, "session.json"), v, reason)
            save_script(cfg, os.path.join(folder, "replay.py"))
            for name, df in (("indices.csv", self.results), ("stability.csv", self.stab),
                             ("calibrated.csv", self.cal)):
                if df is not None:
                    df.to_csv(os.path.join(folder, name), index=False)
        except Exception as e:
            messagebox.showerror("Export failed", str(e))
            return
        self.status.config(text=f"Exported to {folder}")  

def main():
    App().mainloop()