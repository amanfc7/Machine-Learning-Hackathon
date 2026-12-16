"""Interactive CRF-QA triage viewer (matplotlib widgets, no web server needed).

    uv run python app/dashboard.py [--results results/cryoet_crfqa] [--data-dir data/CryoET_Synaptic_Vesicle]

Layout: triage queue (click a tomogram), slice view with the selected
candidate contour + CRF-QA heatmap + ROI boxes, z slider, energy breakdown bars,
and buttons to jump to ROI 1-3 or step through the queue.
Keys: up/down = z, n/p = next/previous tomogram, 1/2/3 = jump to ROI.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

if "--headless" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.widgets import Button, CheckButtons, Slider  # noqa: E402

from src.crfqa.crf_energy import TERM_NAMES  # noqa: E402
from src.crfqa.loaders import discover_cryoet_volumes, load_binary_mask, normalize_volume, read_volume  # noqa: E402
from src.crfqa.plot_style import HEAT, SERIES, TERM_COLORS, TEXT  # noqa: E402
from src.crfqa.ranker import standardize_within_volume  # noqa: E402


class TriageDashboard:
    def __init__(self, results: Path, data_dir: Path):
        self.results = results
        self.triage = pd.read_csv(results / "triage_queue.csv")
        self.rankings = pd.read_csv(results / "candidate_rankings.csv", dtype={"candidate_id": str})
        summary = json.loads((results / "evaluation_summary.json").read_text())
        self.weights = np.asarray([summary["calibrated_weights"][t] for t in TERM_NAMES])
        self.rois = summary["regions_of_interest"]
        self.entries = {e.volume_id: e for e in discover_cryoet_volumes(data_dir)}
        self.queue = list(self.triage["volume_id"])
        self.position = 0
        self.show = {"heatmap": True, "contour": True, "GT": True}
        self._build()
        self.load(self.queue[0])

    # ---------------------------------------------------------------- layout
    def _build(self):
        self.fig = plt.figure(figsize=(15, 8.5))
        self.fig.canvas.manager.set_window_title("CRF-QA triage dashboard") if self.fig.canvas.manager else None
        self.ax_queue = self.fig.add_axes((0.02, 0.08, 0.17, 0.86))
        self.ax_image = self.fig.add_axes((0.22, 0.14, 0.46, 0.80))
        self.ax_energy = self.fig.add_axes((0.74, 0.45, 0.24, 0.48))
        self.ax_info = self.fig.add_axes((0.72, 0.14, 0.26, 0.25))
        self.ax_info.axis("off")
        self.slider = Slider(self.fig.add_axes((0.25, 0.06, 0.40, 0.025)), "z", 0, 1, valinit=0, valstep=1)
        self.slider.on_changed(lambda _: self.draw_slice())
        self.buttons = []
        for k in range(3):
            button = Button(self.fig.add_axes((0.72 + 0.065 * k, 0.05, 0.06, 0.04)), f"ROI {k + 1}")
            button.on_clicked(lambda _, k=k: self.jump_to_roi(k))
            self.buttons.append(button)
        for label, offset, step in (("◀ prev", 0.915, -1), ("next ▶", 0.955, 1)):
            button = Button(self.fig.add_axes((offset - 0.02, 0.05, 0.04, 0.04)), label)
            button.on_clicked(lambda _, step=step: self.step(step))
            self.buttons.append(button)
        self.checks = CheckButtons(self.fig.add_axes((0.72, 0.005, 0.2, 0.04)), list(self.show),
                                   list(self.show.values()))
        for text in self.checks.labels:
            text.set_fontsize(8)
        self.checks.on_clicked(self.toggle)
        self.fig.canvas.mpl_connect("pick_event", self.on_pick)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

    def draw_queue(self):
        ax = self.ax_queue
        ax.clear()
        ax.set_title("Triage queue (click)", fontsize=10)
        ax.axis("off")
        shown = self.queue[:40]
        for i, vid in enumerate(shown):
            row = self.triage[self.triage["volume_id"] == vid].iloc[0]
            selected = vid == self.volume_id
            text = ax.text(0.0, 1 - i / len(shown), f"{int(row['review_priority']):>2}. {vid}  {row['risk_score']:+.2f}",
                           fontsize=7.5, family="monospace", transform=ax.transAxes, picker=True,
                           color=SERIES[7] if selected else TEXT, weight="bold" if selected else "normal")
            text.volume_id = vid

    # ---------------------------------------------------------------- data
    def load(self, volume_id: str):
        self.volume_id = volume_id
        self.position = self.queue.index(volume_id)
        entry = self.entries[volume_id]
        self.image = normalize_volume(read_volume(entry.image_path))
        group = self.rankings[self.rankings["volume_id"] == volume_id].sort_values("rank")
        self.group = group
        best = str(group.iloc[0]["candidate_id"])
        path = dict(entry.predictions)[best]
        self.mask = load_binary_mask(path, self.image.shape)
        self.reference = (load_binary_mask(entry.ground_truth_path, self.image.shape)
                          if entry.ground_truth_path is not None else None)
        heatmap_path = self.results / "error_maps" / f"{volume_id}_heatmap.mrc"
        self.heatmap = read_volume(heatmap_path).astype(np.float32) if heatmap_path.is_file() else None
        self.slider.valmax = self.image.shape[0] - 1
        self.slider.ax.set_xlim(0, self.slider.valmax)
        rois = self.rois.get(volume_id, [])
        z = (rois[0]["start_zyx"][0] + rois[0]["end_zyx"][0]) // 2 if rois else self.image.shape[0] // 2
        self.draw_queue()
        self.draw_energy()
        self.draw_info()
        self.slider.set_val(min(z, self.image.shape[0] - 1))

    # ---------------------------------------------------------------- drawing
    def draw_slice(self):
        z = int(self.slider.val)
        ax = self.ax_image
        ax.clear()
        image = self.image[z]
        ax.imshow(image, cmap="gray", vmin=np.percentile(image, 1), vmax=np.percentile(image, 99))
        if self.show["heatmap"] and self.heatmap is not None:
            ax.imshow(self.heatmap[z], cmap=HEAT, vmin=0, vmax=1)
        if self.show["contour"] and self.mask[z].any():
            ax.contour(self.mask[z], levels=[0.5], colors=[SERIES[0]], linewidths=0.8)
        if self.show["GT"] and self.reference is not None and self.reference[z].any():
            ax.contour(self.reference[z], levels=[0.5], colors=[SERIES[5]], linewidths=0.8, linestyles="--")
        for k, roi in enumerate(self.rois.get(self.volume_id, [])):
            (z0, y0, x0), (z1, y1, x1) = roi["start_zyx"], roi["end_zyx"]
            inside = z0 <= z < z1
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=SERIES[2],
                                   linewidth=1.8 if inside else 0.7, linestyle="-" if inside else ":"))
            ax.text(x0 + 2, y0 + 10, f"ROI{k + 1}", color=SERIES[2], fontsize=8, weight="bold")
        ax.set_title(f"{self.volume_id}  z={z}/{self.image.shape[0] - 1}   blue = selected pred_"
                     f"{self.group.iloc[0]['candidate_id']}" + ("   green dashed = GT" if self.reference is not None else ""),
                     fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        self.fig.canvas.draw_idle()

    def draw_energy(self):
        ax = self.ax_energy
        ax.clear()
        features = self.group[[f"phi_{t}" for t in TERM_NAMES]].to_numpy()
        contributions = standardize_within_volume(features) * self.weights
        y = np.arange(len(self.group))[::-1]
        pos, neg = np.zeros(len(y)), np.zeros(len(y))
        for t, term in enumerate(TERM_NAMES):
            values = contributions[:, t]
            ax.barh(y, values, left=np.where(values >= 0, pos, neg), color=TERM_COLORS[term],
                    edgecolor="white", height=0.7, label=term)
            pos += np.maximum(values, 0)
            neg += np.minimum(values, 0)
        ax.scatter(contributions.sum(axis=1), y, marker="|", s=120, color=TEXT, zorder=3)
        labels = [f"#{r} {c}" + (f" D={d:.3f}" if np.isfinite(d) else "")
                  for r, c, d in zip(self.group["rank"], self.group["candidate_id"], self.group["dice"])]
        ax.set_yticks(y, labels, fontsize=7)
        ax.axvline(0, color="#666666", linewidth=0.8)
        ax.legend(fontsize=7, ncol=2, loc="lower right")
        ax.set_title("Energy breakdown (lower = better)", fontsize=10)

    def draw_info(self):
        ax = self.ax_info
        ax.clear()
        ax.axis("off")
        row = self.triage[self.triage["volume_id"] == self.volume_id].iloc[0]
        lines = [
            f"Review priority: {int(row['review_priority'])} / {len(self.triage)}",
            f"Risk score:      {row['risk_score']:+.3f}",
            f"  Var_k E:       {row['energy_variance']:.3f}",
            f"  min_k E:       {row['minimum_energy']:+.3f}",
            f"Shape (z,y,x):   {self.image.shape}",
        ]
        for k, roi in enumerate(self.rois.get(self.volume_id, [])):
            lines.append(f"ROI{k + 1}: z{roi['start_zyx'][0]}-{roi['end_zyx'][0]} "
                         f"y{roi['start_zyx'][1]}-{roi['end_zyx'][1]} x{roi['start_zyx'][2]}-{roi['end_zyx'][2]}"
                         f"  ({roi['mean_error']:.2f})")
        ax.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=8)

    # ---------------------------------------------------------------- events
    def jump_to_roi(self, index: int):
        rois = self.rois.get(self.volume_id, [])
        if index < len(rois):
            self.slider.set_val((rois[index]["start_zyx"][0] + rois[index]["end_zyx"][0]) // 2)

    def step(self, delta: int):
        self.load(self.queue[(self.position + delta) % len(self.queue)])

    def toggle(self, label: str):
        self.show[label] = not self.show[label]
        self.draw_slice()

    def on_pick(self, event):
        vid = getattr(event.artist, "volume_id", None)
        if vid:
            self.load(vid)

    def on_key(self, event):
        if event.key in ("up", "down"):
            self.slider.set_val(np.clip(self.slider.val + (1 if event.key == "up" else -1), 0, self.slider.valmax))
        elif event.key in ("n", "p"):
            self.step(1 if event.key == "n" else -1)
        elif event.key in ("1", "2", "3"):
            self.jump_to_roi(int(event.key) - 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="CRF-QA triage dashboard")
    parser.add_argument("--results", type=Path, default=Path("results/cryoet_crfqa"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/CryoET_Synaptic_Vesicle"))
    parser.add_argument("--headless", action="store_true", help="Render a screenshot instead of a window.")
    args = parser.parse_args()
    dashboard = TriageDashboard(args.results, args.data_dir)
    if args.headless:
        out = args.results / "plots" / "16_dashboard_screenshot.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        dashboard.fig.savefig(out, dpi=110)
        print(f"Saved {out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
