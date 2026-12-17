"""Streamlit dashboard for reviewing ranked CryoET segmentation candidates.

Run with ``uv run streamlit run app/dashboard.py`` after generating CRF-QA results.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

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
        self.weights = np.asarray([summary["term_weights"][t] for t in TERM_NAMES])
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


@st.cache_data(show_spinner=False, max_entries=2)
def load_case(results_dir: str, data_dir: str, volume_id: str):
    """Image, selected candidate, optional GT and heatmap for one volume.

    Works for any 3D dataset laid out as image/, segmentations/, sample_groundtruth/ and for
    any method whose results directory has candidate_rankings.csv (columns volume_id,
    candidate_id, file, rank) and error_maps/<volume>_heatmap.(mrc|tif).
    """
    root = Path(data_dir)
    image_path = next((root / "image").glob(f"{volume_id}.tif*"), None)
    if image_path is None:
        raise FileNotFoundError(f"No image for {volume_id} under {root / 'image'}")
    image = normalize_volume(read_volume(image_path))
    rankings = pd.read_csv(Path(results_dir) / "candidate_rankings.csv", dtype={"candidate_id": str})
    group = rankings[rankings["volume_id"] == volume_id].sort_values("rank")
    if group.empty:
        raise ValueError(f"No candidate rankings found for {volume_id}.")
    best_file = Path(str(group.iloc[0]["file"])).name
    mask = load_binary_mask(root / "segmentations" / best_file, image.shape)
    gt_path = next((root / "sample_groundtruth").glob(f"{volume_id}_gt.tif*"), None)
    reference = load_binary_mask(gt_path, image.shape) if gt_path is not None else None
    heatmap = None
    for suffix in (".mrc", ".tif"):
        heatmap_path = Path(results_dir) / "error_maps" / f"{volume_id}_heatmap{suffix}"
        if heatmap_path.is_file():
            heatmap = read_volume(heatmap_path).astype(np.float32)
            if heatmap.max() > 1.0:  # uint8 export (0-255)
                heatmap /= 255.0
            break
    return image, mask, reference, heatmap, group


def heatmap_slice(heatmap: np.ndarray, z: int, shape: tuple[int, int, int]) -> np.ndarray:
    """Slice z of a heatmap that may be exported block-downsampled, back at image resolution."""
    factor = max(1, int(round(shape[0] / heatmap.shape[0])))
    plane = heatmap[min(z // factor, heatmap.shape[0] - 1)]
    fy, fx = (max(1, int(round(n / m))) for n, m in zip(shape[1:], plane.shape))
    return np.repeat(np.repeat(plane, fy, axis=0), fx, axis=1)[:shape[1], :shape[2]]


def main() -> None:
    st.set_page_config(page_title="Segmentation QA triage", layout="wide")
    st.title("Segmentation QA triage")

    with st.sidebar:
        st.header("Review queue")
        results_dir = Path(st.text_input("Results directory", "results/cryoet_crfqa"))
        data_dir = Path(st.text_input("Data directory (image/, segmentations/)", "data/cryoet"))

    required = (results_dir / "triage_queue.csv", results_dir / "candidate_rankings.csv",
                results_dir / "evaluation_summary.json")
    if not all(path.is_file() for path in required):
        st.error("Run the CRF-QA pipeline or the review stage (src/review/triage_review.py) first, "
                 "then point the dashboard at its results directory.")
        st.stop()

    triage = pd.read_csv(required[0])
    summary = json.loads(required[2].read_text())
    if triage.empty:
        st.warning("The triage queue is empty.")
        st.stop()

    ordered_ids = triage["volume_id"].tolist()
    labels = {
        row.volume_id: f"{int(row.review_priority):02d}  {row.volume_id}  risk {row.risk_score:+.3f}"
        for row in triage.itertuples()
    }
    with st.sidebar:
        selected_id = st.selectbox("Tomogram", ordered_ids, format_func=labels.__getitem__)

    try:
        image, mask, reference, heatmap, group = load_case(str(results_dir), str(data_dir), selected_id)
    except Exception as error:
        st.error(f"Could not load {selected_id}: {error}")
        st.stop()

    rois = summary.get("regions_of_interest", {}).get(selected_id, [])
    slice_key = f"slice_{selected_id}"
    initial_z = ((rois[0]["start_zyx"][0] + rois[0]["end_zyx"][0]) // 2
                 if rois else image.shape[0] // 2)
    if slice_key not in st.session_state:
        st.session_state[slice_key] = min(initial_z, image.shape[0] - 1)

    with st.sidebar:
        st.subheader("Slice and overlays")
        roi_columns = st.columns(3)
        for index, column in enumerate(roi_columns):
            if index < len(rois):
                roi = rois[index]
                center_z = (roi["start_zyx"][0] + roi["end_zyx"][0]) // 2
                column.button(
                    f"ROI {index + 1}",
                    key=f"roi_{selected_id}_{index}",
                    on_click=lambda key=slice_key, z=center_z: st.session_state.__setitem__(key, z),
                    width="stretch",
                )
            else:
                column.button(f"ROI {index + 1}", disabled=True, key=f"roi_disabled_{selected_id}_{index}",
                              width="stretch")
        z = st.slider("Z slice", 0, image.shape[0] - 1, key=slice_key)
        show_heatmap = st.checkbox("Error heatmap", value=True)
        show_prediction = st.checkbox("Best candidate", value=True)
        show_reference = st.checkbox("Ground truth", value=reference is not None, disabled=reference is None)
        st.dataframe(triage[["review_priority", "volume_id", "risk_score"]], hide_index=True,
                     width="stretch", height=300)

    row = triage[triage["volume_id"] == selected_id].iloc[0]
    image_column, detail_column = st.columns((1.6, 1), gap="large")
    with image_column:
        figure, axis = plt.subplots(figsize=(8, 7))
        slice_image = image[z]
        axis.imshow(slice_image, cmap="gray", vmin=np.percentile(slice_image, 1),
                    vmax=np.percentile(slice_image, 99))
        if show_heatmap and heatmap is not None:
            axis.imshow(heatmap_slice(heatmap, z, image.shape), cmap=HEAT, vmin=0, vmax=1, alpha=0.65)
        if show_prediction and mask[z].any():
            axis.contour(mask[z], levels=[0.5], colors=[SERIES[0]], linewidths=0.9)
        if show_reference and reference is not None and reference[z].any():
            axis.contour(reference[z], levels=[0.5], colors=[SERIES[5]], linewidths=0.9, linestyles="--")
        for index, roi in enumerate(rois):
            (z0, y0, x0), (z1, y1, x1) = roi["start_zyx"], roi["end_zyx"]
            axis.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                     edgecolor=SERIES[2], linewidth=1.8 if z0 <= z < z1 else 0.7,
                                     linestyle="-" if z0 <= z < z1 else ":"))
            axis.text(x0 + 2, y0 + 10, f"ROI {index + 1}", color=SERIES[2], fontsize=8, weight="bold")
        axis.set_title(f"{selected_id}  |  z={z}/{image.shape[0] - 1}")
        axis.set_axis_off()
        figure.tight_layout()
        st.pyplot(figure, width="stretch")
        plt.close(figure)

    with detail_column:
        st.subheader("Triage summary")
        st.metric("Review priority", f"{int(row['review_priority'])} / {len(triage)}")
        st.metric("Risk score", f"{row['risk_score']:+.3f}")
        metric_columns = st.columns(2)
        if "energy_variance" in row:  # CRF-QA results
            metric_columns[0].metric("Energy variance", f"{row['energy_variance']:.3f}")
            metric_columns[1].metric("Minimum energy", f"{row['minimum_energy']:+.3f}")
        else:  # external method via the review stage
            if pd.notna(row.get("est_dice_selected", np.nan)):
                metric_columns[0].metric("Estimated Dice of pick", f"{row['est_dice_selected']:.3f}")
            if pd.notna(row.get("score_margin", np.nan)):
                metric_columns[1].metric("Score margin to #2", f"{row['score_margin']:.4f}")
        if pd.notna(row.get("true_dice_selected", np.nan)):
            st.caption(f"Validation only: true Dice of the pick {row['true_dice_selected']:.3f}")
        st.caption(f"Volume shape (z, y, x): {image.shape}  |  Best candidate: {group.iloc[0]['candidate_id']}")

        phi_columns = [f"phi_{term}" for term in TERM_NAMES]
        y_positions = np.arange(len(group))[::-1]
        labels_y = [f"#{rank}  {candidate}" for rank, candidate in zip(group["rank"], group["candidate_id"])]
        energy_figure, energy_axis = plt.subplots(figsize=(7, 4.5))
        if all(column in group for column in phi_columns):
            features = group[phi_columns].to_numpy()
            contributions = standardize_within_volume(features) * np.asarray(
                [summary["term_weights"][term] for term in TERM_NAMES]
            )
            positive, negative = np.zeros(len(group)), np.zeros(len(group))
            for term_index, term in enumerate(TERM_NAMES):
                values = contributions[:, term_index]
                energy_axis.barh(y_positions, values, left=np.where(values >= 0, positive, negative),
                                 color=TERM_COLORS[term], edgecolor="white", height=0.7, label=term)
                positive += np.maximum(values, 0)
                negative += np.minimum(values, 0)
            energy_axis.scatter(contributions.sum(axis=1), y_positions, marker="|", s=120, color=TEXT, zorder=3)
            energy_axis.axvline(0, color="#666666", linewidth=0.8)
            energy_axis.legend(fontsize=8, ncol=2, loc="lower right")
            energy_axis.set_title("Candidate energy contributions (lower is better)")
        else:
            column = "est_dice" if "est_dice" in group and group["est_dice"].notna().all() else "score"
            energy_axis.barh(y_positions, group[column].to_numpy(), color=SERIES[0], height=0.7)
            low = float(group[column].min())
            energy_axis.set_xlim(low - 0.1 * (float(group[column].max()) - low + 1e-9), None)
            energy_axis.set_title(f"Candidates by rank ({column}, higher is better)")
        energy_axis.set_yticks(y_positions, labels_y, fontsize=8)
        energy_figure.tight_layout()
        st.pyplot(energy_figure, width="stretch")
        plt.close(energy_figure)

        if rois:
            st.subheader("Priority regions")
            st.dataframe(pd.DataFrame([
                {"ROI": index + 1, "Z": f"{roi['start_zyx'][0]}–{roi['end_zyx'][0]}",
                 "Y": f"{roi['start_zyx'][1]}–{roi['end_zyx'][1]}",
                 "X": f"{roi['start_zyx'][2]}–{roi['end_zyx'][2]}", "Mean error": roi["mean_error"]}
                for index, roi in enumerate(rois)
            ]), hide_index=True, width="stretch")


if __name__ == "__main__":
    main()
