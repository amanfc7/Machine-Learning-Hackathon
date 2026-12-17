## Feature engineering

All features are computed **without ground truth**, from the candidate label itself and the
image it segments. One implementation serves 2D and 3D ([fs_common.py](../experiments/final_sweep/fs_common.py)).
Before any feature is computed the image is normalised: clipped to its 1st–99th percentile,
then zero mean and unit variance. A Gaussian-smoothed copy and its gradient magnitude are
precomputed. The median gradient magnitude serves as a robust noise scale σ, because in these
images most voxels are flat and their gradient is noise.

Smoothing per dataset: CryoET σ = (0.5, 1, 1) voxels in (z, y, x), with less smoothing along z
because of the missing wedge. Placenta σ = 1. FIB-SEM σ = 1 px.

### A. Label-shape features (label only)

| Feature | Definition | Why |
|---|---|---|
| `fg_frac` | labelled share of the volume | over- or under-segmentation shifts it |
| `shift_dice_{z,y,x}` | Dice of the label with itself shifted by one voxel along the axis | ragged or speckled labels lose overlap when shifted |
| `obj_per_mvox` | 26-connected objects per million voxels | fragmentation |
| `small_obj_share`, `small_fg_share` | share of objects / of labelled voxels in objects below *s* voxels (CryoET 100; placenta 125 at half resolution; FIB-SEM 50 px) | speckle and debris |
| `largest_obj_share`, `log_median_obj_size`, `obj_size_cv` | object-size distribution | merges and splits change it |
| `shape_score`, `shape_deficit` | size-weighted isoperimetric ratio π^(1/3)(6V)^(2/3)/A of objects ≥ 200 voxels; deficit below 0.55 | vesicles are near-spherical (CryoET only) |
| `surface_ratio`, `erode2_survival` | boundary voxels / labelled voxels; share surviving two erosions | thin, ragged or hollow labels |
| `cavities_per_mvox`, `cavity_mass` | small enclosed holes per Mvox; enclosed-hole volume / label volume | missed interiors |
| `fill_gain_z` | labelled voxels after slice-wise hole filling / before | closed rings in a slice (vesicle membranes without lumen) |
| `roughness` | voxels changed by a 3×3(×3) opening then closing / labelled voxels | jagged boundaries |

### B. Image–label features (does the image support this label?)

| Feature | Definition | Why |
|---|---|---|
| `edge_local_opt` | −(E(y) − min(E(erode y), E(dilate y))), where E is the mean Potts affinity exp(−g²/2σ²) over the label's cut faces (g = max gradient of the two voxels) | positive when the boundary sits on a local optimum of the image edges; shifted or bloated boundaries lie on flat image |
| `edge_cut_affinity` | −E(y) | mean flatness under the boundary |
| `boundary_grad` | log(mean gradient on the boundary / σ) | boundaries should lie on edges |
| `edge_peak` | (gradient on the boundary − gradient on shells 1–3 voxels inside and outside) / σ | the boundary should be the ridge, not next to it |
| `contrast_shell`, `contrast_local` | \|mean(inside) − mean(outside shell)\| / pooled SD, for the whole label and for its 1–3-voxel inner shell | separation of the two sides |
| `fisher_global` | (μ_fg − μ_bg)² / (σ²_fg + σ²_bg) | global separability |
| `fg_homogeneity` | −SD of intensity inside the label | leaks into background add variance |
| `app_llr_sum`, `app_llr_mean` | log-likelihood ratio of foreground vs background 2-component Gaussian mixtures, fitted on **this label's** eroded core and far background, summed / averaged over the label | does the intensity inside look like the label's own foreground? |
| `misfit_fg`, `misfit_shell` | −share of label voxels whose intensity is more likely background; −share of outer-shell voxels more likely foreground | missed or extra regions |
| `otsu_dice_band` | Dice between the label and an Otsu threshold of the image inside a band of 5 voxels (CryoET; 3 for placenta) around the label | agreement with the segmentation the image itself suggests |

### C. Features from the `aman-ml-results` branch (3D)

The features from `src/feature_extraction.py`, computed earlier on all 576 3D predictions on
deterministically sampled slices: foreground fraction and its per-slice SD and CV, mean IoU
of adjacent slices, component count (mean, SD), median and largest component size,
boundary gradient (mean, and ratio to the image's mean gradient), foreground intensity
mean and SD, absolute foreground–background contrast, regional occupancy SD. Aman's
`inter_prediction_disagreement` is agreement-based and is used only as the reference.

### D. Agreement (reference only for 3D; a separate feature group for FIB-SEM)

Mean Dice against the other candidates (3D). For FIB-SEM: mean macro Dice against the other
slots, plus "lone dissent": pixels where the other three slots agree and this one differs
(share, share in blobs ≥ 50 px, blobs per Mpx).

### FIB-SEM specifics

Labels are multi-class (0, 1, 2, 3, 4). Groups A and B are computed **per class** (prefix
`c<k>_`), and the image terms are also averaged over the foreground classes, weighted by
area. Whole-label terms: boundary density (share of pixels touching another class),
roughness, speckle components and small holes per Mpx, number of classes present. For
XGBoost every feature is also expressed **relative to the other slots of the same image**
(`rel_*`: z-score across the 4 slots), because the task is to choose within an image.

### Within-volume standardisation

For 3D ranking, every feature is z-scored across the candidates of its own volume. Absolute
levels differ between volumes (contrast, density), but the ranking only needs the order
inside a volume.

## How risky regions are detected

For any candidate label, three GT-free maps are computed and scaled to [0, 1]
(`fs_common.risk_maps`):

1. **Edge map.** At every label cut face, the Potts penalty exp(−g²/2σ²), accumulated on the
   two voxels of the face, then smoothed (σ = 1). It is high where the label places a
   boundary on flat image, i.e. where no image edge justifies one.
2. **Appearance map.** Two-component Gaussian mixtures for foreground and background are
   fitted on the label's own eroded core and far background. Each foreground voxel gets
   P(background | intensity), and each background voxel within 3 voxels of the label gets
   P(foreground | intensity). It is high where the intensity contradicts the label.
3. **Morphology map.** Voxels of implausible objects: fragments below the size threshold,
   non-spherical vesicles (CryoET, shape score < 0.55) and small enclosed cavities.

The **combined map** is the mean of the three, smoothed. **Review regions** are the 3
non-overlapping windows with the highest mean combined risk: 64³ voxels for CryoET (clipped
to the volume's depth), 32³ at half resolution (= 64³ µm-voxels at full) for placenta, and
128×128 px for FIB-SEM. They are found with a separable box-sum on a 4× coarser grid and
greedy non-maximum suppression.

Supervised alternatives, validated identically: the **U-Net error model** (3D) and a
**pixel-level XGBoost** (FIB-SEM). The pixel XGBoost's inputs are the three maps, gradient,
intensity, local SD, distance to the nearest class boundary and class id. Its target is
"label ≠ proofread", trained with scene-grouped CV.

Validation: voxel AUROC and average precision of each map against the true error voxels
(candidate ≠ GT), over every voxel and within 3 voxels of the candidate's boundary (a band
defined without GT that holds most errors), and the share of error voxels captured by the
top-3 review regions.
