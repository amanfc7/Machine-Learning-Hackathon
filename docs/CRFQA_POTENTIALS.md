# The Four CRF-QA Potentials

This guide explains the four scores used to compare candidate CryoET segmentations. In this project they are called **potentials** ($\varphi$); their weighted sum is the candidate's **energy**. Each potential checks a different kind of evidence, and lower values indicate a better candidate for that term.

For candidate mask $y_k$ and tomogram image $x$, the combined energy is

$$
E_w(y_k \mid x) = w_{\mathrm{cons}}\varphi_{\mathrm{cons}} + w_{\mathrm{app}}\varphi_{\mathrm{app}} + w_{\mathrm{edge}}\varphi_{\mathrm{edge}} + w_{\mathrm{phys}}\varphi_{\mathrm{phys}}.
$$

The partition function in the CRF probability is the same for every candidate of a given tomogram, so it cancels when comparing those candidates. In practice, the potentials are first standardised across candidates **within that tomogram**; the default weights are equal, $w_t = 0.25$. The candidate with the lowest resulting energy ranks first. This score is for within-tomogram ranking, not an absolute quality scale between different tomograms.

## 1. Consensus: does this candidate agree with the others?

The consensus potential compares a candidate with a soft vote from the other segmentation models. Each model gets a reliability weight based on how much it agrees with the ensemble; outlier models get less influence. For candidate $k$, its own prediction is left out when constructing the consensus $P_{-k}$, so it cannot improve its score merely by voting for itself.

The potential is cross-entropy between the candidate's binary labels and the other models' voxelwise foreground probabilities:

$$
\varphi_{\mathrm{cons}}(y_k) = -\frac{1}{\sum_i P_{-k,i}}\sum_i \left[y_{k,i}\log P_{-k,i} + (1-y_{k,i})\log(1-P_{-k,i})\right].
$$

**What it catches:** isolated foreground speckles, missing regions, or boundaries that disagree with the other candidates.

**What it can miss:** an error shared by most or all candidates. Consensus is useful evidence, not ground truth. Here, candidates are degraded copies of one another, so agreement can leak information about the hidden reference and should be interpreted with that limitation in mind.

## 2. Appearance: do the labelled voxels look like foreground?

This term asks whether the image intensities inside and outside the mask fit two class-conditional appearance models. The models are Gaussian mixtures fitted to high-agreement foreground and background regions from the leave-one-out consensus. The current configuration uses two Gaussian components per class.

Let $\ell_i = \log p(I_i\mid\mathrm{fg}) - \log p(I_i\mid\mathrm{bg})$ be the image's foreground-versus-background log-likelihood ratio at voxel $i$. The implementation scores the candidate's foreground voxels, normalised by the expected foreground size:

$$
\varphi_{\mathrm{app}}(y_k) = -\frac{\sum_{i:y_{k,i}=1}\ell_i}{\sum_i P_{-k,i}}.
$$

**What it catches:** over-segmentation into voxels that look like background, or under-segmentation that omits voxels with foreground-like intensity.

**What it can miss:** boundaries whose image contrast is weak or ambiguous, and errors when the fitted appearance distributions do not represent the tomogram well. This term uses the image, but its class models are seeded from consensus regions.

## 3. Edge: is the boundary sitting on an image edge?

The edge potential uses a contrast-sensitive Potts cost on neighbouring voxels. A label transition is cheap at a strong image gradient and costly in a flat region. CryoET's missing wedge makes the z direction less reliable, so z faces are down-weighted and boundary perturbations are tested only in-plane.

Rather than simply summing boundary costs (which tends to favour shorter boundaries), the implementation compares the candidate's mean cost per boundary face with the cost after a one-voxel erosion and dilation:

$$
\varphi_{\mathrm{edge}}(y) = \bar E(y) - \min\left(\bar E(y\ominus B),\;\bar E(y\oplus B)\right).
$$

Here $B$ is a 4-connected in-plane neighbourhood. A **negative** value means neither small boundary move improves the fit: the current boundary is a local minimum of the image-edge cost. A **positive** value means erosion or dilation would put the boundary on more convincing edges, suggesting a shifted boundary.

**What it catches:** boundaries that are too far inside or outside image-supported membrane edges.

**What it can miss:** mistakes with no usable intensity edge. This is the only one of the four potentials that uses only the image and the candidate mask, not the other predictions.

## 4. Physics: does the mask have plausible object shapes and sizes?

The physics potential examines 6-connected foreground components. It adds three penalties, each expressed as a fraction of foreground volume:

1. **Small fragments:** foreground mass in components smaller than 20 voxels.
2. **Merged blobs:** foreground mass in components larger than 16,000 voxels.
3. **Low sphericity:** a size-weighted penalty when components of at least 200 voxels fall below sphericity 0.55.

For component $c$, voxel count $V_c$ and exposed-face surface area $A_c$, sphericity is

$$
\psi_c = \frac{\pi^{1/3}(6V_c)^{2/3}}{A_c}.
$$

The thresholds are configuration values, not universal biological laws. The merge threshold is motivated by the approximate voxel count of a 50 nm vesicle at the dataset's 15.84 Å voxel spacing; small components may include both noise and legitimate fine structures.

**What it catches:** noisy disconnected speckles, implausibly large merged objects, and objects that are much less round than expected for vesicles.

**What it can miss:** anatomically wrong masks that nevertheless have plausible component sizes and shapes. It is a structural prior, not an image-boundary check.

## Putting the terms together

The four terms are complementary: consensus checks agreement, appearance checks intensity, edge checks boundary placement, and physics checks component morphology. A candidate can be strong on one term and weak on another, so the dashboard shows the per-term contributions alongside the total ranking energy.

Before combination, each term is centred by its median and divided by its standard deviation across candidates in the same tomogram. This keeps terms with different raw numeric scales comparable. The default equal weights then give each standardised term equal influence. A low total energy means a candidate is preferred by this set of heuristics; it is not a guarantee of correctness, especially when all candidates share the same failure.

Implementation and full method details: [CRF-QA on CryoET](CRFQA_CryoET.md), especially its diagnostic-energy section. The calculations live in [crf_energy.py](../src/crfqa/crf_energy.py), with thresholds and default weights in [config.py](../src/crfqa/config.py).