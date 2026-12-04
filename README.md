# Field of view and detection loss in measurements of the integrated quantum metric

[Letter](paper/letter.pdf) · [Supplemental Material](paper/supplement.pdf) · [Letter source](paper/letter.tex) · [Supplement source](paper/supplement.tex)

This study asks how much of a two-dimensional band insulator a number-resolving microscope must see to recover the signed, integrated mixed quantum metric. Each frame is one independent preparation. The detector counts particles in each cell with a common known independent efficiency and erases the labels of its two co-located orbitals. Hopping range is measured in the square-lattice maximum norm. The paper assumes zero temperature, one occupied band and uniform spectral bounds.

Two samples of hopping range two give precisely the same complete 3-by-3 photo law and different integrated metrics. A three-cell observable in a 4-by-4 photo distinguishes them. At that first resolving square, a specified pair needs order `p^(-4)` frames for fixed-error testing at low detection efficiency `p`. For the full fixed model class, a sufficiently large square identifies the metric stably. Its best worst-case mean absolute error has order `min(1, 1/(p L sqrt(N)))` for side `L` and `N` frames. The sufficient size and stability constants for general dispersive bands are existential. Supplement S5 gives a computable truncation interval at arbitrary finite size and a solvable dispersive benchmark.

## Run the checks

From the repository root, use Python 3.11 with NumPy for the two Bloch-kernel enumeration scripts below. Retain Python assertions when running the checks.

```text
python -B code/check_visibility_thresholds.py
python -B code/check_motif_efficiency.py
python -B code/check_detection_rate.py
python -B code/check_rational_band.py
```

| File | Calculation |
| --- | --- |
| `check_visibility_thresholds.py` | Diagonalizes the Bloch Hamiltonians, recovers restricted kernels by Fourier transform, and enumerates all 19,683 counts for the 3-by-3 equality example. |
| `check_motif_efficiency.py` | Computes the two 4-by-4 image laws via component factorization, checks exact formulas numerically against independent thinning, and compares with the fourth-order count statistic. |
| `check_detection_rate.py` | Computes rational probabilities for a rotated-dimer orbital-mask experiment and independently enumerates thinned cell counts from the original dimers. |
| `check_rational_band.py` | Checks the explicit two-covariance inverse using Fourier and derivative calculations. |

The directory also retains the computations for the broader research problem. `check_geometry.py` examines long-bond ambiguity, `check_fixed_range_tail.py` gives a dispersive truncation benchmark, `check_local_model.py` compares Bloch and correlation estimates, `check_spatial_precision.py` checks variance formulas, and `check_frame_count.py` certifies the minimum frame count for two specified biased-dimer tests. The certified counts of 43 and 42 frames in that script are for two separate dimer tests at 5% error. The 4-by-4 test in the Letter concerns a different model pair. For floating-point checks use the assertion tolerances in the scripts, including total variation below 1e-11 for the 3-by-3 equality. The exact equality is proved in Supplement S2.

## Documents

The PDF files are rendered from the supplied TeX with KaTeX for mathematics and a browser for pagination. A LaTeX installation with the packages in their preambles can compile each source directly, e.g. `tectonic paper/letter.tex` and `tectonic paper/supplement.tex`. PDF page breaks depend on the renderer. The numerical checks use exact rational arithmetic where indicated and floating-point computation where indicated. The analytic theorems are proved in the text.
