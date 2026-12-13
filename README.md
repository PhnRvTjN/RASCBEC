# RASCBEC - Raman Spectroscopy Calculation via Born Effective Charge

> **This repository is a fork** of the original [RASCBEC](https://github.com/rruuiizz/RASCBEC) by Rui Zhang et al. The underlying physics and RASCBEC method are unchanged. This fork refactors the scripts for use with large doped supercells, and adds plotting tools for individual spectra, waterfall comparisons, and two-dopant composition matrices.

---

## Performance

For a full composition series, the eight finite-field BEC runs, directional NAC averaging, and comparison plots take a fraction of the time required by a straightforward implementation. The physics is unchanged from the original; the speed gains come from replacing Python-level loops, serial file I/O, and single-threaded bottlenecks with vectorised computation, parallel execution, and targeted file reads.

| Technique | Where | Performance effect |
| --- | --- | --- |
| **Vectorised Raman activity** | `RASCBEC_phonopy.py`, `RASCBEC_VASP.py` | The O(N·27) nested-Placzek loop is a single BLAS-backed `np.einsum('tikj,sti->sjk')` — the dominant CPU cost of the original, dropping from hours to seconds for large supercells |
| **Process-pool parallelism** (`--jobs`) | all compute/plot scripts | Each independent unit (a BEC `OUTCAR`, a NAC direction, or a spectrum's Lorentzian broadening) runs in its own worker process via a `fork` context, so multi-CPU machines are fully used instead of single-threaded. `--jobs 1` reproduces the sequential path |
| **Parallel per-direction phonopy** (`--jobs`, `--threads`) | `gen_nac.py` | The NAC direction runs run in parallel; workers × threads is capped to the core count to prevent CPU oversubscription |
| **Reverse-scan BEC reader** | `RASCBEC_phonopy.py`, `RASCBEC_VASP.py` | Reads from the *end* of the `OUTCAR` to the last BEC block, so a multi-GB file is not fully re-parsed for the one block needed |
| **Minimal stray E-field** (setup guidance) | INCAR guidance | Setting inactive `EFIELD_PEAD` components to `1E-4` rather than `0` avoids VASP's implicit reset to `+0.01`, keeping the total stray field small so each SCF converges in fewer iterations — faster BEC runs with no change to the central-difference result |
| **Single-collection stick rendering** | `plot_raman.py`, `compare_raman.py`, `compare_raman_matrix.py` | Tens of thousands of mode sticks are drawn as one `LineCollection` instead of one line artist per mode — the difference between seconds and minutes for multi-thousand-mode NAC output |
| **Fast rendering options** | all three plotters | `--vector` (SVG) / `--formats svg` and `--dpi 300` render a publication figure far quicker than the default 600-dpi raster |

**Result on a representative multi-composition NAC dataset** (9 compositions, thousands of directional sticks each): the two-dopant matrix figure dropped from **~100 s to ~5 s (~20×)** and the multi-spectrum waterfall from **~100 s to ~7 s (~14×)** — the broadening is bit-identical to the sequential version and the figures pixel-identical, so speed is gained with no change to the physics or the output.

Use the following options to control parallel execution and figure rendering:

```bash
# Broadening / BEC reads / NAC directions in parallel (auto = min(#units, cores))
python RASCBEC_phonopy.py            # --jobs auto by default
python compare_raman_matrix.py       # --jobs auto by default
python gen_nac.py --jobs 8 --threads 4   # 8 workers x 4 threads ~= 32 cores

# Fast publication figures
python plot_raman.py --vector                      # SVG instead of 600-dpi PNG
python plot_raman.py --dpi 300                     # lower-raster PNG
python compare_raman_matrix.py --formats svg png   # vector + raster matrix output
```

> Set `--jobs 1` on any script to force the original sequential behaviour for debugging or to compare timings.

---

## Differences from Upstream RASCBEC

| Feature | Original | This Fork |
| --- | --- | --- |
| Atomic masses | Hardcoded arrays | Auto-lookup via **pymatgen** |
| OUTCAR layout | Flat files (`OUTCAR1`, `OUTCARm1`, …) | Subdirectory layout (`./1/OUTCAR`, `./m1/OUTCAR`, …) |
| OUTCAR BEC reader | Forward scan (reads entire file) | Reverse scan — finds last BEC block directly, avoids full re-read of multi-GB OUTCARs |
| POSCAR rotation | `rotate.py` outputs 3 flat files (`ex.POSCAR.vasp`, …) | `rotate.py` (improved) creates all 8 subdirectories with correct POSCAR in each |
| Phonopy input | `.dat` intermediate files via `qpoints_to_eigfreq.py` / `mesh_to_eigfreq.py` | Direct YAML reading — `RASCBEC_phonopy.py` reads `qpoints.yaml` (or `mesh.yaml`) and `irreps.yaml` with no intermediate step |
| Mode filtering | Fixed `3N`; frequency-threshold cutoff | Two independent filters: `freq < 0.1` (imaginary modes) and `ir_label is None` (acoustic/unassigned); a mode with a negative frequency but a valid irrep label is still excluded |
| Mode symmetry labels | Not included | `irreps.yaml` integrated; irrep label (A1, B2, E, …) stored per mode in CSV and displayed on plot peak annotations |
| E-field input | Manual `--E` flag required | Auto-read from `./1/OUTCAR` (EFIELD_PEAD); `--E` overrides |
| Output filename | `raman_phonopy.dat` / `raman_vasp.dat` | Chemistry-based: `<formula>[_<dopantpart>]_E<E>.csv`, e.g. `Na3PS4_Ca01-Cl06_E0.02.csv` |
| CSV metadata | None | Header lines: `# Formula`, `# Dopants`, `# File_Label`, `# E_field` (+ `# Phonon_treatment` etc. for NAC outputs) |
| Chemistry roles | Implicit least-abundant-species reference | `--bas` / `--dops` overrides, including `+`-joined basis groups (`--bas Ti+Ga`); **base-formula reconstruction** via `DOPANT_SUBSTITUTIONS` (doped counts are converted back to the undoped host formula) |
| Activity calculation | Nested Python loops O(N·27) | Vectorised `np.einsum('tikj,sti->sjk')` — BLAS-backed, seconds instead of hours for large supercells |
| Stokes intensity | Not included | Physical Stokes scattered intensity by default: `I(ν,T) ∝ (ν_L−ν)⁴/ν·[n(ν,T)+1]·A_s`, with `--temp` and `--laser-wl` controls (defaults 300 K, 632.8 nm); `--raw-act` restores raw S(ν) |
| Plot titles | None | Auto-generated two-line title: bold mathtext formula (e.g. `Na₃₋₂ₓ₋ᵧCaₓPS₄₋ᵧClᵧ` + `x=…, y=…` legend) / run parameters (E, FWHM, T) |
| Plot generation | Not included | Integrated via `plot_raman.py` (Lorentzian broadening, prominence-based peak labels with irreps, two-line auto title) |
| Comparison plots | Not included | `compare_raman.py` — waterfall / overlaid, absolute or normalised, shared physical model; `compare_raman_matrix.py` — two-dopant composition matrix (`x` × `y` grid of shared-scale panels) |
| NAC multi-direction | Not included | `RASCBEC_phonopy.py` auto-detects NAC setups (`nac_directions.json` or `dirNN/direction.conf` folders), validates the complete Lebedev rule (any `scipy.integrate.lebedev_rule` order — order 3 = 6 directions up to order 15 = 86; weights `1/21, 4/105, 9/280` for the order-7 default), and emits Lebedev-weighted directional sticks with a JSON provenance audit file. Setups are scaffolded by `gen_nac.py`, which defines the shared quadrature |
| CLI arguments | None | `--E`, `--gamma` (THz), `--temp`, `--laser-wl`, `--freq-min/max`, `--phonon-yaml`, `--irreps`, `--bas`, `--dops`, `--no-plot`, `--out-csv/png`, … |
| Code structure | Single monolithic script | Modular functions (BEC reader, derivative builder, activity calculator, writer) shared across both phonon variants; common plotting primitives in `plot_raman.py` |

---

## Changes to `rotate.py`

The following two bugs were fixed relative to the upstream `rotate.py` (authored by Rui Zhang, 2024-11-06):

### Fix 1 — Rotation convention for POSCAR lattice vectors

**Original:**

```python
lattice_rotated_x = rotation_x @ lattice_vectors
```

**Problem:** VASP POSCARs store lattice vectors as **row vectors** (one vector per row). The original code applied the rotation matrix on the **left**, which is the column-vector convention. For non-cubic cells (e.g., LLTO, Na₃PS₄ doped supercells) this silently shears and distorts the written cell, causing VASP to receive a non-rigid deformation of the lattice rather than a pure rotation. This can cause VASP to misclassify the electronic structure (e.g., fail to identify the system as insulating).

**Fix:** For POSCAR row-vector storage, a rigid Cartesian rotation must be applied as:

```python
lattice_rotated = lattice_vectors @ R.T
```

This leaves fractional coordinates invariant and correctly rotates every lattice vector in Cartesian space without shearing.

---

### Fix 2 — Automatic copying of VASP inputs and job scripts

**Original:** Only writes POSCARs; user must manually copy all other VASP input files into each subdirectory.

**Fix:** The corrected `rotate.py` automatically copies `INCAR`, `KPOINTS`, `POTCAR`, and any `*.sbatch` job-submission scripts (automatically detected from the working directory or supplied explicitly) into all 8 subdirectories. Available options:

| Flag | Behavior |
| --- | --- |
| `--incar`, `--kpoints`, `--potcar` | Override default paths |
| `--sbatch FILE [FILE ...]` | Explicit sbatch list |
| `--no-sbatch` | Suppress sbatch copying |

---

### Diagnostic output

On every run the script prints one line per subdirectory showing what it did, so you can verify the folder assignment before submitting VASP jobs:

```bash
[1]
 Copied : POSCAR -> 1/POSCAR
[x]
 Written : x/POSCAR (rotation x)
 ...
```

---

## Chemistry Metadata, Dopant Roles & Base-Formula Reconstruction

Both RASCBEC scripts derive the chemistry metadata (formula, dopant fractions, file label, plot titles) **from the POSCAR composition alone**, with a shared, validated set of role-resolution rules:

- **Automatic inference** — species below 5 % of the supercell atoms (`DOPANT_THRESHOLD`) are classified as dopants. Bypass with `--dops` where the heuristic is ambiguous (e.g. some LLTO compositions). `--dops` is an explicit override of the whole dopant role:
  - **`--dops None`** (or `none`, case-insensitive) — declare *no* dopants at all. Auto-inference is fully bypassed and every species (including sub-5 % ones such as **Li** in LLTO) is treated as host. This is the supported way to stop a light element being auto-detected as a dopant.
  - **`--dops <Species> ...`** — declare exactly which species are dopants; all others are host. A species you list stays a dopant (e.g. keep `Li` out of the host with `--dops Li`), while unlisted species are forced to host.
  - **omitted** — auto-inference runs (the original behaviour).
- **`--bas` (basis / concentration reference)** — defines both the host-formula normalisation and the denominator of the dopant x-values (`x = n_dop / n_bas`). A `+`-joined **group** is allowed (e.g. `--bas Ti+Ga`): the group's member counts are summed into a single reference, so `Ti + Ga = 1`. Example: `Li60La90Ti150O360` with `--bas Ti+Ga` → `Li0.38La0.56Ti0.94O2.25`, dopant x-values reported per 160 Ti+Ga sites. When omitted, the least-abundant host species is used as the legacy reference.
- **Base (undoped) formula** — the `# Formula` value is the **base** host composition, not the raw doped host-only count. The supercell contains only the host atoms that were *not* displaced, so the base is recovered by adding back the atoms each dopant took (or added) at every host element using the `DOPANT_SUBSTITUTIONS` table (e.g. `Ca → 2 Na`, `Cl → Na + S`, `Ga → Ti − Li`, `Y → La`), then normalising to the basis. A Ca-doped Na₃PS₄ supercell whose doped host counts are Na20P8S30 (Ca=1, Cl=2) is therefore reported as **Na3PS4**, not Na2.5P1S3.75.
- **Validation** — every explicit `--bas` / `--dops` value is checked (species present, no duplicates, no empty members) before any computation or file naming happens.

> Extend `DOPANT_SUBSTITUTIONS` in `plot_raman.py` with your own dopant→host substitution rules (positive = dopant displaces that many host atoms; negative = dopant adds to the host count) and the formula reconstruction and symbolic plot titles pick it up automatically.

---

## Automatic NAC Multi-Direction Mode

`RASCBEC_phonopy.py` supports a **fixed-field NAC (non-analytic correction) workflow** with automatic spherical averaging. The VASP variant (`RASCBEC_VASP.py`) reads flat VASP DFPT `.dat` files and does **not** support NAC multi-direction mode — use `RASCBEC_phonopy.py` for that workflow.

### Scaffolding the direction runs — `gen_nac.py`

`gen_nac.py` (run from a `<NN>_<token>phon/<composition>` directory, e.g. `Project/04_phon/<composition>` or `Project/09_rephon/<composition>`) scaffolds one self-contained phonopy project per NAC direction under the next stage `Project/<NN+1>_<token>rascbec*/<composition>/` (the `<token>` — empty for `04_phon`, `re` for `09_rephon` — is carried across stages, so `09_rephon` → `10_rerascbec`). An existing `<NN+1>_<token>rascbec*` sibling is used when present; otherwise the exact name is created. It writes the `nac_directions.json` manifest and runs the independent per-direction phonopy jobs in parallel (`--jobs`; auto = min(#directions, CPU count)).

> **Prerequisite — a `BORN` file per composition.** NAC (the LO/TO non-analytic correction) needs the Born effective charges, so phonopy must be given a `BORN` file alongside `POSCAR` and `FORCE_CONSTANTS`. `gen_nac.py` takes `BORN` from the current `<NN>_<token>phon/<composition>` directory, falling back to the previous stage `Project/<NN-1>_<token>bec*/<composition>/BORN` (e.g. `03_bec` for `04_phon`, `08_rebec` for `09_rephon`) if not found (the script stops with an error if neither file is present). That `BORN` file comes from a **VASP LEPSILON calculation**: run a ground-state static calculation with `LEPSILON = .TRUE.` and keep the resulting `BORN` file in one of those two places. (The 8 finite-field BEC derivatives computed by the RASCBEC scripts are a separate input — read from the `OUTCAR`s — and are *not* the `BORN` file phonopy needs.)

Every run *rewrites* the target to hold exactly the requested set of directions: it (re)writes the manifest, re-runs every direction from scratch, and removes any stale `dirNN` folders left over from a previous run with a different `--lebedev-order` (e.g. `dir15` … `dir26` when switching from order 7 to order 5) — so the target always matches the current inputs and settings, without retaining stale direction directories.

The quadrature order is user-selectable (`--lebedev-order`), from odd integers 3 up to 15 (the exact list and point counts live in `gen_nac.py`'s `ORDER_TO_POINT_COUNT`):

| order | 3 | 5 | 7 (default) | 9 | 11 | 13 | 15 (cap) |
| ------- | --- | --- | ------------- | --- | ---- | ---- | ---------- |
| dirs | 6 | 14 | 26 | 38 | 50 | 74 | 86 |

- order 3 → ±coordinate axes
- order 5 → axes + body diagonals
- order 7 → axes + face diagonals + body diagonals (the classic 26-point rule;
  weights `1/21`, `4/105`, `9/280` — byte-identical to the original generator)
- order 9 → axes + 24 in-plane intermediate directions + body diagonals
- orders 11 / 13 / 15 → the same family refined with more in-plane / body-diagonal directions

Order 15 (86 dirs) is the cap: it keeps every direction folder two-digit (`dir01` … `dir86`). Higher orders (17 → 110 dirs, 19 → 146 dirs, …) would push folder names to three digits and add little value for a weighted spherical average.

`gen_nac.py` is also the **shared definition of the NAC quadrature**:
`RASCBEC_phonopy.py` imports `lebedev_points` / `lebedev_subset` /
`ORDER_TO_POINT_COUNT` / `POINT_COUNT_TO_ORDER` from it, so the manifest weights and the weights the consumer validates against are derived from the same implementation (both come from `scipy.integrate.lebedev_rule`).

```bash
python gen_nac.py                          # order 7 (26 dirs), auto parallelism
python gen_nac.py --lebedev-order 5        # order 5 (14 dirs)
python gen_nac.py --lebedev-order 15       # highest rule (86 dirs)
```

### Reading the directional phonon outputs — `RASCBEC_phonopy.py`

Run `RASCBEC_phonopy.py` with no arguments and it looks for one of:

- `nac_directions.json` — a manifest of the NAC directions, or
- sibling folders named `dir01` … `dirNN`, each containing a `direction.conf`
  (with `NAC = .TRUE.` and `Q_DIRECTION`) and a `qpoints.yaml`.

If neither is found, the script uses the original single-`qpoints.yaml` mode (`--input-mode auto` is the default).

The multi-mode path enforces, before any output is written:

- the **complete Lebedev rule** for the data's order (any `scipy.integrate.lebedev_rule` order — order 3 = 6 directions up to order 15 = 86; e.g. order 7 = 26) — every physical direction present exactly once; duplicates, missing directions, or non-Lebedev directions abort with no silent fallback;
- the **quadrature weights** for that order (e.g. `1/21`, `4/105`, `9/280` for order 7) and a unit sum;
- manifest / `direction.conf` / Cartesian **direction agreement**, plus POSCAR ↔ manifest lattice/symbol/position consistency.

`--lebedev-order` lets you re-weight a *subset* of the computed directions to a lower order (e.g. `--lebedev-order 5` uses the 14 order-5 directions from order-7 data); requesting an order higher than the available data produces an error.

Per direction, Gamma-point eigenvectors are validated (unit norm, real-valued), rigid translations are rejected by mass-weighted overlap (`--translation-overlap`, default 0.95), and frequencies below `--nac-min-thz` (default 0.1 THz) are dropped — both recorded in the provenance file. Activities are computed once with the shared RASCBEC routine and **weighted by the Lebedev weights before CSV output**; the CSV rows are directional sticks, not unique modes (declared in the header via `# Phonon_treatment: NAC_Lebedev_order<order>`, e.g. `NAC_Lebedev_order7`).

Outputs (suffix `_NAC`):

```bash
<chem>_E<E>_NAC.csv              # weighted directional sticks
<chem>_E<E>_NAC.directions.json  # full provenance: directions, weights,
                                 # retained/skipped modes, thresholds
<chem>_E<E>_NAC.png
```

Existing outputs are always overwritten (no flag required).

> The NAC mode reads the per-direction phonopy YAML (`dirNN/qpoints.yaml`), whose eigenvectors are raw and are mass-weighted internally. No electro-optic correction beyond the fixed-field RASCBEC response is applied; downstream Stokes conversion and broadening are unchanged.

---

## Dependencies

```bash
python >= 3.9
numpy
scipy
matplotlib
pymatgen
pyyaml
```

Install all at once:

```bash
pip install numpy scipy matplotlib pymatgen pyyaml
```

### Optional terminal extras

The closing status panel prints a themed fortune, and — when available — a
random shiny Pokémon says it out loud. **Neither is required**; the scripts run
fine without either. If you want the Pokémon sprite, install:

```bash
# https://github.com/marcelohdev/pokemon-colorscripts  (provides `pokemon-colorscripts`)
```

The fortune source is controlled by `RASCBEC_FORTUNE_SOURCE` (default `builtin`
— a curated, on-theme pool baked into the suite):

- `builtin` (default) — use the built-in themed fortunes (no external tool needed)
- `<path>` — read fortunes from your own file (one per line)
- `system` — use the `fortune` CLI if installed (falls back to `builtin` if missing)

And `RASCBEC_NO_FORTUNE=1` disables the fortune entirely while
`RASCBEC_NO_POKEMON=1` keeps the fortune but drops the Pokémon. Both extras only
render on a colour TTY; in pipes/logs the scripts print plain, clean output.

---

## Repository Structure

```bash
RASCBEC/
├── rotate.py                - Rotate POSCAR; create all 8 subdirectories for BEC runs
├── gen_nac.py               - Scaffold the NAC multi-direction phonopy runs
│                              (one dirNN/ per Lebedev direction; order 3..15; parallel --jobs);
│                              also the single source of truth for the shared Lebedev-Laikov
│                              rule (scipy.integrate.lebedev_rule) imported by RASCBEC_phonopy.py
├── RASCBEC_phonopy.py       - Raman activities from phonopy YAML (qpoints.yaml + irreps.yaml);
│                              includes automatic NAC multi-direction Lebedev-averaged mode
├── RASCBEC_VASP.py          - Raman activities using VASP DFPT eigenvectors (single-direction;
│                              no NAC multi-direction mode — see RASCBEC_phonopy.py for that)
├── plot_raman.py            - Shared plotting library: single-composition spectrum, Stokes conversion,
│                              peak labels, two-line symbolic titles, CSV reader, DOPANT_SUBSTITUTIONS
├── compare_raman.py         - Multi-composition / multi-E-field comparison (waterfall or overlaid)
├── compare_raman_matrix.py  - Two-dopant composition matrix (x × y grid of shared-scale panels)
├── qpoints_to_eigfreq.py    - Legacy: convert qpoints.yaml -> .dat (no longer needed)
├── mesh_to_eigfreq.py       - Legacy: convert mesh.yaml -> .dat (no longer needed)
└── Example/                 - Upstream GeO2 example inputs and reference outputs
```

The [`Example/`](Example/) directory contains the original GeO₂ example from upstream RASCBEC. It documents the legacy workflow, which uses preprocessed frequency and eigenvector files. For direct phonopy YAML input, directional NAC averaging, and composition-series plots, follow the instructions in this README.

> `RASCBEC_phonopy.py` and `RASCBEC_VASP.py` (uppercase) are the scripts in this fork: the phonopy-YAML path (with the NAC multi-direction mode) and the VASP-DFPT path (single-direction) respectively.
>
> `qpoints_to_eigfreq.py` and `mesh_to_eigfreq.py` are kept for reference but are no longer part of the workflow. `RASCBEC_phonopy.py` now reads `qpoints.yaml` and `irreps.yaml` directly.
>
> `compare_raman.py` and `compare_raman_matrix.py` are both built on the shared primitives in `plot_raman.py` (Stokes conversion, Lorentzian broadening, peak selection, title builder, CSV reader), so all tools agree on physics and formatting.

---

## Workflow

### 1. Rotate POSCAR

```bash
python rotate.py
```

Creates all 8 subdirectories with the correct POSCAR in each:

```bash
./1/POSCAR   ./m1/POSCAR    — unrotated reference (copied directly)
./x/POSCAR   ./mx/POSCAR   — 45° rotation in xy-plane
./y/POSCAR   ./my/POSCAR   — 45° rotation in yz-plane
./z/POSCAR   ./mz/POSCAR   — 45° rotation in xz-plane
```

Place the appropriate INCAR, KPOINTS, and POTCAR in each subdirectory (INCAR should set `EFIELD_PEAD`, `LCALCEPS = .TRUE.`; sign of the field is controlled per subdirectory in the INCAR, not the POSCAR).

### 2. Run 8 BEC Calculations

After VASP finishes, your working directory should look like:

```bash
05_rascbec/
├── POSCAR
├── qpoints.yaml           (phonopy path — generated in step 3)
├── irreps.yaml            (phonopy path — generated in step 3)
├── 1/OUTCAR              — E-field along + (unrotated)
├── m1/OUTCAR             — E-field along − (unrotated)
├── x/OUTCAR              — E-field along +x (rotated)
├── mx/OUTCAR             — E-field along −x
├── y/OUTCAR              — E-field along +y (rotated)
├── my/OUTCAR             — E-field along −y
├── z/OUTCAR              — E-field along +z (rotated)
└── mz/OUTCAR             — E-field along −z
```

#### `EFIELD_PEAD` sign convention for inactive components

RASCBEC builds ∂Z\*/∂E via central differences between + and − runs (e.g., `./x` vs `./mx`). For these differences to correctly isolate the intended field direction, the **inactive** EFIELD_PEAD components must be **identical** in the + and − runs so they cancel in the subtraction.

**Correct** (inactive components same sign in both runs — cancel exactly):

```bash
./x  INCAR:  EFIELD_PEAD = +E   +δ   +δ
./mx INCAR:  EFIELD_PEAD = -E   +δ   +δ
```

**Incorrect** (inactive components sign-flipped — do NOT cancel, introduces ~δ/E error):

```bash
./x  INCAR:  EFIELD_PEAD = +E   +δ   +δ
./mx INCAR:  EFIELD_PEAD = -E   -δ   -δ
```

> **Why set inactive components to `1E-4` instead of `0` — accuracy and speed.**
>
> **Accuracy (cancellation).** If you set an inactive component to `0.0`, VASP internally resets it to a small positive constant (commonly `+0.01`) in **both** the + and − runs. That is still safe for the BEC derivative — the reset value has the same sign in both runs, so it cancels exactly in the central difference. Setting it to a tiny explicit value such as `δ = 1E-4` gives you the same cancellation while avoiding relying on that implicit reset.
>
> **Speed (smaller stray field → easier SCF).** A homogeneous `EFIELD` tilts the periodic potential, and the *magnitude* of the total applied field is what slows the SCF: a larger stray field distorts the electronic ground state more, so the mixing needs more iterations to converge. Writing `0` triggers the reset to `+0.01`, so the field actually applied in that inactive direction is `0.01` — two orders of magnitude larger than the `1E-4` you could have set explicitly. Keeping the inactive components at their true minimum (`1E-4`) therefore reduces the total stray field and eases SCF convergence, shortening the 6/8 runs whose inactive components would otherwise be reset.
>
> **Sign rule.** Use `+δ` (e.g. `+1E-4`) in **both** the + and − runs for every inactive component. Using `−δ` in the negative-field run introduces a contamination term of order δ/E in the off-diagonal BEC derivatives (~1.4% for δ=1e-4 and E≈0.005 eV/Å). Keeping the signs the same avoids this error.

### 3. Generate Phonopy YAML Files  *(phonopy path only)*

`RASCBEC_phonopy.py` reads the phonopy YAML files directly — no intermediate conversion step is needed. Generate `qpoints.yaml` and `irreps.yaml` in your working directory:

```bash
# Generate qpoints.yaml (Gamma-point phonons + eigenvectors)
phonopy --qpoints="0 0 0" --eigenvectors

# Generate irreps.yaml (irreducible representations at Gamma)
phonopy --irreps="0 0 0"
```

Or from a mesh calculation (1×1×1 = Gamma only):

```bash
phonopy -m 1 1 1 --eigenvectors    # generates mesh.yaml
phonopy --irreps="0 0 0"           # generates irreps.yaml
```

Skip this step entirely if you are using `RASCBEC_VASP.py`.

### 4. Compute Raman Activities

**Phonopy eigenvectors** (frequencies in THz, un-mass-normalised):

```bash
python RASCBEC_phonopy.py
python RASCBEC_phonopy.py --gamma 0.45 --freq-min 50 --freq-max 600   # FWHM in THz

# Use mesh.yaml instead of qpoints.yaml
python RASCBEC_phonopy.py --phonon-yaml mesh.yaml

# Custom irreps file location
python RASCBEC_phonopy.py --irreps path/to/irreps.yaml
```

**VASP DFPT eigenvectors** (frequencies in cm⁻¹, already mass-normalised):

```bash
python RASCBEC_VASP.py
python RASCBEC_VASP.py --gamma 0.25 --no-plot
```

The E-field magnitude is read automatically from `./1/OUTCAR`. Override only if needed:

```bash
python RASCBEC_phonopy.py --E 0.02
```

> **Key distinction:** VASP eigenvectors are already mass-normalised by VASP. `RASCBEC_VASP.py` does *not* divide by √(mass), whereas `RASCBEC_phonopy.py` does. Using the wrong script with the wrong eigenvector type will give incorrect Raman intensities.

**Chemistry overrides** (both scripts):

```bash
# Explicit dopants + basis reference
python RASCBEC_phonopy.py --dops Ca Cl --bas P

# Doped LLTO: normalise so Ti + Ga = 1
python RASCBEC_phonopy.py --bas Ti+Ga --dops Y Ga

# Li-rich LLTO where Li is wrongly auto-detected as a dopant: declare NO dopants
python RASCBEC_phonopy.py --dops None
```

Output filenames are derived from the POSCAR chemistry:

```bash
Na3PS4_E0.02.csv                   # undoped
Na3PS4_Ca01-Cl06_E0.02.csv        # Ca+Cl co-doped
Li0.31La0.56TiO3_E0.02.csv        # LLTO with --bas Ti
```

### 5. Plot a Single Spectrum

`plot_raman.py` is called automatically by both RASCBEC scripts but can
also be run directly. If the current directory contains a single CSV,
the script selects it automatically:

```bash
python plot_raman.py                                  # uses the single CSV in cwd
python plot_raman.py --dat Na3PS4_Ca01-Cl06_E0.02.csv
python plot_raman.py --dat Na3PS4_E0.02.csv --gamma 0.3 --freq-min 0 --freq-max 600
python plot_raman.py --raw-act --temp 300 --laser-wl 632.8
python plot_raman.py --title line1                    # formula line only
python plot_raman.py --dat Na3PS4_Ca01-Cl06_E0.02.csv --vector   # fast, publication SVG
python plot_raman.py --dat Na3PS4_Ca01-Cl06_E0.02.csv --dpi 300  # faster raster PNG
```

By default the plot shows the physical **Stokes scattered intensity** `I(ν,T) ∝ (ν_L−ν)⁴/ν·[n(ν,T)+1]·A_s` at 300 K, 632.8 nm — use `--raw-act` for the unweighted Raman activity S(ν).

> **Rendering speed.** The stick spectrum is drawn as a single vectorized collection (not one line per mode), which keeps rendering fast even for large multi-thousand-mode outputs. For faster rendering or a publication-ready vector figure, use `--vector` (SVG) or `--dpi 300` — both render quicker than the default 600-dpi PNG and are preferred for publication.

### 6. Compare Multiple Compositions

**`compare_raman.py`** — waterfall or overlaid traces of arbitrary CSVs:

```bash
# Waterfall (auto-normalises each, 10 prominence-selected labels per spectrum)
python compare_raman.py raman_*.csv --offset 1.2

# Global normalisation waterfall (preserves relative intensities)
python compare_raman.py raman_*.csv --norm --offset 1.2

# Overlaid, absolute scale (no labels)
python compare_raman.py raman_*.csv

# Same composition, different E-field (E auto-appended to legend)
python compare_raman.py Na3PS4_E0.01.csv Na3PS4_E0.02.csv Na3PS4_E0.05.csv --offset 1.2

# Variable-temperature Stokes comparison
python compare_raman.py raman_*.csv --offset 1.2 --temp 600

# Legacy raw Raman activity S(nu)
python compare_raman.py raman_*.csv --offset 1.2 --raw-act

# Match an experiment with a Raman filter cutoff: show only >= 100 cm^-1 and
# re-normalise each spectrum to its in-window maximum (so a huge sub-100 cm^-1
# peak does not flatten the visible region)
python compare_raman.py raman_*.csv --freq-min 100 --norm --re-norm

# Custom labels / output name
python compare_raman.py raman_*.csv --offset 1.2 --labels "Undoped" "Ca-doped" "Ca/Cl-doped" --out fig1.png
```

> **Ordering and trace labels.** When the input comes from a folder glob
> (`--dir`, or no positional files), traces are sorted by base composition —
> parsed from the formula so `Li0.12… < Li0.31… < Li0.9…` and doping at any
> site orders correctly — and then by label; an explicitly-passed file list or
> a custom `--labels` set keeps its given order. Structural variants of the
> *same* composition (e.g. `27-1` and `78-1`, both `Li0.12La0.62TiO3`) are told
> apart by the run-ID header in parentheses (`Li0.12La0.62TiO3 (27-1)`); doped
> compositions render the full stoichiometric formula with the dopants folded
> in (e.g. `Li₀.₃₃₊ᵧLa₀.₅₆₋ₓYₓTi₁₋ᵧGaᵧO₃`) plus the numeric fraction legend; and
> the E-field is appended only when it actually differs between samples. A
> warning is printed whenever any two traces end up with the same label.

**`compare_raman_matrix.py`** — two-dopant composition matrix:
arranges the CSV files into a categorical `x_dopant` × `y_dopant` grid of shared-scale panels (e.g. `x_Ca` vs `y_Cl`), mirroring the published two-dopant composition-matrix figures.

**Default workflow — run from the data folder.** The expected layout is one subfolder per composition (e.g. `Ca00-Cl00/`, `Ca12-Cl06/`, …), each holding that composition's NAC CSV. `compare_raman_matrix.py` auto-discovers these folders from the current directory, picks one canonical CSV per folder (preferring `*_NAC.csv` that matches the folder tag), and writes the figure to `./compare/` — no input flags needed. Unrelated folders (`O/`, `compare/`, …) and loose top-level CSVs are ignored:

```bash
cd 05_rascbec
compare_raman_matrix.py                                   # full-spectrum matrix -> ./compare/
compare_raman_matrix.py --freq-min 375 --freq-max 425 --title line1   # zoom into the P-S stretch region
compare_raman_matrix.py --freq-min 495 --freq-max 575 --title line1 --no-sticks
compare_raman_matrix.py --norm global                     # global (rather than per-panel) normalisation
compare_raman_matrix.py --x-dopant Y --y-dopant Ga        # custom dopant axes
compare_raman_matrix.py --formats png pdf svg --export-data
```

To select a directory other than the current one or provide an explicit file list,
use `--matrix-root DIR` or the positional `files` / `--dir` / `--pattern`
options — those always take precedence over the auto-detection:

```bash
compare_raman_matrix.py --matrix-root /path/to/05_rascbec --norm global
compare_raman_matrix.py Ca00-Cl00/*.csv Ca06-Cl06/*.csv --reference pristine.csv   # explicit files + pristine overlay
```

Composition levels are read from the `File_Label` / CSV metadata (e.g. `Ca01-Cl06`); levels missing from the input set are drawn as "Not calculated" cells, and duplicate cells cause the script to stop with an error. Grouping can be forced to exact numerical metadata with `--group-by metadata` when filename tags do not uniquely identify intended sample levels.

The figure is written next to the inputs (override with `--out`); `--vector` writes `.svg` instead. The filename encodes the formula, physical mode (`stokes` by default, `activity` for `--raw-act`), and normalisation mode (`enorm` per-spectrum, `gnorm` global, `enorm_w` / `gnorm_w` in-window with `--re-norm`, `abs` absolute):

```bash
compare_Na3PS4_stokes_enorm.png   # per-spectrum normalised waterfall
compare_Na3PS4_stokes_gnorm.png   # global normalised waterfall
compare_Na3PS4_stokes_gnorm_w.png   # global in-window normalised (--re-norm)
compare_Na3PS4_stokes_abs.png     # absolute overlaid
compare_Na3PS4_activity_enorm.png # raw Raman activity S(nu), per-spectrum
```

### 7. NAC Multi-Direction Workflow *(phonopy path only)*

The steps above compute a **single** Gamma-point spectrum. For the spherically-averaged NAC spectrum (non-analytic-corrected phonons sampled over a Lebedev-Laikov rule), replace step 3's single YAML with a set of per-direction runs. `RASCBEC_VASP.py` does **not** support this path.

> **Before 7a — provide a `BORN` file.** NAC needs the Born effective charges, so `gen_nac.py` takes `BORN` from the current `<NN>_<token>phon/<composition>` directory (or, failing that, from the previous stage `Project/<NN-1>_<token>bec*/<composition>/BORN` — e.g. `08_rebec` for `09_rephon`, `03_bec` for `04_phon`) and symlinks it into every direction folder, aborting if neither is found. Generate that `BORN` file from a **VASP LEPSILON calculation** (`LEPSILON = .TRUE.`) and place it in one of those two locations. This is distinct from the 8 finite-field BEC `OUTCAR` derivatives (step 2), which `RASCBEC_phonopy.py` reads separately.

```bash
# 7a. Scaffold one self-contained phonopy project per NAC direction
#     (dir01/ … dirNN/ under the target, each with direction.conf +
#      Q_DIRECTION + qpoints.yaml), write nac_directions.json, and run
#     the per-direction phonopy jobs in parallel.
python gen_nac.py                       # order 7 -> 26 directions (default)
python gen_nac.py --lebedev-order 5     # coarser rule (14 directions)
python gen_nac.py --lebedev-order 15    # finest rule (86 directions, cap)

# 7b. Compute the Lebedev-weighted spectrum. Auto-detected: with
#     nac_directions.json (or dir01…dirNN/) present, NAC mode is selected
#     automatically — no --input-mode flag needed.
python RASCBEC_phonopy.py               # weighted _NAC.csv + provenance + plot

# 7c. (Optional) Re-weight the same data to a coarser rule without
#     re-running phonopy:
python RASCBEC_phonopy.py --lebedev-order 5   # use the 14 order-5 dirs
```

The full NAC physics, validation rules, and output provenance are described in the [Automatic NAC Multi-Direction Mode](#automatic-nac-multi-direction-mode) section above. The NAC path uses the same plotting/comparison tools (`plot_raman.py`, `compare_raman.py`) on the generated `_NAC.csv` files.

---

## CLI Reference

> **`--help-ref`** — every CLI script above (except `qpoints_to_eigfreq.py` /
> `mesh_to_eigfreq.py`, which are parameter-less converters) also accepts
> `--help-ref`, which prints the full self-contained reference (the module
> docstring) and exits. It is deliberately kept out of `-h` so the standard
> help stays concise; each docstring doubles as a per-file mini-README with the
> physics, conventions, and a thesis/paper methodology snippet.

### `rotate.py`

| Argument | Default | Description |
| --- | --- | --- |
| `--poscar` | `POSCAR` | Source POSCAR file |
| `--incar` | `INCAR` | INCAR file to copy into each subdirectory |
| `--kpoints` | `KPOINTS` | KPOINTS file to copy into each subdirectory |
| `--potcar` | `POTCAR` | POTCAR file to copy into each subdirectory |
| `--sbatch [FILE ...]` | auto-discover | *.sbatch files to copy; omit for auto-discovery, pass with no args to suppress |
| `--no-sbatch` | — | Disable sbatch copying entirely |

### `gen_nac.py`

| Argument | Default | Description |
| --- | --- | --- |
| `--poscar` | `POSCAR` | Structure to use (POSCAR in the current directory) |
| `--phonopy` | `phonopy` | Phonopy executable to run per NAC direction |
| `--lebedev-order` | `7` | Lebedev-Laikov quadrature order (odd 3–15); point counts 3→6, 5→14, 7→26, 9→38, 11→50, 13→74, 15→86. Order 15 is the cap |
| `--jobs` | auto | Parallel workers for the per-direction phonopy runs (auto = min(#directions, CPU count); `--jobs 1` forces sequential) |
| `--threads` | auto | Cap on BLAS/OpenMP threads per phonopy process (auto = CPU count / workers, so workers × threads ≈ cores; `--threads 0` leaves it uncapped) |

> **Required inputs:** `gen_nac.py` symlinks `POSCAR` and `FORCE_CONSTANTS`
> (from the `<NN>_<token>phon/<composition>/` working directory), and `BORN`
> (from the same directory, or from the previous stage
> `Project/<NN-1>_<token>bec*/<composition>/` if not found there) into every
> direction folder, and aborts if any is missing. The `BORN` file must come from a VASP LEPSILON run
> (`LEPSILON = .TRUE.` / `LCALCEPS = .TRUE.`) — see the
> [NAC Multi-Direction Workflow](#7---nac-multi-direction-workflow-phonopy-path-only)
> note.

### `RASCBEC_phonopy.py`

| Argument | Default | Description |
| --- | --- | --- |
| `--E` | auto | EFIELD_PEAD value — auto-read from `./1/OUTCAR`; override here if needed |
| `--gamma` | `0.25` | Lorentzian FWHM for broadening **in THz** (converted to cm⁻¹ internally) |
| `--temp` | `300.0` | Sample temperature in K for the Bose-Einstein factor |
| `--laser-wl` | `632.8` | Excitation laser wavelength in nm |
| `--freq-min` | `0.0` | Lower plot x-limit (cm⁻¹) |
| `--freq-max` | auto | Upper plot x-limit (cm⁻¹) |
| `--phonon-yaml` | `qpoints.yaml` | Phonopy phonon data file; accepts `qpoints.yaml` or `mesh.yaml` |
| `--irreps` | `irreps.yaml` | Phonopy irreducible representations file |
| `--bas` | auto | Basis species (or `+`-joined group) normalised to coefficient 1; denominator of dopant x-values |
| `--dops` | auto | Explicit dopant species list; overrides the 5 % abundance inference. `--dops None` = declare no dopants (e.g. keep LLTO `Li` as host) |
| `--input-mode` | `auto` | `auto` (NAC manifest/dir folders first, otherwise single YAML), `single`, or `multi` |
| `--directions-json` | auto | Override the `nac_directions.json` manifest location |
| `--nac-min-thz` | `0.1` | Multi-mode: minimum retained frequency in THz |
| `--translation-overlap` | `0.95` | Multi-mode: rigid-translation rejection threshold (mass-weighted overlap) |
| `--lebedev-order` | auto | NAC quadrature order; a lower order re-weights a subset of the data, a higher order errors out |
| `--jobs` | auto | Workers for the NAC direction loop (processes) and BEC reads; `--jobs 1` forces sequential |
| `--no-plot` | — | Skip PNG generation |
| `--no-sticks` | — | Hide stick spectrum in plot |
| `--n-labels` | `10` | Number of peak frequency labels |
| `--out-csv` | auto | Override output CSV name |
| `--out-png` | auto | Override output PNG name |

> Existing output files are always overwritten (no `--overwrite` flag).

### `RASCBEC_VASP.py`

| Argument | Default | Description |
| --- | --- | --- |
| `--E` | auto | EFIELD_PEAD value — auto-read from `./1/OUTCAR`; override here if needed |
| `--gamma` | `0.25` | Lorentzian FWHM for broadening **in THz** (converted to cm⁻¹ internally) |
| `--temp` | `300.0` | Sample temperature in K for the Bose-Einstein factor |
| `--laser-wl` | `632.8` | Excitation laser wavelength in nm |
| `--freq-min` | `0.0` | Lower plot x-limit (cm⁻¹) |
| `--freq-max` | auto | Upper plot x-limit (cm⁻¹) |
| `--bas` | auto | Basis species (or `+`-joined group) normalised to coefficient 1; denominator of dopant x-values |
| `--dops` | auto | Explicit dopant species list; overrides the 5 % abundance inference. `--dops None` = declare no dopants (e.g. keep LLTO `Li` as host) |
| `--jobs` | `1` | Worker threads for the eight BEC file reads (I/O bound); raise to read the OUTCARs in parallel |
| `--no-plot` | — | Skip PNG generation |
| `--no-sticks` | — | Hide stick spectrum in plot |
| `--n-labels` | `10` | Number of peak frequency labels |
| `--out-csv` | auto | Override output CSV name |
| `--out-png` | auto | Override output PNG name |

> Existing output files are always overwritten (no `--overwrite` flag).

### `plot_raman.py`

| Argument | Default | Description |
| --- | --- | --- |
| `--dat` | single CSV in cwd | Input CSV file |
| `--out` | auto | Output image path (defaults to CSV stem + .png, or .svg with `--vector`) |
| `--dpi` | `600` | Raster resolution for PNG (lower renders faster, e.g. `300`; ignored with `--vector`) |
| `--vector` | — | Write a resolution-independent SVG instead of PNG (faster, preferred for publication) |
| `--raw-act` | — | Plot raw Raman activity S(ν) without 1/ν or thermal Bose factors |
| `--temp` | `300.0` | Sample temperature in K (Bose-Einstein factor) |
| `--laser-wl` | `632.8` | Excitation laser wavelength in nm |
| `--gamma` | `0.25` | Lorentzian FWHM **in THz** (converted to cm⁻¹ internally) |
| `--freq-min/max` | `0` / auto | Plot x-axis range (cm⁻¹; auto = highest mode rounded up to 50 cm⁻¹) |
| `--no-sticks` | — | Hide stick spectrum |
| `--n-labels` | `10` | Number of peak labels |
| `--min-label-sep` | `10` | Minimum cm⁻¹ separation between labelled peaks (shoulder merging) |
| `--prominence` | `0.01` | Prominence threshold (fraction of peak-to-baseline span) |
| `--title` | auto | Custom title; `'line1'`/`'line2'` select one line of the auto title |
| `--grid` | `both` | Grid visibility: both, x, y, or none |
| `--x-line` / `--y-line` | — | Vertical / horizontal reference lines |

### `compare_raman.py`

| Argument | Default | Description |
| --- | --- | --- |
| `files` (positional) | all `*.csv` in `--dir` | Input CSV files |
| `--dir` | `.` | Directory to scan when no files are given |
| `--temp` | `300.0` | Sample temperature in K for Stokes conversion |
| `--laser-wl` | `632.8` | Excitation laser wavelength in nm |
| `--raw-act` | — | Plot raw Raman activity S(ν) instead of Stokes intensity |
| `--gamma` | `0.25` | Lorentzian FWHM **in THz** |
| `--freq-min/max` | `0` / auto | Plot x-axis range (cm⁻¹) |
| `--norm` | — | Normalise all spectra to the global maximum |
| `--norm-each` | auto with `--offset` | Normalise each spectrum to its own maximum |
| `--re-norm` | — | Re-normalise to the maximum *within* the `--freq-min`/`--freq-max` window rather than the full spectrum (composes with `--norm`/`--norm-each`; no-op without a custom window) |
| `--offset` | `0.0` | Vertical spacing (waterfall); auto-applies `--norm-each` unless `--norm` is given |
| `--sticks` | — | Show stick spectrum |
| `--n-labels` | `10` | Prominence-selected peak labels per spectrum (waterfall only) |
| `--min-label-sep` | `10` | Minimum cm⁻¹ separation between labelled peaks |
| `--prominence` | `0.01` | Prominence threshold for label selection |
| `--labels` | auto | Override legend / trace labels |
| `--label-xfree` | `0.2` | Horizontal margin for the waterfall trace label (fraction of axis span) |
| `--title` | auto | Custom title; `'line1'`/`'line2'` select one auto-title line |
| `--grid` | `x` | Grid visibility |
| `--figsize` | auto | Figure size (width height, in inches) |
| `--x-line` / `--y-line` | — | Vertical / horizontal reference lines |
| `--vector` | — | Write a resolution-independent SVG instead of PNG (faster, preferred for publication) |
| `--dpi` | `600` | Raster resolution for PNG (lower renders faster, e.g. `300`) |
| `--jobs` | auto | Worker processes for Lorentzian broadening (auto = min(#files, CPU count); `1` forces sequential) |
| `--out` | auto | Output name (encodes formula + normalisation mode) |

### `compare_raman_matrix.py`

| Argument | Default | Description |
| --- | --- | --- |
| `files` (positional) | auto-detect | Input CSV files. If omitted, composition subfolders in the cwd (or `--matrix-root`) are auto-discovered |
| `--matrix-root` | cwd (if it has composition subfolders) | Directory containing one subfolder per composition; one canonical CSV (prefer `*_NAC.csv` matching the folder tag) is picked per folder |
| `--dir` / `--pattern` | `.` / `*.csv` | Flat directory + glob, used only when `files` / `--matrix-root` are not inferred |
| `--x-dopant` / `--y-dopant` | `Ca` / `Cl` | Dopant species defining the matrix axes |
| `--group-by` | `auto` | `auto`, `tags` (File_Label/filename), or `metadata` (exact numerical x-values) |
| `--reference` / `--no-reference` | — | Pristine CSV included in the matrix (overlaid on panels); `--no-reference` suppresses overlays |
| `--temp` | `300.0` | Sample temperature in K for Stokes conversion |
| `--laser-wl` | `632.8` | Excitation laser wavelength in nm |
| `--raw-act` | — | Plot raw Raman activity S(ν) instead of Stokes intensity |
| `--cutoff` | `1.0` | Stokes modes at/below this frequency (cm⁻¹) receive zero weight |
| `--fwhm` / `--gamma` | `0.25` | Common broadening FWHM **in THz** |
| `--freq-min/max` | `0` / auto | Display window (cm⁻¹); resolution grid still spans all modes |
| `--norm` | `each` | `each`, `global`, or `none` (aliases `--norm-each` / `--no-norm`) |
| `--jobs` | auto | Worker processes for Lorentzian broadening (auto = min(#files, CPU count); `1` forces sequential) |
| `--no-sticks` / `--stick-max` | on / `1.0` | Stick spectrum toggle and cap as fraction of panel maximum |
| `--n-labels` | `4` | Prominence-selected peak labels per panel |
| `--min-label-sep` | `10` | Minimum cm⁻¹ separation between labelled peaks |
| `--prominence` | `0.02` | Prominence threshold for label selection |
| `--step` | `0.05` | Axis-step (composition grid resolution) |
| `--grid` | `x` | Grid visibility |
| `--figsize` / `--font-size` | auto | Figure size and base font size |
| `--color` | auto | Base panel colour (matplotlib colour spec) |
| `--ylim` | auto | Shared y-range for all panels (YMIN YMAX) |
| `--title` | auto | Custom title; `'line1'`/`'line2'` select one auto-title line |
| `--x-line` / `--y-line` | — | Vertical / horizontal reference lines |
| `--out` | `./compare` (matrix-root mode) / auto | Output base path or directory (extensions added per `--formats`; defaults to `<matrix-root>/compare` in the auto-detection workflow) |
| `--formats` | `png` | Output formats: png, pdf, svg (plus a JSON manifest) |
| `--dpi` | 600 | Raster resolution for PNG |
| `--export-data` | — | Also write NPZ files (full-grid spectra, window spectra, mode weights) |

---

## Output CSV Format

Every CSV produced by the RASCBEC scripts includes a metadata header and, on the phonopy path, an Irrep column for mode symmetry labels:

```bash
# Formula: Na3PS4
# Dopants: Ca=0.125 Cl=0.0625
# File_Label: Ca01-Cl06
# E_field: 0.02
# Mode,Freq_cm-1,Activity,Irrep
0001,83.672345,148.546403,A1
0002,91.234567,0.001234,E
...
```

The `#`-prefixed lines are skipped by standard readers. `plot_raman.py`, `compare_raman.py`, and `compare_raman_matrix.py` parse them to auto-build legend labels, trace labels, figure titles, and the matrix composition axes. The `Irrep` column is used by the plotters to annotate peaks with their symmetry label; it is absent in CSVs produced by `RASCBEC_VASP.py` (which does not read `irreps.yaml`), and all tools handle the 3-column format transparently.

NAC multi-direction outputs (`_NAC.csv`) carry additional provenance lines and Lebedev-weighted activities:

```bash
# Formula: Na3PS4
# E_field: 0.02
# Phonon_treatment: NAC_Lebedev_order7
# Activity_semantics: quadrature_weight_times_raw_Placzek_activity
# Row_semantics: directional_sticks_not_unique_modes
# Mode,Freq_cm-1,Activity,Irrep
000001,83.672345,12.370534,
...
```

The companion `<name>.directions.json` file records the 26 directions, their Lebedev weights, retained and skipped modes, and the thresholds used.

---

## Figure Outputs

Each plotting tool writes one or more images (and, for the matrix, a JSON manifest) whose filename encodes the formula, physical mode, and normalisation, so the files are self-describing and never collide. The CSV is the data; the images are the publication figures and the visual comparison artefacts.

| Script | Default image | Format / resolution | What it is for |
| --- | --- | --- | --- |
| `plot_raman.py` | `<csv-stem>.png` (`.svg` with `--vector`) | PNG 600 dpi, or SVG | The single-composition spectrum: broadened Stokes intensity (or raw S(ν) with `--raw-act`) with prominence-selected peak labels and their irreps, and a two-line symbolic title. The primary figure for one composition |
| `compare_raman.py` | `compare_<formula>_{stokes\|activity}_{enorm\|gnorm\|abs}.{png\|svg}` | PNG (or SVG with `--vector`) | Side-by-side comparison of several spectra — waterfall (each or globally normalised) or overlaid absolute — for the same composition at different fields, or different compositions at the same field |
| `compare_raman_matrix.py` | `compare_matrix_<formula>_{stokes\|activity}_{enorm\|gnorm\|abs}.{png\|svg\|pdf}` + `.json` | per `--formats` (default PNG; PDF/SVG available), plus a JSON manifest | The two-dopant composition matrix: an `x_dopant` × `y_dopant` grid of shared-scale panels for a full doping series, with a per-run provenance manifest (axis levels, FWHM, normalisation divisors, per-file metadata) |

The normalisation modes encoded in the waterfall/matrix filenames are:

- `enorm` — each spectrum is scaled to its own maximum (peak-shape /
  position comparison);
- `gnorm` — all spectra are scaled to the shared maximum (relative
  intensities preserved);
- `abs` — absolute scale (no normalisation).

`stokes` denotes the physically-weighted scattered intensity
`I(ν,T) ∝ (ν_L−ν)⁴/ν·[n(ν,T)+1]·A_s`; `activity` denotes the raw Raman activity S(ν) produced by `--raw-act`.

For the matrix, `--export-data` additionally writes an `.npz` with the full-resolution and display-window spectra and per-mode weights, so the underlying numbers can be re-plotted without re-running the calculation. Existing outputs are overwritten on each run.

---

## Known Limitations

### Zener tunneling limits the safe EFIELD_PEAD range

For small-bandgap inorganic solids, the Zener criterion places a tight upper bound on the safe field magnitude:

```bash
E_max (eV/Å) ≈ E_gap / (10 × N_k × c)
```

where `E_gap` is the DFT bandgap (eV), `N_k` is the number of k-points along the field direction, and `c` is the longest lattice parameter (Å). For Na₃PS₄ with a 5×5×5 Gamma-centered k-mesh, `E_max ≈ 0.006 eV/Å` — far below the field strengths used in the original GeO₂ benchmark (E = 0.1 eV/Å). Fields above this limit produce Zener-corrupted spectra dominated by spurious high-frequency peaks. Fields too far below it may produce near-zero activities for all modes due to signal falling below the SCF precision floor (controlled by EDIFF). Recommended starting point: `EFIELD_PEAD ≈ 0.5 × E_max`, `EDIFF = 1E-7`.

---

## Upstream Reference Example: Rutile GeO₂

The upstream `Example/` directory provides a `POSCAR`, eight `OUTCAR*` files, and the VASP DFPT exports `freqs_vasp.dat` and `eigvecs_vasp.dat`. To run these inputs with the fork’s VASP script, arrange the `OUTCAR` files in the expected subdirectories and specify the field magnitude explicitly. Each example `OUTCAR` contains a single `EFIELD_PEAD` entry:

```bash
cd Example
# Assemble subdirectory layout (OUTCAR1 -> ./1/OUTCAR, etc.)
for d in 1 m1 x mx y my z mz; do mkdir -p $d && cp OUTCAR$d $d/OUTCAR; done
python ../RASCBEC_VASP.py --E 0.1          # uses VASP DFPT eigenvectors directly
```

Expected output files for the supplied field magnitude:

```bash
GeO2_E0.1.csv
GeO2_E0.1.png
```

> `RASCBEC_phonopy.py` reads `qpoints.yaml` + `irreps.yaml`, which are **not** shipped in `Example/`. To exercise the phonopy path (or the NAC multi-direction path) you must first generate those YAML files in your own working directory (Workflow step 3, or `gen_nac.py`). `Example/` provides the VASP DFPT reference only.

Reference activities for cross-checking are in `Example/raman_vasp.dat` (VASP path) and `Example/raman_phonopy.dat` (phonopy path).

---

## Citation

Please cite the original RASCBEC paper for the underlying method:

```text
Zhang, Rui, et al. "RASCBEC: Raman spectroscopy calculation via born effective charge." Computer Physics Communications 307 (2025): 109425.
https://doi.org/10.1016/j.cpc.2024.109425
```

---

*Fork maintained by [PhnRvTjN](https://github.com/PhnRvTjN).
Original repository: [RASCBEC](https://github.com/rruuiizz/RASCBEC).*
