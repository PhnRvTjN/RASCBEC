#!/usr/bin/env python3
# -*- coding: utf-8 -*-

r"""
compare_raman.py — overlay and compare Raman spectra from multiple RASCBEC CSV
files (single composition matrix or a mixed set of compositions, structural
variants, and doped samples) in a publication-ready figure.

Author:
  Phani Ravi Teja Nunna

License: GNU GENERAL PUBLIC LICENSE (GPL)

This is a self-contained reference for the script: what it reads and produces,
the physical model behind the intensities, every command-line option with its
default, the conventions used for trace labels, ordering, normalisation, and
output naming, plus worked examples.

================================================================================
1. WHAT IT DOES
================================================================================
For each input RASCBEC CSV it

  1. reads the calculated phonon modes (frequency + isotropic Raman activity),
  2. converts the raw Placzek activity to a physically meaningful intensity
     (Stokes scattering rate) — see §3,
  3. broadens each mode into a Lorentzian and sums them into a smooth spectrum,
  4. overlays all spectra on one axis, or stacks them as a "waterfall"
     (--offset) for side-by-side peak-position / shape comparison,

and saves a single PNG (or SVG with --vector) figure.

Input file formats (both supported, no conversion needed):
  * 4-column CSV:  Mode, Freq_cm-1, Activity, Irrep   (current RASCBEC_phonopy)
  * 3-column CSV:  Mode, Freq_cm-1, Activity          (legacy)
  * an optional leading "# Key: value" comment block is read as metadata
    (Formula, Dopants, E_field, …) and drives the auto-generated title and
    trace labels.

Output filename (unless --out is given):
    compare_<formula|mixed>_<stokes|activity>_<norm>.png
  where <norm> ∈ {abs, enorm, gnorm, enorm_w, gnorm_w} — see §5.

================================================================================
2. QUICK START
================================================================================
    # All *.csv in the current directory, waterfall at T = 300 K
    python compare_raman.py --offset 0.4

    # Explicit files, columnar vs rock-salt LLTO arrangements
    python compare_raman.py C-210-79_E0.02.csv R-616-59_E0.02.csv --offset 0.4

    # Every *.csv in a specific folder, sorted by composition
    python compare_raman.py --dir ~/Desktop/LLT_New/10_rerascbec --offset 0.4

    # Overlay with raw Placzek activity (no 1/nu or thermal factors)
    python compare_raman.py *.csv --raw-act

    # Variable temperature comparison
    python compare_raman.py *.csv --offset 0.4 --temp 100
    python compare_raman.py *.csv --offset 0.4 --temp 600

    # Match an experiment with a 100 cm^-1 Raman filter cutoff: show only
    # >= 100 cm^-1 and re-normalize to the in-window maximum
    python compare_raman.py *.csv --freq-min 100 --norm --re-norm

    # Custom laser line (e.g. 532 nm green) and vector output
    python compare_raman.py *.csv --offset 0.4 --laser-wl 532 --vector

================================================================================
3. PHYSICAL MODEL — FROM RASCBEC OUTPUT TO PLOTTABLE INTENSITY
================================================================================
RASCBEC outputs the Placzek isotropic powder Raman activity

    A_s = 45 α'² + 7 γ'²  ∝  | ∂α/∂Q_s |²            (α = molecular polarizability)

The experimental Stokes-scattered photon rate at frequency ν is

    I_s(ν, T) ∝  (ν_L − ν_s)⁴ / ν_s  ·  [ n(ν_s, T) + 1 ]  ·  A_s

with the three extra factors the detector actually sees:
  * (ν_L − ν_s)⁴   — dipole radiation / laser-frequency term (ν_L = laser),
  * 1 / ν_s         — harmonic zero-point coordinate amplitude,
  * n(ν_s, T) + 1   — Bose-Einstein phonon population (+1 for spontaneous).

By default this script applies all three (T = 300 K, 632.8 nm laser), so
compositions are compared on the same physical footing as an experiment.
Why it matters:
  * In molecular framework compounds (e.g. Na3PS4) the spectrum is dominated by
    high-frequency stretching modes (~400–500 cm^-1); low-frequency cation
    motions (< 200 cm^-1) are weak, so raw activity already looks experimental.
  * In polar perovskite solid electrolytes (e.g. LLTO, Li3xLa(2/3−x)TiO3) the
    low-frequency region (< 300 cm^-1) involves large-amplitude, highly
    polarizable cation translations coupled to TiO6 tilts. Dropping the
    [n(ν,T)+1]/ν_s factor suppresses those bands by ~4–7× relative to the
    high-frequency Ti–O stretches, badly misweighting the figure.

To reproduce raw activity in a thesis/paper: use --raw-act and cite A_s directly.
To reproduce the Stokes conversion: cite the expression above with your T and
laser wavelength (both reported in the figure title / parameter line).

Broadening: each mode is convolved with a symmetric Lorentzian of half-width
--gamma (default 0.25 THz ≈ 8.34 cm^-1, converted internally via THZCM1).
Tails from modes outside the displayed window are still included.

================================================================================
4. COMMAND-LINE OPTIONS  (default in brackets)
================================================================================
INPUT / OUTPUT
  files            CSV files to compare (shell globs OK). [none → all *.csv in --dir]
  --dir DIR        Folder to scan for *.csv when no files are given. [.]
  --out NAME       Output filename (extension inferred). [auto, see §1]
  --vector         Write SVG (resolution-independent) instead of PNG.
  --dpi N          Raster resolution for PNG. [600; ignored for SVG]

PHYSICAL MODEL
  --temp T         Temperature in K for the Bose-Einstein factor. [300.0]
  --laser-wl NM    Excitation laser wavelength in nm. [632.8]
  --raw-act        Plot raw activity S(ν) — skip 1/ν and the thermal factors.
  --gamma THZ      Lorentzian FWHM in THz. [0.25]

DISPLAYED FREQUENCY WINDOW (cm^-1)
  --freq-min V     Lower x-limit. [0.0]
  --freq-max V     Upper x-limit. [auto: highest mode rounded up to 50 cm^-1]
                   (a window that is inverted or misses the data falls back to
                    auto with a printed note)

NORMALIZATION
  --norm           Normalize all spectra to the global maximum.
  --norm-each      Normalize each spectrum to its own maximum. (default w/ --offset)
  --re-norm        Re-normalize to the maximum INSIDE the --freq-min/max window
                   instead of the full spectrum (composes with the above).
                   No-op without a custom window (a note is printed).
  [none]           Absolute intensities (no scaling).

WATERFALL (STACKING)
  --offset V       Vertical spacing between stacked spectra. [0 = overlaid]
                   Implies --norm-each unless --norm is given.
  --sticks         Overlay the discrete stick spectrum under each composition.

PEAK LABELS  (waterfall mode only)
  --n-labels N     Number of peak-frequency labels per trace. [10; 0 = off]
  --min-label-sep  Min cm^-1 between labelled peaks. [10]
  --prominence F   Peak-detection prominence threshold (fraction). [0.01]
  --label-xfree F  Inset of the trace label from the right edge (fraction). [0.2]

LABELS / TITLE / DECOR
  --labels ...     Custom labels, one per file in order.
  --title TEXT     Custom title; 'line1'/'line2' selects an auto line; '' omits.
  --grid {both,x,y,none}   Grid visibility. [x]
  --figsize W [H]  Figure size in inches (1 value = square). [auto]
  --x-line X ...   Vertical reference line(s) at these cm^-1.
  --y-line Y ...   Horizontal reference line(s) at these values.

PERFORMANCE
  --jobs N         Worker processes for Lorentzian broadening. [auto =
                   min(#files, CPUs); 1 = sequential]

================================================================================
5. CONVENTIONS YOU SHOULD KNOW
================================================================================
* Trace labels — disambiguation ladder (most → least specific):
  - Undoped trace:   the stoichiometric formula in bold mathtext, e.g.
                     Li0.12La0.62TiO3  →  $Li_{0.12}La_{0.62}TiO3$.
  - Doped trace:      the dopants are folded into the stoichiometric formula
                     (e.g. Li0.33La0.56TiO3 + Y,Ga →
                     $Li_{0.33+y}La_{0.56-x}Y_xTi_{1-y}Ga_yO3$), with the
                     numeric fraction legend (x_Y=…, y_Ga=…) on the next line.
  - Structural variants of the SAME composition (e.g. 27-1 and 78-1 are both
                     Li0.12La0.62TiO3) are told apart by the run-ID header in
                     parentheses, e.g. Li0.12La0.62TiO3 (27-1) vs (78-1).
  - The E-field is only appended when it actually differs between samples
    ("| E=0.02 eV/Å"); when every sample shares one E it is omitted.
  - If every trace is the same composition at the same E (a pure run-ID
    matrix), the bare run-ID is used as the whole label (C-210-79, R-616-59).
  - A warning is printed whenever any two traces end up with the same label.

* Ordering — when files come from --dir (a folder glob), traces are sorted by
  base composition (parsed formula, so Li0.12 < Li0.31 < Li0.9 and doping at
  any site orders correctly), then by label. Explicitly-passed files and a
  custom --labels list keep the order you give them.

* Normalization modes (→ output suffix / y-axis wording):
  - abs     absolute, no scaling
  - enorm   per-spectrum max        ("normalized per spectrum")
  - gnorm   global max             ("normalized to global max")
  - enorm_w per-spectrum, in-window ("…per spectrum in window")   [--re-norm]
  - gnorm_w global, in-window       ("…global max in window")     [--re-norm]

* Waterfall layout — each trace sits on its own baseline; the label is drawn
  to the right, just above the trace (no background fill, so light colours keep
  their contrast). Peak labels are chosen by prominence, not raw height, and a
  weak shoulder within --min-label-sep of a stronger peak is merged into it.

* Colour — traces are coloured in hue order from tab10 (or turbo when there
  are ≥10 traces) for maximum contrast between neighbours.

================================================================================
6. THESIS / PAPER METHODOLOGY SNIPPET (adaptable)
================================================================================
"Raman spectra were computed from DFT phonon calculations using the RASCBEC
workflow, which evaluates the full first-order and (for non-centrosymmetric
cells) second-order Raman tensors on a dense q-mesh and returns the isotropic
powder activity A_s = 45α'² + 7γ'² per phonon mode. For comparison with
experiment, each activity was converted to the Stokes scattering intensity
I_s(ν) ∝ (ν_L − ν_s)⁴ ν_s⁻¹ [n(ν_s, T) + 1] A_s at T = 300 K with a
632.8 nm excitation, convolved with a Lorentzian of FWHM 0.25 THz, and
normalized [per spectrum / to the global maximum / to the in-window maximum].
Peak positions and relative intensities of the compositions were then
compared in a single overlay/waterfall plot."

================================================================================
7. EXAMPLES
================================================================================
    # Overlay several compositions with global normalization
    python compare_raman.py A_E0.02.csv B_E0.02.csv C_E0.02.csv --norm

    # Waterfall peak-position comparison, per-spectrum normalization
    python compare_raman.py *.csv --offset 0.4 --norm-each

    # Focus on the high-frequency fingerprint region only
    python compare_raman.py *.csv --freq-min 350 --freq-max 650 --offset 0.4

    # Compare raw activity vs Stokes side by side (run twice)
    python compare_raman.py *.csv --raw-act --offset 0.4
    python compare_raman.py *.csv --offset 0.4

    # Vector (SVG) figure at high detail, custom label set
    python compare_raman.py A.csv B.csv --vector \
        --labels "LLTO-27" "LLTO-78" "LLTO-Y/Ga"
"""

import argparse
import colorsys
import glob as _glob
import multiprocessing as mp
import os
import time
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.collections import LineCollection

from plot_raman import (
    activity_to_stokes_intensity, build_raman_title,
    formula_to_mathtext, lorentzian, read_raman_csv,
    select_labeled_peaks, select_title_line, set_style,
    THZCM1, DEFAULT_LASER_WL, DEFAULT_TEMP,
    STICK_A, STICK_LW, STICK_MAX_FRAC,
    ASPECT_RATIO, UWM_GOLD, UWM_GREY
)
# Shared --jobs worker-count resolution (same helper the NAC/phonopy pipeline
# uses) so the broadening-parallelism knob behaves identically everywhere.
import gen_nac as nq
from gen_nac import UI, Bar, Progress, finish, fmt_secs

# ---------------------------------------------------------------------------
# Defaults (aligned with plot_raman.py / plot_raman_waterfall.py)
# ---------------------------------------------------------------------------
UPPER_OFFSET_RATIO = 4.0      # Waterfall: upper padding = ratio x --offset (lower = 1 x --offset)

# Note: the publication-ready rcParams come from plot_raman.set_style (see
# import above); compare_raman applies it with compact=True in main().

# ---------------------------------------------------------------------------
# High-contrast colour selection (mirrors plot_raman_waterfall.py)
# ---------------------------------------------------------------------------

def _tab_by_hue():
    """Tableau tab10 colours sorted by HSV hue (rainbow order)."""
    cmap = plt.get_cmap("tab10")
    return sorted(
        (to_rgb(cmap(i / 9)) for i in range(10)),
        key=lambda rgb: colorsys.rgb_to_hsv(*rgb)[0],
    )


def pick_colors(n: int):
    """
    Pick ``n`` high-contrast colours in rainbow order from tab10.

    Indices are evenly spaced across the hue-sorted palette so contrast
    scales with series count. If n >= 10, fall back to the ``turbo`` colormap.
    """
    if n <= 0:
        return []

    palette = _tab_by_hue()
    n_pal = len(palette)

    if n == 1:
        return [palette[n_pal // 2]]

    if n >= n_pal:
        cmap = plt.get_cmap("turbo")
        return [cmap(0.08 + 0.84 * i / (n - 1))[:3] for i in range(n)]

    idxs = [round(i * (n_pal - 1) / (n - 1)) for i in range(n)]
    out = []
    used = set()
    for j in idxs:
        k = int(j)
        while k in used and k < n_pal - 1:
            k += 1
        while k in used and k > 0:
            k -= 1
        used.add(k)
        out.append(palette[k])
    return out


# ---------------------------------------------------------------------------
# Spectrum broadening
# ---------------------------------------------------------------------------
# lorentzian() and activity_to_stokes_intensity() are imported from plot_raman
# (see the import block above); they were previously duplicated here.

def build_spectrum(
    freqs_cm1: np.ndarray,
    weights: np.ndarray,
    x: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """
    Absolute Lorentzian-broadened spectrum on grid x.

    Every mode contributes to the spectrum, including the Lorentzian tails
    of modes whose centres lie outside the displayed frequency interval.
    """
    spectrum = np.zeros_like(x)
    for f, w in zip(freqs_cm1, weights):
        if w > 0:
            spectrum += lorentzian(x, f, w, gamma)
    return spectrum


def _broaden_one(payload: tuple) -> np.ndarray:
    """Broaden one spectrum (worker unit).

    Module-level (not a closure) so it is picklable and can run in a
    ``ProcessPoolExecutor`` -- the Lorentzian sum is pure NumPy and GIL-bound,
    so a *process* pool (not threads) gives real CPU parallelism. Each payload
    is self-contained (its own freqs/weights, the shared grid x, gamma), so
    workers need no cross-process coordination and the output is bit-identical
    to the sequential path (same float operations, same order per spectrum).

    Parameters
    ----------
    payload : tuple
        (freqs_cm1, weights, x, gamma) -- all plain ndarrays / floats.

    Returns
    -------
    np.ndarray -- the broadened spectrum on the shared grid ``x``.
    """
    freqs_cm1, weights, x, gamma = payload
    return build_spectrum(freqs_cm1, weights, x, gamma)


def broaden_spectra(all_freqs, all_weights, x, gamma, jobs=None):
    """Broaden every spectrum, in parallel across files when beneficial.

    Mirrors the repo's parallelism pattern (``gen_nac.py`` /
    ``RASCBEC_phonopy.py``): a ``ProcessPoolExecutor`` with a ``fork`` context
    (reuses the already-imported NumPy, no re-import), at most one worker per
    spectrum and per CPU. Falls back to the sequential loop when there is
    nothing to parallelise or ``jobs`` resolves to 1. Results are returned in
    input order regardless of completion order.
    """
    payloads = [(freqs, weights, x, gamma)
                for freqs, weights in zip(all_freqs, all_weights)]
    n = len(payloads)
    if n <= 1 or jobs is not None and jobs <= 1:
        return [_broaden_one(p) for p in payloads]

    workers = min(n, nq.resolve_worker_count(
        jobs, max(1, os.cpu_count() or 1)))
    if workers <= 1:
        return [_broaden_one(p) for p in payloads]

    # 'fork' reuses the already-imported module in workers (no re-import of
    # numpy/matplotlib); safe here because no threads are running at fork time.
    try:
        ctx = mp.get_context('fork')
    except ValueError:  # platforms without fork
        ctx = None
    UI().step(f"broadening {n} spectra on {workers} worker process(es) "
          f"(--jobs {jobs if jobs is not None else 'auto'})")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        return list(pool.map(_broaden_one, payloads, chunksize=1))


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------

def expand_globs(patterns: List[str]) -> List[str]:
    """Expand shell wildcard patterns into file lists."""
    files = []
    for p in patterns:
        expanded = sorted(_glob.glob(p))
        files.extend(expanded if expanded else [p])
    return files


def load_csv(filepath: Union[str, Path]) -> Tuple[np.ndarray, np.ndarray, List[str], Dict]:
    """
    Load a RASCBEC CSV file. Returns (freqs_cm1, activities, irrep_labels, meta).

    Thin wrapper over the shared :func:`plot_raman.read_raman_csv`; the only
    adjustment is keeping ``meta['e_field']`` as a string (or ``''`` when
    absent) so the label/title code below can treat it as a plain string.
    """
    freqs, acts, irreps, meta = read_raman_csv(filepath)
    e = meta.get('e_field')
    meta['e_field'] = '' if e is None else str(e)
    return freqs, acts, irreps, meta


def filename_fallback(filepath: Union[str, Path]) -> Tuple[str, str]:
    """
    Extract (chem_tag, efield) from a chemistry-based filename as a fallback.

    The tag is everything before the first E-field token (an ``E``-prefixed
    numeric token) and the e-field is that token's value; any trailing tokens
    after the E-field (run suffixes) are dropped from the tag.

    Examples:
        Na3PS4_E0.02.csv -> ('Na3PS4', '0.02')
        C-210-79_E0.02.csv -> ('C-210-79', '0.02')
        C-214-79_E0.02_NAC.csv -> ('C-214-79', '0.02')
    """
    stem = Path(filepath).stem
    inner = stem[6:] if stem.startswith('raman_') else stem
    tokens = inner.split('_')
    for i, tok in enumerate(tokens):
        if tok.lower().startswith('e') and len(tok) > 1:
            val = tok[1:]
            try:
                float(val)
            except ValueError:
                continue
            return '_'.join(tokens[:i]), val
    return inner, ''


def chem_label(meta: Dict, filepath: Union[str, Path]) -> str:
    """Chemical part of a trace label.

    When the spectrum is undoped, returns the formula as a bold subscripted
    mathtext string (e.g. ``$\\mathbf{Na}_{3}\\mathbf{P}\\mathbf{S}_{4}$``),
    matching how the figure title renders it; if the formula is missing,
    falls back to the filename tag. When a non-"Undoped" dopant string is
    present, returns ``[Dopants]`` (``build_trace_labels`` replaces this with
    the subscript dopant-fraction legend).
    """
    formula = meta.get('formula', '')
    dopants = meta.get('dopants', '')
    if dopants and dopants != "Undoped":
        return f"[{dopants}]"
    if formula:
        return formula_to_mathtext(formula)
    return filename_fallback(filepath)[0]


def get_efield(meta: Dict, filepath: Union[str, Path]) -> str:
    """Return E-field string from metadata or filename fallback."""
    return meta.get('e_field', '') or filename_fallback(filepath)[1]


# Subscript letters for dopant fractions, shared with the title builder so a
# trace label and the formula title agree on which letter is which dopant.
DOPANT_LETTERS = "xyzwuv"


def dopant_fraction_label(meta: Dict) -> str:
    """Mathtext dopant-fraction legend for a trace label.

    Parses the ``"Sp=val Sp=val ..."``, ``dopants`` metadata and renders the
    fractions on a single line, comma-separated:
    ``$x_{Ca}=0.125$, $y_{Cl}=0.0625$`` (the letter is subscripted on the
    dopant element, then its value). Returns ``''`` when there are no dopants.
    """
    letters = DOPANT_LETTERS
    pairs = []
    for entry in (meta.get('dopants', '') or '').split():
        if '=' not in entry:
            continue
        sp, val = entry.split('=', 1)
        try:
            pairs.append((sp, float(val)))
        except ValueError:
            continue
    if not pairs:
        return ''
    return ", ".join(
        f"$\\mathbf{{{letters[i]}}}_{{{sp}}}={val:.2f}$" for i, (sp, val) in enumerate(pairs))


def _dopants_key(meta: Dict) -> str:
    """Canonicalised dopants string for identity comparison (order-insensitive)."""
    return " ".join(
        f"{k}={v}" for k, v in sorted(
            (entry.split('=', 1) for entry in (meta.get('dopants', '') or '').split()
             if '=' in entry)))


def build_legend_labels(all_meta: List[Dict], files: List[str]) -> Tuple[List[str], bool, List[Optional[str]]]:
    """Build trace labels, keeping members of a colliding group unique.

    Traces sharing an identical chemistry label -- e.g. several structural
    variants of the same composition (27-1 and 78-1 are both
    Li0.12La0.62TiO3) -- need disambiguation. The E-field suffix is the LAST
    resort: it is added only when the E-field actually differs across the
    samples (``len(set(E)) > 1``). When every sample shares one E-field the
    suffix carries no information and is omitted, so disambiguation falls to
    the filename header (run ID):

    - a group spanning *every* trace (identical chemistry across the board,
      e.g. a C-210-79 vs R-616-59 run-ID matrix) keeps the bare filename
      header as the most readable label (``C-210-79``);
    - a partial group (mixed comparison: some compositions have several
      structures alongside other compositions) keeps the chemistry label and
      appends the header in parentheses (``Li0.12La0.62TiO3 (27-1)``).

    Returns
    -------
    labels : list of str
    efield_in_legend : bool -- an E-field suffix was appended to some labels.
    tags : list of str or None -- the filename header used to disambiguate
        each trace (None when the trace is unique within its group).
    """
    chem_labels = [chem_label(m, f) for m, f in zip(all_meta, files)]
    efields = [get_efield(m, f) for m, f in zip(all_meta, files)]
    distinct_efields = set(e for e in efields if e)

    # The E-field suffix is only meaningful when it actually differs between
    # samples; if every sample shares one E-field it disambiguates nothing
    # and is dropped (run-ID header takes over).
    efield_in_legend = len(distinct_efields) > 1

    # Group traces by (chemistry label, E field) when the E-field matters,
    # else by chemistry label alone. Members of a group with more than one
    # trace are indistinguishable by chemistry and need the filename header.
    key_of = (lambda c, e: (c, e)) if efield_in_legend else (lambda c, e: (c,))
    groups: Dict[tuple, List[int]] = {}
    for i, key in enumerate(map(key_of, chem_labels, efields)):
        groups.setdefault(key, []).append(i)

    n = len(files)
    same_dopants = len(set(_dopants_key(m) for m in all_meta)) == 1
    labels = []
    tags: List[Optional[str]] = [None] * n
    for i, (c, e) in enumerate(zip(chem_labels, efields)):
        base = f"{c} | E={e} eV/Å" if (efield_in_legend and e) else c
        members = groups[key_of(c, e)]
        if len(members) > 1:
            header = filename_fallback(files[i])[0]
            if len(members) == n and same_dopants:
                # A single group covers everything (legacy tag mode): the
                # bare run-ID header is the most readable label.
                base = header
            else:
                base = f"{base} ({header})"
            tags[i] = header
        labels.append(base)
    return labels, efield_in_legend, tags


def build_output_name(all_meta: List[Dict], norm_mode: str, raw_act: bool) -> str:
    """Generate output filename encoding formula, normalization, and physical mode."""
    formulae = [m.get('formula', '') for m in all_meta]
    unique_f = set(f for f in formulae if f)
    formula = list(unique_f)[0] if len(unique_f) == 1 else 'mixed'
    suffix = "activity" if raw_act else "stokes"
    return f"compare_{formula}_{suffix}_{norm_mode}.png"


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def parse_args():
    # The full module docstring is a self-contained reference; keep it out of
    # ``-h`` (it would flood the terminal) and expose it via a dedicated flag
    # below instead.
    p = argparse.ArgumentParser(
        description='Compare Raman spectra from multiple RASCBEC CSV files with Stokes thermal conversion.',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    # --- input / output ---
    p.add_argument('files', nargs='*',
                   help='Input CSV files (shell glob patterns accepted). '
                        'If omitted, all *.csv in --dir are used.')
    p.add_argument('--dir', type=str, default='.',
                   help='Directory to search for *.csv input files when no '
                        'files are given on the command line (default: cwd).')
    p.add_argument('--out', default=None,
                   help='Output image filename (default: compare_<formula>_<mode>_<norm>.png). '
                        'Extension is inferred; .svg is written when --vector is given.')

    # --- output format / resolution (same levers as plot_raman.py) ---
    p.add_argument('--vector', action='store_true',
                   help='Write a resolution-independent SVG instead of a PNG '
                        '(mirrors plot_raman.py --vector). Implied by an '
                        'explicit --out ...svg extension; also faster than a '
                        '600-dpi raster.')
    p.add_argument('--dpi', type=int, default=None,
                   help='Raster resolution for PNG output (default: the '
                        "rcParams['savefig.dpi'] = 600). Lower values render "
                        'faster at the cost of raster resolution; ignored for '
                        'vector/SVG output.')

    # --- parallelism ---
    p.add_argument('--jobs', type=int, default=None,
                   help='Number of worker processes to use for the Lorentzian '
                        'broadening (the only CPU-bound step). Each spectrum is '
                        'independent, so they broaden in parallel. Default: '
                        'auto = min(#files, CPU count). 1 forces sequential '
                        'processing (the original behaviour). The figure render '
                        'and CSV parsing are not parallelized (single figure).')

    # --- physical model (what is plotted and under what conditions) ---
    p.add_argument('--temp', type=float, default=DEFAULT_TEMP,
                   help=f'Sample temperature in K for the Bose-Einstein factor '
                        f'(default: {DEFAULT_TEMP:g} K)')
    p.add_argument('--laser-wl', type=float, default=DEFAULT_LASER_WL,
                   help='Excitation laser wavelength in nm '
                        f'(default: {DEFAULT_LASER_WL:g} nm)')
    p.add_argument('--raw-act', action='store_true',
                   help='Plot raw Raman activities S(nu) without 1/nu or thermal Bose factors')
    p.add_argument('--gamma', type=float, default=0.25,
                   help='Lorentzian FWHM in THz (default: 0.25 THz); converted '
                        'to cm^-1 internally via THZCM1.')

    # --- displayed frequency window (cm^-1) ---
    p.add_argument('--freq-min', type=float, default=0.0,
                   help='Lower x-axis limit in cm^-1 (default: 0)')
    p.add_argument('--freq-max', type=float, default=None,
                   help='Upper x-axis limit in cm^-1 (default: auto = highest '
                        'mode rounded up to the nearest 50 cm^-1)')

    # --- normalization ---
    norm = p.add_mutually_exclusive_group()
    norm.add_argument('--norm', action='store_true',
                      help='Normalize all spectra to the global maximum '
                           '(preserves relative intensities between compositions)')
    norm.add_argument('--norm-each', action='store_true',
                      help='Normalize each spectrum to its own maximum '
                           '(pure peak-shape / position comparison; default when --offset is given)')
    p.add_argument('--re-norm', action='store_true',
                   help='Re-normalize each spectrum (or the global set) to the '
                        'maximum WITHIN the displayed --freq-min/--freq-max '
                        'window instead of over the full spectrum. Only takes '
                        'effect when a custom window is given; with the auto '
                        'window it is a no-op. Composes with --norm/--norm-each.')

    # --- waterfall ---
    p.add_argument('--offset', type=float, default=0.0,
                   help='Vertical spacing between stacked spectra for '
                        'waterfall view (default: 0 = overlaid). Lower padding '
                        f'below each spectrum is this value; upper padding '
                        f'above each spectrum is {UPPER_OFFSET_RATIO:g}x this '
                        f'value (see UPPER_OFFSET_RATIO). The trace label is '
                        'placed this amount above its spectrum. Automatically '
                        'applies --norm-each unless --norm is given.')

    # --- stick spectrum ---
    p.add_argument('--sticks', action='store_true',
                   help='Overlay stick (bar) spectrum for each composition')

    # --- peak labels ---
    p.add_argument('--n-labels', type=int, default=10,
                   help='Number of peak frequency labels per spectrum in '
                        'waterfall mode (default: 10; set 0 to disable).')
    p.add_argument('--min-label-sep', type=float, default=10.0,
                   help='Minimum separation in cm^-1 between labelled peaks '
                        'in waterfall mode (default: 10; set 0 to disable).')
    p.add_argument('--prominence', type=float, default=0.01,
                   help='Prominence threshold (fraction of peak-to-baseline '
                        'span) used to detect labellable peaks (default: 0.01)')
    p.add_argument('--label-xfree', type=float, default=0.2,
                   help='Horizontal margin for the waterfall trace label, as a '
                        'fraction of the x-range to inset from the right edge '
                        '(default: 0.2).')

    # --- trace labels ---
    p.add_argument('--labels', nargs='+', default=None,
                   help='Custom legend labels, one per file in order')

    # --- title ---
    p.add_argument('--title', type=str, default=None,
                   help='Custom figure title (default: auto-generated). Pass '
                        "'line1' or 'line2' to show only the formula line or "
                        "only the parameters line of the auto-generated title, "
                        'or an empty string --title "" to omit the title.')

    # --- decorations (grid, figure size & reference lines) ---
    p.add_argument('--grid', choices=['both', 'x', 'y', 'none'], default='x',
                   help='Grid visibility: x (default), both, y, or none')
    p.add_argument('--figsize', type=float, nargs='+', default=None,
                   metavar=('WIDTH', 'HEIGHT'),
                   help='Override figure size in inches (default: auto from '
                        'data range / offset). Pass one value for a square '
                        'figure (e.g. --figsize 8) or two for WIDTH HEIGHT '
                        '(e.g. --figsize 6 8).')
    p.add_argument('--x-line', type=float, nargs='+', default=None, metavar='X',
                   help='Draw a vertical reference line at each of these '
                        'x-axis (wavenumber) values in cm-1 (e.g. --x-line 420 600)')
    p.add_argument('--y-line', type=float, nargs='+', default=None, metavar='Y',
                   help='Draw a horizontal reference line at each of these '
                        'y-axis values (e.g. --y-line 1.0 0.5)')
    # The full module docstring is a self-contained reference for the script.
    # It is deliberately kept OUT of ``-h`` (which would flood the terminal);
    # ``--help-ref`` prints it and exits.
    p.add_argument('--help-ref', action='store_true',
                   help='Print the full self-contained reference (the module '
                        'docstring) and exit. Not part of -h to keep it concise.')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def resolve_input_files(args) -> List[str]:
    """Resolve the input CSV files (explicit args or a glob of --dir)."""
    if args.files:
        files = expand_globs(args.files)
    else:
        files = sorted(_glob.glob(str(Path(args.dir) / "*.csv")))
    if not files:
        raise SystemExit(
            "No input CSV files found. "
            "Pass file paths or use --dir to point at a folder of *.csv.")
    return files


def load_all(files: List[str]):
    """Load every CSV into parallel lists of (freqs, acts, irreps, meta)."""
    all_freqs, all_acts, all_irreps, all_meta = [], [], [], []
    for f in files:
        freqs, acts, irreps, meta = load_csv(f)
        all_freqs.append(freqs)
        all_acts.append(acts)
        all_irreps.append(irreps)
        all_meta.append(meta)
    return all_freqs, all_acts, all_irreps, all_meta


def composition_sort_key(meta: Dict, filepath: Union[str, Path]) -> tuple:
    """Sort key for a trace's base composition (its formula, or the tag).

    Traces of the same composition (different structural variants, dopants,
    or E fields) share the key, so they group together.

    The formula is parsed into an ordered list of (element, coefficient)
    pairs, and the full pair list is used as the comparison key.  This
    handles stoichiometry changes at *any* position in the formula, not
    just the first element:

    - ``Li0.12La0.62TiO3`` → ``[('li',0.12), ('la',0.62), ('ti',1.0), ('o',3.0)]``
    - ``Li0.31La0.56TiO3`` → ``[('li',0.31), ('la',0.56), ('ti',1.0), ('o',3.0)]``
    - ``Na3PS3.95Cl0.05``  → ``[('na',3.0), ('p',1.0), ('s',3.95), ('cl',0.05)]``
    - ``Na3PS4``           → ``[('na',3.0), ('p',1.0), ('s',4.0)]``

    Pairs are compared in order (element name, then coefficient), so
    ``Li0.12…`` < ``Li0.31…`` < ``Li0.9…`` and ``S3.95`` < ``S4.0``
    regardless of which position in the formula the change occurs at.
    """
    formula = (meta.get('formula', '') or filename_fallback(filepath)[0]).strip()
    pairs = re.findall(r"([A-Z][a-z]?)([0-9.]+)?", formula)
    if not pairs:
        return (1, [])
    return (0, [(e.lower(), float(c) if c else 1.0) for e, c in pairs])


def sort_order(all_meta: List[Dict], files: List[str], args) -> List[int]:
    """Index order sorting traces by base composition, then trace label.

    Traces of the same composition are adjacent and listed in label order,
    so e.g. the run-ID headers sort deterministically within a composition.
    Explicitly passed files (args.files) and a custom --labels list keep
    their given order.
    """
    if args.files or args.labels:
        return list(range(len(files)))
    # Compute each trace's disambiguated label once (the same value shown in
    # the figure) and pair it with its base composition.
    labels, _, _ = build_legend_labels(all_meta, files)
    return sorted(
        range(len(files)),
        key=lambda i: (composition_sort_key(all_meta[i], files[i]),
                       labels[i].lower(),
                       filename_fallback(files[i])[0]))


def build_all_spectra(all_freqs, all_acts, args):
    """Build broadened spectra on a common grid that contains the display window.

    The resolution grid always spans every mode plus a 50 cm^-1 margin and also
    contains the displayed window, so a custom --freq-min/--freq-max zoom can
    never truncate a Lorentzian peak/tail before the max is determined. When
    --freq-max is not given, the auto upper axis limit mirrors plot_raman.py:
    the highest mode rounded up to the nearest 50 cm^-1.

    Returns
    -------
    spectra, x, in_window, full_min, full_max, freq_min, freq_max, all_weights
    """
    gamma = args.gamma * THZCM1

    # Data range spanning every mode.
    data_min = min(fq.min() for fq in all_freqs)
    data_max = max(fq.max() for fq in all_freqs)

    # Auto (default) range mirrors plot_raman.py: lower bound 0; upper bound the
    # highest mode, rounded up to the nearest 50 cm^-1 so
    # the axis lands on a "nice" value rather than a raw one (e.g. 670.9 -> 700).
    auto_freq_min = 0.0
    auto_freq_max = np.ceil(data_max / 50) * 50

    # Displayed (zoomed) window: the user's --freq-min/--freq-max, defaulting to
    # the auto range above when they are not given.
    freq_min = args.freq_min
    freq_max = args.freq_max if args.freq_max is not None else auto_freq_max

    # Fall back to the auto range on clear user error: an inverted window
    # (freq_min >= freq_max), or an explicit --freq-max that misses the data
    # entirely (almost always a typo). This honours a deliberate partial zoom
    # while keeping a peak from being cut off by accident.
    inverted = not (freq_min < freq_max)
    misses_data = (args.freq_max is not None
                   and not (freq_min <= data_max and freq_max >= data_min))
    if inverted or misses_data:
        reason = ("not a valid window (need --freq-min < --freq-max)" if inverted
                  else f"misses the data range [{data_min:g}, {data_max:g}]")
        UI().note(f"window [{freq_min:g}, {freq_max:g}] {reason}; "
          f"using the auto range [{auto_freq_min:g}, {auto_freq_max:g}] instead")
        freq_min, freq_max = auto_freq_min, auto_freq_max

    # Resolution grid: covers every mode (with a 50 cm^-1 margin) and always
    # contains the displayed window. The broadened spectrum is built and
    # normalised on this full range, so a custom --freq-min/--freq-max zoom can
    # never truncate a Lorentzian peak/tail (or change the peak used for
    # normalisation) before the max is determined.
    full_min = min(data_min - 50.0, freq_min)
    full_max = max(data_max + 50.0, freq_max)
    x = np.linspace(full_min, full_max, 10000)

    # Compute mode weights (Stokes intensity or raw activity)
    all_weights = []
    for freqs, acts in zip(all_freqs, all_acts):
        if args.raw_act:
            weights = np.copy(acts)
        else:
            weights = activity_to_stokes_intensity(
                freqs, acts,
                temp=args.temp,
                laser_wl=args.laser_wl,
            )
        all_weights.append(weights)

    # Build broadened spectra from calculated weights. Each spectrum is an
    # independent unit of work, so broaden across files in parallel (see
    # broaden_spectra); --jobs 1 reproduces the original sequential loop.
    spectra = broaden_spectra(all_freqs, all_weights, x, gamma, jobs=args.jobs)

    # Mask to the displayed frequency window; all window-dependent quantities
    # (trace-label position, peak labels, sticks) use in_window, while
    # normalisation uses the full spectrum.
    in_window = (x >= freq_min) & (x <= freq_max)

    return (spectra, x, in_window, full_min, full_max,
            freq_min, freq_max, all_weights)


def norm_spectra(spectra: List[np.ndarray], in_window, args) -> Tuple[List[np.ndarray], str, str]:
    """Normalize the spectra and return (spectra, y_label, norm_mode).

    By default normalisation is based on the FULL spectrum, even when the plot
    is zoomed to a custom --freq-min/--freq-max window, so zooming never
    rescales the traces. ``--re-norm`` instead normalizes to the maximum
    inside the displayed window (``in_window``), so the strongest peak in the
    zoomed region is the one that defines the scale.
    """
    # When re-normalizing, the max is taken over the displayed window only;
    # otherwise (the default) it is taken over the full spectrum.
    def _max(s):
        seg = s[in_window] if args.re_norm else s
        return float(seg.max()) if seg.size else 0.0

    re_norm = args.re_norm and in_window is not None

    if args.norm_each:
        m = [_max(s) for s in spectra]
        spectra = [s / mi if mi > 0 else s for s, mi in zip(spectra, m)]
        scope = 'per spectrum in window' if re_norm else 'per spectrum'
        y_label = 'Intensity (simulated, normalized ' + scope + ')' if not args.raw_act else 'Activity (normalized ' + scope + ')'
        norm_mode = 'enorm_w' if re_norm else 'enorm'
    elif args.norm:
        gmax = max(_max(s) for s in spectra)
        spectra = [s / gmax if gmax > 0 else s for s in spectra]
        scope = 'global max in window' if re_norm else 'global max'
        y_label = 'Intensity (simulated, normalized to ' + scope + ')' if not args.raw_act else 'Activity (normalized to ' + scope + ')'
        norm_mode = 'gnorm_w' if re_norm else 'gnorm'
    else:
        y_label = 'Stokes Intensity (simulated, arb. units, absolute)' if not args.raw_act else 'Raman Activity S(ν) (absolute)'
        norm_mode = 'abs'
    return spectra, y_label, norm_mode


def build_trace_labels(all_meta, files, args) -> List[str]:
    """Build the per-trace labels shown in the legend / beside each trace."""
    auto_labels, efield_in_legend, tags = build_legend_labels(all_meta, files)
    if args.labels:
        for i, lbl in enumerate(args.labels):
            if i < len(auto_labels):
                auto_labels[i] = lbl

    trace_labels = []
    for idx, (meta, lbl) in enumerate(zip(all_meta, auto_labels)):
        # An explicit --labels entry takes precedence over the auto-generated
        # chemistry/E-field label so users can disambiguate identical spectra.
        user_lbl = args.labels[idx] if args.labels and idx < len(args.labels) else None
        if user_lbl:
            trace_labels.append(user_lbl)
            continue
        # lbl already carries the subscripted mathtext formula (or run-ID
        # header) for undoped spectra; the E-field suffix was appended in
        # build_legend_labels when the E-field differs across samples. For
        # doped spectra lbl is the "[Dopants]" placeholder, replaced below.
        fl = lbl if lbl else (meta.get('formula', '') or meta.get('file_label', ''))
        dop_legend = dopant_fraction_label(meta)
        if dop_legend:
            # Doped composition: fold the dopants into the stoichiometric
            # formula (e.g. LiLa_{1-x}Y_xTi_{1-y}Ga_yO3) rather than a bare
            # host formula, and keep the numeric fractions on the next line
            # so the x/y letters are defined (the symbolic form only assigns
            # the letters, not their values).
            host = meta.get('formula', '')
            symbolic = formula_to_mathtext(host, meta.get('dopants', '')) if host else ''
            tag = tags[idx] if idx < len(tags) else None
            if symbolic:
                fl = symbolic + (f" ({tag})" if tag else "") + "\n" + dop_legend
            else:
                fl = dop_legend
        trace_labels.append(fl)

    # Warn whenever ANY pair of traces shares a label (partial collisions are
    # just as unreadable as a total one); the auto-generated labels are unique
    # by construction, so a collision here means a --labels override.
    seen: Dict[str, int] = {}
    for lbl in trace_labels:
        seen[lbl] = seen.get(lbl, 0) + 1
    for lbl, cnt in seen.items():
        if cnt > 1:
            UI().warn(f"{cnt} spectra share the identical trace label "
          f"'{lbl}' -- the legend cannot distinguish them. "
          "Pass distinct --labels to disambiguate.")

    return trace_labels


def build_plot_title(all_meta, files, args, gamma):
    """Resolve the figure title and the title-line selector.

    --title 'line1'/'line2' selects one line of the auto-generated title (it is
    not itself a custom title string); --title '' omits the title entirely; any
    other --title value is shown as-is.
    """
    title_line = "both"
    if args.title in ("line1", "line2"):
        title_line = args.title
        args.title = None
    if args.title == "":
        plot_title = None
    elif args.title is not None:
        plot_title = args.title
    else:
        formulae = [m.get('formula', '') for m in all_meta]
        unique_f = set(f for f in formulae if f)
        efields = [get_efield(m, f) for m, f in zip(all_meta, files)]
        unique_ef = set(e for e in efields if e)

        if len(unique_f) == 1:
            formula = list(unique_f)[0]
            # A dopant matrix shares one base host formula but varies the
            # dopant set per file (e.g. an undoped parent plus several doped
            # compositions). Read only file[0]'s dopants would drop the species
            # carried by the other files, so union the species across all files
            # (first-seen order) to recover the full symbolic formula
            # (e.g. Na_{3-2x-y}Ca_xPS_{4-y}Cl_y). The placeholder values are
            # unused: the title builder renders only the species, and the
            # per-file fraction legend is turned off.
            dopant_species = []
            for m in all_meta:
                for entry in re.split(r'\s+', (m.get('dopants') or '').strip()):
                    if '=' in entry:
                        sp = entry.split('=', 1)[0]
                        if sp not in dopant_species:
                            dopant_species.append(sp)
            dopants = " ".join(f"{sp}=0" for sp in dopant_species)
            E_val = float(list(unique_ef)[0]) if len(unique_ef) == 1 else None
            plot_title = build_raman_title(
                chem={"formula": formula, "dopants": dopants},
                E=E_val,
                gamma=gamma,
                temp=args.temp,
                raw_act=args.raw_act,
                show_legend=False,
            )
        else:
            title_line2_parts = []
            if len(unique_ef) == 1:
                title_line2_parts.append(f"E = {list(unique_ef)[0]} eV/Å")
            title_line2_parts.append(f"FWHM = {gamma:.2f} cm$^{{-1}}$")
            if not args.raw_act:
                title_line2_parts.append(f"T = {args.temp:g} K")
            else:
                title_line2_parts.append("S(ν)")
            plot_title = "Raman Spectra Comparison\n" + " | ".join(title_line2_parts)

    return plot_title, title_line


def compute_layout(args, waterfall_mode, n, freq_min, freq_max, full_min, full_max,
                   vis) -> Tuple[List[float], float, float, float]:
    """Compute waterfall baselines/stack extent and the figure size.

    Returns
    -------
    baselines : list of float
        One baseline offset per trace.
    stack_top : float
        Vertical extent of the stacked traces.
    fig_w, fig_h : float
        Figure size in inches (after any --figsize override).
    """
    # Waterfall baselines: --offset is the LOWER padding below each trace
    # baseline; the UPPER padding above the baseline is UPPER_OFFSET_RATIO x
    # offset, so --offset 0.5 gives 0.5 below and 1.0 above each baseline.
    if waterfall_mode:
        # Per-trace cell (baseline to next baseline): lower + upper padding.
        cell = args.offset * (1.0 + UPPER_OFFSET_RATIO)
        baselines = [args.offset + i * cell for i in range(n)]
        # Stack extent: the final trace's own peak (within the window) plus
        # one plain --offset of headroom above it (not ratio-multiplied).
        final_max = float(max(vis[-1].max(), 0.0)) if vis else 0.0
        stack_top = baselines[-1] + final_max + 2 * args.offset
    else:
        baselines = [0.0] * n
        stack_top = max(s.max() for s in vis) if vis else 1.0

    fig_w = max(4, 6 * (freq_max - freq_min) / (full_max - full_min))
    fig_h = max(ASPECT_RATIO * fig_w, args.offset * stack_top) if waterfall_mode else ASPECT_RATIO * fig_w

    # --figsize overrides the auto-computed figure size (1 value = square).
    if args.figsize is not None:
        if len(args.figsize) == 1:
            fig_w = fig_h = float(args.figsize[0])
        elif len(args.figsize) == 2:
            fig_w, fig_h = (float(v) for v in args.figsize)
        else:
            raise SystemExit("--figsize takes 1 (square) or 2 (WIDTH HEIGHT) values.")

    return baselines, stack_top, fig_w, fig_h


def draw_waterfall(ax, *, spectra, vis, all_freqs, all_weights, all_irreps,
                   trace_labels, in_window, x, baselines, freq_min, freq_max,
                   waterfall_mode, show_labels, y_label, grid, x_lines, y_lines,
                   n, stack_top, args) -> None:
    """Draw the spectra (traces, optional sticks, optional peak labels), the
    legend, axis labels, grid, and reference lines."""
    colors = pick_colors(n)

    for i, (spectrum, freqs, weights, irreps, label, color) in enumerate(
            zip(spectra, all_freqs, all_weights, all_irreps, trace_labels, colors)):

        baseline = baselines[i]

        # In non-waterfall mode the trace label goes into the legend box; in
        # waterfall mode it is drawn inline to the right of each trace.
        ax.plot(x[in_window], spectrum[in_window] + baseline, lw=1.6, color=color, zorder=4,
                label=label if not waterfall_mode else None)

        if waterfall_mode:
            # Trace label sits args.offset above this trace's intensity at
            # label_xfree within the selected frequency window.
            label_x = freq_max - args.label_xfree * (freq_max - freq_min)
            xw = x[in_window]
            v = vis[i]
            idx = int(np.argmin(np.abs(xw - label_x)))
            label_dy = float(v[idx]) + args.offset * (1.0 + 1.0 / UPPER_OFFSET_RATIO)
            ax.text(
                label_x,
                baseline + label_dy,
                f"{label}",
                color=color,
                fontsize=8,
                fontweight="bold",
                va="bottom",
                ha="left",
                zorder=5,
                # No background fill: a solid face (even a semi-transparent one)
                # lowers the contrast of the lighter trace colours that run
                # into it.
            )

        if args.sticks and freqs.size:
            # All sticks for this trace are drawn as ONE LineCollection (a
            # single artist / draw call) rather than one vlines() Line2D per
            # mode -- the per-mode artist overhead is the dominant cost for
            # large mode counts, and this is exactly how plot_raman.py renders
            # its stick spectrum. Sticks start at this trace's waterfall
            # baseline (baseline + stick height).
            wmax = weights.max()
            stick_scale = STICK_MAX_FRAC / wmax if wmax > 0 else 1.0
            f_arr = np.asarray(freqs, dtype=float)
            w_arr = np.asarray(weights, dtype=float)
            sel = (w_arr > 0) & (f_arr >= freq_min) & (f_arr <= freq_max)
            if np.any(sel):
                fs = f_arr[sel]
                tops = baseline + w_arr[sel] * stick_scale
                # Each stick is a segment (f, baseline) -> (f, top).
                segments = np.empty((fs.size, 2, 2))
                segments[:, 0, 0] = fs
                segments[:, 0, 1] = baseline
                segments[:, 1, 0] = fs
                segments[:, 1, 1] = tops
                ax.add_collection(LineCollection(
                    segments,  # type: ignore[reportArgumentType]
                    colors=color,
                    alpha=STICK_A,
                    linewidths=STICK_LW,
                    zorder=3,
                ))

        if show_labels:
            # Prominence-based peak selection with split-Lorentzian-shoulder
            # merging (see select_labeled_peaks); indices are into vis[i].
            top_peaks = select_labeled_peaks(
                vis[i], x[in_window],
                n_labels=args.n_labels,
                min_label_sep=args.min_label_sep,
                prominence_frac=args.prominence,
            )
            for pk in top_peaks:
                peak_freq = x[in_window][pk]
                label_text = f"{peak_freq:.1f}"
                ax.annotate(
                    label_text,
                    xy=(peak_freq, vis[i][pk] + baseline),
                    xytext=(0, 0), textcoords='offset points',
                    ha='center', va='bottom',
                    fontsize=8, color=color, linespacing=1.0)

    if not waterfall_mode and n > 1:
        ax.legend(loc="upper right", fontsize=8, framealpha=0.6)

    ax.set_xlim(freq_min, freq_max)
    if waterfall_mode:
        # Use the computed stack extent (incl. headroom above the final trace)
        # so the top offset is actually rendered; otherwise auto-fit.
        ax.set_ylim(0, stack_top)
    else:
        ax.set_ylim(bottom=0)
    ax.set_xlabel(r'Raman Shift (cm$^{-1}$)')
    ax.set_ylabel(y_label)

    # Grid visibility (default 'x' preserves the original x-grid-only look).
    if grid == "both":
        ax.xaxis.grid(True)
        ax.yaxis.grid(True)
    elif grid == "x":
        ax.xaxis.grid(True)
        ax.yaxis.grid(False)
    elif grid == "y":
        ax.xaxis.grid(False)
        ax.yaxis.grid(True)
    else:  # "none"
        ax.xaxis.grid(False)
        ax.yaxis.grid(False)

    # Optional vertical reference lines at user-selected x-axis (wavenumber) values.
    if x_lines:
        for xv in x_lines:
            ax.axvline(xv, color=UWM_GREY, lw=0.8, ls="--", alpha=0.8, zorder=2)

    # Optional horizontal reference lines at user-selected y-axis values.
    if y_lines:
        for yv in y_lines:
            ax.axhline(yv, color=UWM_GREY, lw=0.8, ls="--", alpha=0.8, zorder=2)


def main():
    args = parse_args()

    # Print the full reference (module docstring) and exit; kept separate from
    # -h so the standard help stays concise.
    if args.help_ref:
        print((__doc__ or "").strip())
        return
    ui = UI()
    t0 = time.monotonic()

    waterfall_mode = args.offset > 0
    if waterfall_mode and not args.norm and not args.norm_each:
        args.norm_each = True
        ui.note("auto: --norm-each applied because --offset > 0")

    show_labels = args.n_labels > 0 and waterfall_mode
    if args.n_labels > 0 and not waterfall_mode:
        ui.note("peak labels are shown only in --offset waterfall mode")

    # --re-norm only rescales against the displayed window; with the auto
    # window that window is the full range, so the flag is a no-op.
    custom_window = args.freq_max is not None or args.freq_min > 0
    if args.re_norm and not custom_window:
        ui.note("--re-norm is a no-op without a custom --freq-min/--freq-max "
               "window; the auto window already spans the full spectrum")

    files = resolve_input_files(args)

    mode_str = "Raw Activity S(nu)" if args.raw_act else f"Stokes Intensity (T={args.temp:g} K, {args.laser_wl:g} nm)"
    ui.banner("COMPARERAMAN", "multi-spectrum comparison  (RASCBEC suite)", [
        ("spectra", len(files)),
        ("mode", mode_str),
    ])
    ui.out("")
    for f in files:
        ui.step(Path(f).name)

    all_freqs, all_acts, all_irreps, all_meta = load_all(files)

    # Sort traces by base composition (then label) for directory-globbed
    # input; explicit file lists and custom --labels keep their given order.
    order = sort_order(all_meta, files, args)
    if order != list(range(len(files))):
        files = [files[i] for i in order]
        all_freqs = [all_freqs[i] for i in order]
        all_acts = [all_acts[i] for i in order]
        all_irreps = [all_irreps[i] for i in order]
        all_meta = [all_meta[i] for i in order]
        ui.note("sorted by base composition, then trace label")

    (spectra, x, in_window, full_min, full_max,
     freq_min, freq_max, all_weights) = build_all_spectra(all_freqs, all_acts, args)

    # --re-norm needs the displayed-window mask to compute the in-window
    # maximum, so normalisation runs before the masked views are carved out.
    spectra, y_label, norm_mode = norm_spectra(spectra, in_window, args)

    # Masked (zoomed) views drive the window-dependent quantities below.
    vis = [s[in_window] for s in spectra]

    trace_labels = build_trace_labels(all_meta, files, args)
    gamma = args.gamma * THZCM1
    plot_title, title_line = build_plot_title(all_meta, files, args, gamma)

    set_style(compact=True)
    n = len(files)
    baselines, stack_top, fig_w, fig_h = compute_layout(
        args, waterfall_mode, n, freq_min, freq_max, full_min, full_max, vis)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    draw_waterfall(
        ax,
        spectra=spectra, vis=vis, all_freqs=all_freqs, all_weights=all_weights,
        all_irreps=all_irreps, trace_labels=trace_labels, in_window=in_window,
        x=x, baselines=baselines, freq_min=freq_min, freq_max=freq_max,
        waterfall_mode=waterfall_mode, show_labels=show_labels, y_label=y_label,
        grid=args.grid, x_lines=args.x_line, y_lines=args.y_line, n=n,
        stack_top=stack_top, args=args,
    )

    # --title line1/line2 only affects the auto-generated title; a custom
    # --title is shown as-is, and --title "" still omits the title entirely.
    if plot_title is not None and args.title is None:
        plot_title = select_title_line(plot_title, title_line)
    ax.set_title(plot_title or "")

    fig.tight_layout()
    # Output format / resolution (same levers as plot_raman.py --vector/--dpi).
    # --vector (or an explicit --out ...svg) yields a resolution-independent
    # SVG; otherwise a PNG at --dpi (default rcParams savefig.dpi = 600).
    out_name = args.out or build_output_name(all_meta, norm_mode, args.raw_act)
    vector = args.vector or str(out_name).lower().endswith('.svg')
    out_path = Path(out_name)
    if vector and not str(out_name).lower().endswith('.svg'):
        out_path = out_path.with_suffix('.svg')
    save_kwargs: dict = {"bbox_inches": "tight"}
    if vector:
        save_kwargs["format"] = "svg"
    elif args.dpi:
        save_kwargs["dpi"] = int(args.dpi)
    fig.savefig(out_path, **save_kwargs)
    plt.close(fig)
    finish("COMPARERAMAN", f"{len(files)} spectra compared and saved",
           stream=ui.stream,
           rows=[("spectra", len(files)), ("output", out_path),
                 ("elapsed", fmt_secs(time.monotonic() - t0))])


if __name__ == '__main__':
    main()
