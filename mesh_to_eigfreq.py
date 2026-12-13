#!/usr/bin/env python3
# -*- coding: utf-8 -*-

r"""
mesh_to_eigfreq.py — convert a phonopy Gamma-point `mesh.yaml` into the flat
`freqs_phonopy.dat` / `eigvecs_phonopy.dat` pair that RASCBEC post-processing
expects. This is a self-contained reference for the script.

Author:
  Phani Ravi Teja Nunna

License: GNU GENERAL PUBLIC LICENSE (GPL)

This is the mesh.yaml analogue of qpoints_to_eigfreq.py (which reads
qpoints.yaml): same logic, same output shapes, different input filename.

================================================================================
1. WHAT IT DOES
================================================================================
Reads the Gamma point (phonon[0]) of phonopy's `mesh.yaml`, extracts the mode
frequencies and eigenvectors, drops the low-frequency (acoustic + imaginary)
modes, and writes the two RASCBEC input files. No command-line arguments —
edit the two settings below the import block to change behaviour:

    MESH_YAML   = 'mesh.yaml'    # input phonopy file
    FREQ_CUTOFF = 0.1            # THz — drop modes below this

    python mesh_to_eigfreq.py

================================================================================
2. INPUT / OUTPUT
================================================================================
Input  (read):
  mesh.yaml          phonopy Gamma-point phonon data (bands under phonon[0]).

Output (written):
  freqs_phonopy.dat    shape (N_modes,)     — one frequency per line, unit THz
  eigvecs_phonopy.dat  shape (3N x N_modes) — column s = eigenvector of mode s

RASCBEC reads eigvecs[:, s] as mode s, so the (N_modes x 3N) matrix is saved
TRANSPOSED to (3N x N_modes). Frequencies stay in THz (RASCBEC_phonopy.py
converts internally via THZCM1).

================================================================================
3. CONVENTIONS / NOTES
================================================================================
* Gamma point only: only phonon[0] (q = 0) is read; the imaginary component of
  the eigenvectors is discarded (≈ 0 at the Gamma point).
* Filtering: modes with frequency < FREQ_CUTOFF (THz) are removed, which drops
  the acoustic modes and any imaginary (negative/zero) frequencies.
* Sanity checks are printed (mode count, frequency range in THz and cm-1,
  eigenvector norms ≈ 1.0) and the written file shapes are re-read and asserted.
* The eigenvector ordering is [x1, y1, z1, x2, y2, z2, …, xN, yN, zN].
================================================================================
"""

import yaml
import numpy as np

from gen_nac import UI

# ── User settings ────────────────────────────────────────────────────────────
MESH_YAML    = 'mesh.yaml'
FREQ_CUTOFF  = 0.1   # THz — remove modes below this (acoustic + imaginary)
# ─────────────────────────────────────────────────────────────────────────────

with open(MESH_YAML, 'r') as f:
    data = yaml.safe_load(f)

natom  = data['natom']               # 125
nmodes = 3 * natom                   # 375
bands  = data['phonon'][0]['band']   # Gamma point = phonon[0]
assert len(bands) == nmodes, f"Expected {nmodes} bands, got {len(bands)}"

# ── Frequencies (THz) ────────────────────────────────────────────────────────
freqs_all = np.array([b['frequency'] for b in bands])   # shape (375,)

# ── Eigenvectors (raw, NOT mass-weighted) ────────────────────────────────────
# eigvecs_all[s, :] = mode s displacement vector, length 3N
# ordering: [x1, y1, z1, x2, y2, z2, ..., x_N, y_N, z_N]
eigvecs_all = np.zeros((nmodes, nmodes))
for s, band in enumerate(bands):
    idx = 0
    for atom_vecs in band['eigenvector']:   # natom entries
        for comp in atom_vecs:              # 3 components [real, imag]
            eigvecs_all[s, idx] = comp[0]   # real part (Gamma: imag ≈ 0)
            idx += 1

# ── Filter modes ─────────────────────────────────────────────────────────────
keep          = freqs_all >= FREQ_CUTOFF       # boolean mask
freqs_clean   = freqs_all[keep]                # shape (N_modes,)
eigvecs_clean = eigvecs_all[keep, :]           # shape (N_modes, 3N)

n_modes   = keep.sum()
n_removed = nmodes - n_modes
ui = UI()
ui.rule("mode filtering")
ui.kv("total modes", nmodes)
ui.kv("removed", f"{n_removed}  (freq < {FREQ_CUTOFF} THz)")
ui.kv("retained", n_modes)
ui.kv("freq range", f"{freqs_clean.min():.4f} - {freqs_clean.max():.4f} THz "
                    f"({freqs_clean.min()*33.356:.2f} - {freqs_clean.max()*33.356:.2f} cm\u207b\u00b9)")

# ── Norm check (rows of eigvecs_clean should be unit vectors) ────────────────
norms = np.sum(eigvecs_clean**2, axis=1)
ui.kv("eigvec norm", f"min={norms.min():.5f}  max={norms.max():.5f}  (should be ~1.0)")

# ── Write files ───────────────────────────────────────────────────────────────
# freqs : (N_modes,)  — straightforward
np.savetxt('freqs_phonopy.dat', freqs_clean, fmt='%.10f')

# eigvecs: RASCBEC reads eigvecs[:, s] as mode s  →  must be (3N × N_modes)
#          eigvecs_clean is (N_modes × 3N), so we TRANSPOSE before saving
eigvecs_out = eigvecs_clean.T                  # shape (3N, N_modes) = (375, N_modes)
np.savetxt('eigvecs_phonopy.dat', eigvecs_out, fmt='%.10f')

# ── Final shape verification ──────────────────────────────────────────────────
check_freqs  = np.loadtxt('freqs_phonopy.dat')
check_eigv   = np.loadtxt('eigvecs_phonopy.dat')

ui.rule("file shapes written")
ui.kv("freqs_phonopy.dat", f"{check_freqs.shape}  (expected ({n_modes},))")
ui.kv("eigvecs_phonopy.dat", f"{check_eigv.shape}  (expected ({natom*3}, {n_modes}))")

assert check_freqs.shape == (n_modes,),          "freqs shape mismatch!"
assert check_eigv.shape  == (natom*3, n_modes),  "eigvecs shape mismatch!"
assert check_eigv.shape[1] == len(check_freqs),  "cols of eigvecs != len(freqs)!"

ui.ok("all shape checks passed — ready for RASCBEC")
