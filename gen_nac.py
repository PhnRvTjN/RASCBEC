#!/usr/bin/env python3
# -*- coding: utf-8 -*-

r"""
gen_nac.py — scaffold the RASCBEC NAC multi-direction phonopy runs
(generate the directional phonopy projects and ``nac_directions.json``
manifest that ``RASCBEC_phonopy.py``'s NAC mode consumes).

Author:
  Phani Ravi Teja Nunna

License: GNU GENERAL PUBLIC LICENSE (GPL)

This is a self-contained reference for the script: where it runs and what it
produces, the quadrature model behind the direction set, every command-line
option with its default, the output conventions, and a ready-to-adapt
thesis/paper methodology snippet. Use ``--help-ref`` to reprint this
reference from the command line.

Dependencies: numpy, PyYAML, scipy (``scipy.integrate.lebedev_rule``), and
the ``phonopy`` executable on PATH.

================================================================================
1. WHAT IT DOES
================================================================================
Run from a directory named ``<NN>_<token>phon/<composition>`` (e.g.
``Project/04_phon/<composition>`` or ``Project/09_rephon/<composition>``).
The ``<token>`` (e.g. ``re``) is the stage family and is carried onto the
neighbouring stages: the ``BORN`` input is read from ``<NN-1>_<token>bec*``
(e.g. ``08_rebec`` for ``09_rephon``, ``03_bec`` for ``04_phon``) and the
output is written under ``<NN+1>_<token>rascbec*`` (e.g. ``10_rerascbec``
for ``09_rephon``, ``05_rascbec`` for ``04_phon``):

    <NN+1>_<token>rascbec*/
    ├── nac_directions.json        # manifest: directions, weights, provenance
    ├── dir01/
    │   ├── POSCAR FORCE_CONSTANTS BORN   # symlinks (no file duplication)
    │   ├── direction.conf        # phonopy config: NAC = .TRUE. + Q_DIRECTION
    │   ├── qpoints.yaml          # produced by phonopy (one Gamma point)
    │   └── phonopy.log
    ├── dir02/ ...
    └── dirNN/                    # NN = number of directions for the order

Each direction is one Lebedev-Laikov quadrature point on the unit sphere; the
phonopy ``Q_DIRECTION`` for a direction is the lattice-transform of its
Cartesian unit vector. Every run *rewrites* the target to hold exactly the
requested set of directions: it (re)writes the manifest, re-runs every
direction from scratch, and removes any stale ``dirNN`` folders left over
from a previous run with a different ``--lebedev-order`` (e.g. ``dir15`` ...
``dir26`` when switching from order 7 to order 5) — so the target always
matches the current inputs and settings, with nothing extra left behind.

This module is also the **single source of truth for the NAC quadrature**.
``RASCBEC_phonopy.py`` imports ``lebedev_points`` / ``lebedev_subset`` /
``ORDER_TO_POINT_COUNT`` / ``POINT_COUNT_TO_ORDER`` from here, so the weights
the generator writes into ``nac_directions.json`` and the weights the consumer
validates against are guaranteed identical (both come from
``scipy.integrate.lebedev_rule``) and can never drift apart.

================================================================================
2. QUICK START
================================================================================
    python gen_nac.py                           # order 7 (26 dirs), auto parallelism
    python gen_nac.py --lebedev-order 5         # order 5 (14 dirs)
    python gen_nac.py --lebedev-order 11        # order 11 (50 dirs)
    python gen_nac.py --jobs 8                  # cap parallelism at 8 workers
    python gen_nac.py --jobs 8 --threads 4      # 8 workers x 4 threads (<= cores)

    python gen_nac.py --help-ref                # print this full reference

Exit codes: 0 on success, non-zero on any user/configuration error.

================================================================================
3. PHYSICAL MODEL / METHODOLOGY
================================================================================
Why NAC matters: for non-centrosymmetric cells phonopy's non-analytical
correction (NAC) term is not a scalar but a tensor whose value at the Gamma
point depends on the q -> 0 direction. A single direction (the default
``NAC = .TRUE.`` along one axis) is an anisotropic slice of that limit; the
spherical average over directions is what makes the Gamma-point modes (and
hence the Raman/IR intensities) direction-independent. The average is a
weighted sum over directions,

    F  =  sum_i  w_i · F(dir_i) ,   with sum_i w_i = 1,

evaluated by the consumer from the per-direction eigensystems.

Direction selection — Lebedev-Laikov quadrature on the unit sphere. The node
set and weights are taken from ``scipy.integrate.lebedev_rule`` (Parrish
``getLebedevSphere``); nothing is hand-coded. Supported orders are odd
integers 3 .. 15 (the exact list and point counts are in
``ORDER_TO_POINT_COUNT``). Order 15 (86 dirs) is the cap: it keeps every
direction folder two-digit (``dir01`` ... ``dir86``); higher orders (17 ->
110 dirs, 19 -> 146 dirs, ...) would push the folder names to three digits,
and above order 15 the extra directions add little value for a weighted
spherical average.

    order 7 is the classic 26-point rule (axes + face diagonals + body
    diagonals), and the default.

Containment between orders is NOT contiguous: e.g. order 7 is a subset of
orders 11 and 13 (so a lower-order rule can be re-weighted from that data),
but NOT of orders 9 or 15. Order 13 has one negative weight (still a valid
quadrature, but the weighted average is then an extrapolation, not a convex
one).

Parallelism: the independent per-direction phonopy jobs run in parallel (a
process pool, ``--jobs``). Each job is an external ``phonopy`` process, so
the work is CPU-parallel regardless of the GIL. Because ``phonopy`` links a
threaded BLAS and by default spawns a thread per core, N parallel phonopy
processes would each grab every core and oversubscribe the machine (often
*slower* than a few well-threaded workers). The script therefore caps
threads-per-process so that ``workers * threads ~= core count`` (auto, or
set ``--threads`` explicitly).

================================================================================
4. COMMAND-LINE OPTIONS  (default in brackets)
================================================================================
  --poscar NAME        POSCAR to use as the structure. [POSCAR]
  --phonopy EXE        Phonopy executable to run per direction. [phonopy]
  --lebedev-order N    Lebedev-Laikov quadrature order (odd 3..15). [7]
                       Point counts: 3->6, 5->14, 7->26, 9->38, 11->50,
                       13->74, 15->86. Order 15 is the cap (keeps dirNN
                       two-digit).
  --jobs N             Number of parallel workers for the per-direction
                       phonopy runs. [auto = min(#directions, CPU count);
                       1 = sequential]
  --threads N          Cap on BLAS/OpenMP threads per phonopy process.
                       [auto = CPU count / workers, so workers x threads ~=
                       cores; 1 = single-threaded phonopy; 0 = uncapped]
  --help-ref           Print the full self-contained reference (the module
                       docstring) and exit. Not part of -h to keep it concise.

================================================================================
5. CONVENTIONS / NOTES
================================================================================
* Directory layout — see §1 for the ``<NN+1>_<token>rascbec*/`` tree.
  ``POSCAR``, ``FORCE_CONSTANTS`` and ``BORN`` inside each ``dirNN/`` are
  symlinks (no file duplication); ``qpoints.yaml`` and ``phonopy.log`` are
  produced by the phonopy run for that direction.

* Manifest — ``nac_directions.json`` records the directions (lattice-
  transformed ``Q_DIRECTION`` vectors), the quadrature weights, and their
  provenance (order, point count, scipy rule), so the consumer
  (``RASCBEC_phonopy.py`` NAC mode) validates against exactly the weights
  used at generation time.

* Order → direction-count table:

      order 3  ->  6 dirs : ±coordinate axes
      order 5  -> 14 dirs : axes + body diagonals
      order 7  -> 26 dirs : axes + face diagonals + body diagonals   [default]
      order 9  -> 38 dirs : axes + 24 in-plane intermediate dirs + body diagonals
      order 11 -> 50 dirs : the above refined with more in-plane / body-diagonal dirs
      order 13 -> 74 dirs : further refinement
      order 15 -> 86 dirs : the highest supported rule

* Rewrite semantics — every run rebuilds the target from scratch (see §1);
  switching to a lower order cleans up the extra ``dirNN`` folders left by a
  higher order, so the target always holds exactly the current directions.

* Single source of truth — the quadrature node set, weights, and the
  order↔point-count mapping live in this module and are imported by
  ``RASCBEC_phonopy.py``; generator and consumer can never disagree.

================================================================================
6. THESIS / PAPER METHODOLOGY SNIPPET (adaptable)
================================================================================
"The non-analytical long-range correction at the Gamma point was evaluated
along a set of N directions given by an order-7 Lebedev-Laikov quadrature
rule on the unit sphere (26 points; weights summing to unity, taken from
scipy.integrate.lebedev_rule), each direction being a phonopy run with
NAC = .TRUE. and the corresponding Q_DIRECTION. The direction-dependent
eigensystems were then combined by the weighted spherical average
F = Σ_i w_i F(dir_i), giving the direction-independent Gamma-point modes
used for the Raman and IR response."
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

# ===========================================================================
# Terminal UI -- SHARED by every RASCBEC script (gen_nac, RASCBEC_VASP,
# RASCBEC_phonopy, compare_raman, compare_raman_matrix, plot_raman, rotate,
# mesh_to_eigfreq, qpoints_to_eigfreq)
# ===========================================================================
# Small terminal toolkit in the spirit of the percore.py UI of the per*.py
# suite: rounded panels, status lines, ruled tables and a live progress bar.
# All scripts route their terminal output through these helpers so the
# look of the whole suite is consistent. Everything degrades to plain text
# when stdout is not a TTY (pipes/logs), when NO_COLOR is set, or when
# RASCBEC_ASCII=1 forces plain-ASCII glyphs (RASCBEC_UNICODE=1 forces glyphs
# even when redirected).
# ===========================================================================
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_GLYPH_U = {"tl": "\u256d", "tr": "\u256e", "bl": "\u2570", "br": "\u256f", "h": "\u2500", "v": "\u2502", "lt": "\u251c", "rt": "\u2524",
            "tt": "\u252c", "bt": "\u2534", "x": "\u253c", "ok": "\u2714", "warn": "\u25b2", "fail": "\u2716", "dot": "\u25cf",
            "arr": "\u203a", "star": "\u2605", "sep": "\u00b7", "ell": "\u2026", "track": "\u2591", "full": "\u2588",
            "part": " \u258f\u258e\u258d\u258c\u258b\u258a\u2589", "spin": "\u280b\u2819\u2839\u2838\u283c\u2834\u2826\u2827\u2807\u280f",
            "lq": "\u275d", "rq": "\u275e"}
_GLYPH_A = {"tl": "+", "tr": "+", "bl": "+", "br": "+", "h": "-", "v": "|", "lt": "+", "rt": "+", "tt": "+", "bt": "+", "x": "+",
            "ok": "[ok]", "warn": "[!]", "fail": "[x]", "dot": "*", "arr": ">", "star": "*", "sep": "|", "ell": "~", "track": "-",
            "full": "#", "part": " ", "spin": "|/-\\", "lq": '"', "rq": '"'}


class UI:
    """Rounded panels, status lines, tables and primitives for the progress bar.

    Colour needs a TTY and no NO_COLOR; box-drawing glyphs need a TTY with a
    UTF-8 stream (RASCBEC_ASCII=1 forces plain ASCII, RASCBEC_UNICODE=1 forces
    glyphs when redirected). Everything degrades to plain text in logs/pipes.
    """
    GOLD, CYAN, GREEN, RED, GREY, WHITE, VIOLET = 214, 45, 42, 203, 244, 255, 141

    def __init__(self, stream=None, width=None):
        import textwrap  # local import keeps module load light
        self._wrap = textwrap.wrap
        self.stream = stream or sys.stdout
        self.tty = bool(getattr(self.stream, "isatty", lambda: False)())
        enc = (getattr(self.stream, "encoding", None) or "").lower()
        want = self.tty or bool(os.environ.get("RASCBEC_UNICODE"))
        self.uni = want and "utf" in enc and not os.environ.get("RASCBEC_ASCII")
        self.color = self.tty and not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb"
        self.width = max(72, min(int(width or self._term_width()), 112))
        self.g = _GLYPH_U if self.uni else _GLYPH_A

    @staticmethod
    def _term_width():
        try:
            import shutil
            return shutil.get_terminal_size((100, 24)).columns
        except Exception:
            return 100

    # -- primitives ---------------------------------------------------------------------------
    def paint(self, text, color=None, bold=False, dim=False, italic=False):
        if not self.color:
            return str(text)
        codes = [c for c, on in (("1", bold), ("2", dim), ("3", italic)) if on] + ([f"38;5;{color}"] if color is not None else [])
        return f"\033[{';'.join(codes)}m{text}\033[0m" if codes else str(text)

    @staticmethod
    def vlen(s):
        return len(_ANSI_RE.sub("", s))

    def out(self, text=""):
        print(text, file=self.stream, flush=True)

    def fit(self, text, width):
        return text if len(text) <= width else text[:max(0, width - 1)] + self.g["ell"]

    # -- status lines -------------------------------------------------------------------------
    def step(self, msg, color=None):
        self.out(f"  {self.paint(self.g['dot'], color or self.CYAN)} {msg}")

    def ok(self, msg):
        self.out(f"  {self.paint(self.g['ok'], self.GREEN, bold=True)} {msg}")

    def warn(self, msg):
        self.out(f"  {self.paint(self.g['warn'], self.GOLD, bold=True)} {self.paint(msg, self.GOLD)}")

    def fail(self, msg):
        self.out(f"  {self.paint(self.g['fail'], self.RED, bold=True)} {self.paint(msg, self.RED)}")

    def note(self, text):
        for ln in self._wrap(text, self.width - 4) or [""]:
            self.out("  " + self.paint(ln, self.GREY, dim=True))

    def kv(self, key, value):
        """One labelled line in the banner's key/value style."""
        self.out("  " + self.paint(f"{key}: ", self.GREY) + str(value))

    def rule(self, title="", color=None):
        h, col = self.g["h"], color or self.CYAN
        if not title:
            self.out(self.paint(h * self.width, col, dim=True))
            return
        tail = h * max(0, self.width - len(title) - 4)
        self.out(self.paint(h * 2 + " ", col, dim=True) + self.paint(title, col, bold=True) + self.paint(" " + tail, col, dim=True))

    # -- boxes --------------------------------------------------------------------------------
    def box(self, rows, kind="info"):
        """Rounded panel. Row items: str, ('title', text, subtitle), ('kv', key, value),
        ('ok'|'warn'|'star'|'quote'|'dim', text), 'div'."""
        g = self.g
        bc = {"info": self.CYAN, "ok": self.GREEN, "warn": self.GOLD, "bad": self.RED}[kind]
        inner = self.width - 4
        kw = max([len(r[1]) for r in rows if isinstance(r, tuple) and r[0] == "kv"] or [0])
        edge = lambda s: self.paint(s, bc)
        lines = []

        def put(styled):
            lines.append(edge(g["v"]) + " " + styled + " " * max(0, inner - self.vlen(styled)) + " " + edge(g["v"]))

        for r in rows:
            if r == "div":
                lines.append(edge(g["lt"] + g["h"] * (self.width - 2) + g["rt"]))
                continue
            if isinstance(r, str):
                for ln in self._wrap(r, inner) or [""]:
                    put(ln)
            elif r[0] == "title":
                sub = f"  {g['sep']}  {r[2]}" if len(r) > 2 and r[2] else ""
                put(self.paint(r[1], self.GOLD, bold=True) + self.paint(self.fit(sub, inner - len(r[1])), self.GREY))
            elif r[0] == "kv":
                val = self.fit(str(r[2]), inner - kw - 2)
                put(self.paint(str(r[1]).ljust(kw), self.GREY) + "  " + val)
            else:
                sym, color, ital = {"ok": (g["ok"], self.GREEN, False), "warn": (g["warn"], self.GOLD, False),
                                    "star": (g["star"], self.GOLD, False), "quote": (g["lq"], self.VIOLET, True),
                                    "dim": (" ", self.GREY, False)}[r[0]]
                lead = len(sym) + 1
                for k, ln in enumerate(self._wrap(str(r[1]), inner - lead) or [""]):
                    put((self.paint(sym, color, bold=True) if k == 0 else " " * len(sym)) + " " +
                        self.paint(ln, color if r[0] in ("warn", "star", "quote") else None, italic=ital, dim=(r[0] == "dim")))
        self.out(edge(g["tl"] + g["h"] * (self.width - 2) + g["tr"]))
        for ln in lines:
            self.out(ln)
        self.out(edge(g["bl"] + g["h"] * (self.width - 2) + g["br"]))

    def banner(self, tool, subtitle, rows=()):
        self.box([("title", tool, subtitle), "div"] + [("kv", k, v) for k, v in rows])

    # -- tables -------------------------------------------------------------------------------
    def table(self, headers, rows, aligns=None):
        """Rounded table. A cell may be (text, style) with style in ok / warn / bad / dim."""
        g = self.g
        cell = lambda c: (str(c[0]), c[1]) if isinstance(c, tuple) else (str(c), None)
        data = [[cell(c) for c in r] for r in rows]
        n = len(headers)
        aligns = list(aligns or ["l"] * n)
        w = [max([len(h)] + [len(r[i][0]) for r in data]) for i, h in enumerate(headers)]
        budget = self.width - (3 * n + 1)
        while sum(w) > budget and max(w) > 8:
            w[w.index(max(w))] -= 1
        bc = self.CYAN
        edge = lambda s: self.paint(s, bc, dim=True)
        sep = lambda l, m, r: edge(l + m.join(g["h"] * (x + 2) for x in w) + r)
        sty = {"ok": (self.GREEN, False), "warn": (self.GOLD, False), "bad": (self.RED, False), "dim": (self.GREY, True), None: (None, False)}

        def fmt(text, i):
            t = self.fit(text, w[i])
            return t.rjust(w[i]) if aligns[i] == "r" else t.ljust(w[i])
        self.out(sep(g["tl"], g["tt"], g["tr"]))
        self.out(edge(g["v"]) + edge(g["v"]).join(" " + self.paint(fmt(h, i), self.GOLD, bold=True) + " " for i, h in enumerate(headers)) + edge(g["v"]))
        self.out(sep(g["lt"], g["x"], g["rt"]))
        for r in data:
            self.out(edge(g["v"]) + edge(g["v"]).join(" " + self.paint(fmt(t, i), sty[s][0], dim=sty[s][1]) + " " for i, (t, s) in enumerate(r)) + edge(g["v"]))
        self.out(sep(g["bl"], g["bt"], g["br"]))


def fmt_secs(t):
    """Human duration: 12.3s or 2m05s."""
    t = max(0.0, float(t))
    return f"{t:.1f}s" if t < 60 else f"{int(t // 60)}m{int(t % 60):02d}s"


class Bar:
    """Live progress bar with smooth eighth-block fill, spinner, percentage,
    rate and ETA. On a TTY it redraws in place and :meth:`log` prints lines
    above it; elsewhere (pipes/logs) it prints one summary line at the end."""

    def __init__(self, total, label="", ui=None, quiet=False):
        self.ui = ui or UI()
        self.total = max(1, int(total))
        self.done = 0
        self.label = label
        self.quiet = quiet
        self.t0 = time.monotonic()
        self.live = (not quiet) and self.ui.tty
        self.bw = max(16, min(36, self.ui.width - 62))
        self.note = ""
        if self.live:
            self._draw()

    def _line(self, final=False):
        ui, g = self.ui, self.ui.g
        frac = min(1.0, self.done / self.total)
        cells = self.bw * frac
        full = int(cells)
        if ui.uni:
            part = int((cells - full) * 8)
            filled = g["full"] * full + (g["part"][part] if (part and full < self.bw) else "")
        else:
            filled = g["full"] * int(round(cells))
        track = g["track"] * (self.bw - len(filled))
        dt = time.monotonic() - self.t0
        eta = (self.total - self.done) * dt / self.done if self.done else 0.0
        spin = g["ok"] if final else g["spin"][int(time.monotonic() * 12) % len(g["spin"])]
        col = ui.GREEN if final else ui.GOLD
        tail = f"{fmt_secs(dt)}" if final else f"{fmt_secs(dt)}  eta {fmt_secs(eta)}"
        return (f"  {ui.paint(spin, col, bold=True)} {ui.paint(self.label.ljust(9), ui.WHITE, bold=True)} "
                f"{ui.paint(filled, col)}{ui.paint(track, ui.GREY, dim=True)} {ui.paint(f'{100 * frac:5.1f}%', col, bold=True)}  "
                f"{self.done}/{self.total}  {ui.paint(tail, ui.GREY)}" + (f"  {ui.paint(self.note, ui.GREY, dim=True)}" if self.note else ""))

    def _draw(self, final=False):
        w = self.ui.stream
        w.write("\r\033[2K" + self._line(final))
        w.flush()

    def update(self, n=1, note=""):
        self.done += n
        self.note = note
        if self.live:
            self._draw()

    def tick(self, label=""):
        """Advance the count by one item, logging *label* above the bar."""
        if label:
            self.log(label)
        self.update(n=1)

    def log(self, msg):
        if self.quiet:
            return
        if self.live:
            self.ui.stream.write("\r\033[2K")
            self.ui.stream.flush()
            self.ui.out(msg)
            self._draw()
        else:
            self.ui.out(msg)

    def finish(self, note=""):
        if self.quiet:
            return
        self.done = self.total
        self.note = note
        if self.live:
            self._draw(final=True)
            self.ui.stream.write("\n")
            self.ui.stream.flush()
        elif self.label:
            self.ui.out(f"  {self.label}: {self.total}/{self.total} done in {fmt_secs(time.monotonic() - self.t0)}")
    close = finish


# ---------------------------------------------------------------------------
# Fortunes for the closing panel.
#
# Source is chosen by RASCBEC_FORTUNE_SOURCE (default "builtin"):
#   builtin   -- a curated, on-theme pool below (the default voice of the tool)
#   <path>    -- read fortunes from this file, one per line
#   system    -- shell out to the `fortune` CLI (optional dependency; if it is
#                missing this silently falls back to the builtin pool)
# RASCBEC_NO_FORTUNE=1 disables the fortune entirely.
#
# None of these are hard dependencies -- the tool runs fine without any of them.
# ---------------------------------------------------------------------------
_BUILTIN_FORTUNES = [
    "Every mode finds its frequency -- even the ones you did not expect.",
    "The acoustic modes are only soft because they have nothing to prove.",
    "Born effective charge: small, invisible, and holding the whole lattice together.",
    "A negative frequency is not an error; it is the lattice telling you it wants to lower its energy.",
    "Q-point zero, but the insight travels the full Brillouin zone.",
    "Converge to SCF, then to clarity.",
    "The Raman spectrum remembers what the phonon tried to hide.",
    "Every supercell is a promise to keep its boundary conditions.",
    "In the harmonic world, the future is just a Fourier transform away.",
    "Force constants bind; the lattice obeys -- but only after SCF.",
    "The dielectric is a tensor, but the physics is a single story.",
    "Perturb the field, and the lattice answers in modes you can read.",
]


def _builtin_fortune() -> str:
    """A random line from the curated on-theme pool."""
    import random
    return random.choice(_BUILTIN_FORTUNES)


def _fortune_file(source: str) -> Optional[str]:
    """Read a fortune from a user-supplied file (one per line), if present."""
    try:
        lines = [ln.strip() for ln in open(source, encoding="utf-8").read().splitlines()]
    except OSError:
        return None
    lines = [ln for ln in lines if ln]
    if not lines:
        return None
    import random
    return random.choice(lines)


def _system_fortune() -> Optional[str]:
    """A fortune from the optional `fortune` CLI, or None if it is absent/fails."""
    exe = shutil.which("fortune") or next((p for p in ("/usr/games/fortune",) if os.path.exists(p)), None)
    if not exe:
        return None
    try:
        res = subprocess.run([exe, "-s"], capture_output=True, text=True, timeout=3)
    except Exception:
        return None
    if res.returncode == 0 and res.stdout.strip():
        return res.stdout.strip()
    return None


def _fortune_text() -> Optional[str]:
    """The closing-panel fortune, chosen by RASCBEC_FORTUNE_SOURCE.

    Returns None only when the feature is disabled (RASCBEC_NO_FORTUNE=1).
    The per* suite mirrors this with PERCORE_FORTUNE_SOURCE / PERCORE_NO_FORTUNE."""
    if os.environ.get("RASCBEC_NO_FORTUNE"):
        return None
    source = (os.environ.get("RASCBEC_FORTUNE_SOURCE") or "builtin").strip().lower()
    if source == "system":
        return _system_fortune() or _builtin_fortune()
    if source != "builtin":
        # Treat as a file path; fall back to the builtin pool if it is unreadable.
        return _fortune_file(source) or _builtin_fortune()
    return _builtin_fortune()


def _pokemon_lines():
    """A random shiny pokemon sprite ``(title, [sprite lines])`` from the
    optional ``pokemon-colorscripts`` package, or None when it is absent,
    not a TTY, or fails. Used so a pokemon can 'say' the fortune in the
    closing panel. Set RASCBEC_NO_POKEMON=1 to disable it."""
    if os.environ.get("RASCBEC_NO_POKEMON"):
        return None
    exe = shutil.which("pokemon-colorscripts")
    if not exe:
        return None
    try:
        res = subprocess.run([exe, "-r", "-s"], capture_output=True, text=True, timeout=5)
    except Exception:
        return None
    if res.returncode != 0:
        return None
    out = res.stdout.splitlines()
    if len(out) < 2:
        return None
    return (out[0].strip(), [ln.rstrip() for ln in out[1:] if ln.strip()])


def finish(tool, headline, *, warnings=(), reward=None, stream=None, rows=(),
           fortune: bool = True):
    """Closing panel: status, headline, key outputs (``rows`` as (key, value)
    pairs) and either the run warnings (amber panel) or a reward line (green),
    plus a short fortune from the ``fortune`` package when available.

    ``tool`` and ``headline`` stay positional so any existing two-argument
    calls keep working; everything else is keyword-only. Set
    RASCBEC_NO_FORTUNE=1 to suppress the fortune line."""
    ui = UI(stream)
    kind = "warn" if warnings else "ok"
    items = [("title", f"{ui.g['warn'] if warnings else ui.g['ok']} {tool} complete", ""), "div", str(headline)]
    items += [("kv", k, v) for k, v in rows]
    if warnings:
        items += ["div"] + [("warn", w) for w in warnings]
    elif reward:
        items += ["div", ("star", reward)]
    text = _fortune_text() if fortune else None
    text = " ".join(text.split()) if text else None
    # Let a random shiny pokemon "say" the fortune when the tool is available
    # on a colour TTY; otherwise fall back to the fortune as a quote line in
    # the panel. The sprite is self-coloured ANSI block art, so it is printed
    # verbatim above the panel (not inside the box) to keep the full-width
    # glyphs from overflowing the panel width.
    poke = _pokemon_lines() if (text and ui.tty and ui.color) else None
    if poke:
        import textwrap
        for ln in poke[1]:
            ui.out(ln)
        ui.out(f"  {ui.paint(poke[0] + ' says:', ui.VIOLET, bold=True)}")
        assert text is not None
        for ln in textwrap.wrap(text, ui.width - 4) or [""]:
            ui.out("  " + ui.paint(ln, ui.VIOLET, italic=True))
        ui.out("")
        ui.box(items, kind=kind)
        return
    if text:
        items += ["div", ("quote", text)]
    ui.out("")
    ui.box(items, kind=kind)

#: Manifest schema version (bumped only if the manifest structure changes).
MANIFEST_SCHEMA = 1


# ===========================================================================
# NAC quadrature (Lebedev-Laikov rule) -- SHARED with RASCBEC_phonopy.py
# ===========================================================================
# Imported by RASCBEC_phonopy.py so the generator and the consumer can never
# disagree on the node set, the weights, or the order<->point-count mapping.

#: Default quadrature order (the classic 26-point rule).
DEFAULT_ORDER = 7

#: Supported quadrature orders (odd orders 3 .. 15 that
#: scipy.integrate.lebedev_rule accepts) and their complete-rule point counts.
#: Order 15 (86 dirs) is the cap so every direction folder stays two-digit
#: (dir01 .. dir86). Kept in one place so gen_nac.py and RASCBEC_phonopy.py
#: stay in lockstep.
ORDER_TO_POINT_COUNT = {
    3: 6, 5: 14, 7: 26, 9: 38, 11: 50, 13: 74, 15: 86,
}

#: Inverse of ORDER_TO_POINT_COUNT (point count -> order). Every point count is
#: unique, so this is unambiguous.
POINT_COUNT_TO_ORDER = {v: k for k, v in ORDER_TO_POINT_COUNT.items()}

#: The full supported-order list, for error messages / help text.
SUPPORTED_ORDERS = tuple(sorted(ORDER_TO_POINT_COUNT))


def _scipy_lebedev(order):
    """Fetch the raw (points, weights) node set from scipy for *order*.

    Raises
    ------
    ImportError   -- scipy is not installed.
    NotImplementedError -- the order is not available via scipy.
    """
    try:
        from scipy.integrate import lebedev_rule
    except ImportError as exc:
        raise ImportError(
            'scipy is required for the NAC quadrature '
            '(scipy.integrate.lebedev_rule). Install scipy.') from exc
    return lebedev_rule(int(order))


def lebedev_points(order=DEFAULT_ORDER):
    """Return (points, weights) for a Lebedev-Laikov quadrature of *order*.

    Parameters
    ----------
    order : int
        Any order in ``ORDER_TO_POINT_COUNT`` (odd integers 3 .. 15). 7 (the
        classic 26-point rule) is the default.

    Returns
    -------
    points   : ndarray, shape (3, m) -- unit direction vectors, all octants signed
    weights  : ndarray, shape (m,)   -- normalized to sum to 1 (spherical average)
    """
    if order not in ORDER_TO_POINT_COUNT:
        raise ValueError(
            f'Lebedev order {order!r} is not supported; supported orders are '
            f'{", ".join(map(str, SUPPORTED_ORDERS))} (point counts '
            f'{", ".join(str(ORDER_TO_POINT_COUNT[o]) for o in SUPPORTED_ORDERS)}).')
    x, w = _scipy_lebedev(order)
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    x = x / np.linalg.norm(x, axis=0, keepdims=True)
    w = w / w.sum()
    return x, w


def lebedev_subset(lo, hi):
    """True if every point of the order-*lo* rule lies in the order-*hi* rule.

    Lower-order Lebedev-Laikov rules are generally geometric subsets of higher
    ones, but NOT contiguously: e.g. order 7 (26 pts) IS a subset of orders 11
    and 13, but NOT of order 9 or 15, while orders 3 and 5 are subsets of
    almost all higher orders. Used to validate a lower-order selection whose
    order is below the data's own order.
    """
    lx, _ = lebedev_points(lo)
    hx, _ = lebedev_points(hi)
    return all(any(np.allclose(lx[:, i], hx[:, j], atol=1e-7) for j in range(hx.shape[1]))
               for i in range(lx.shape[1]))


# ===========================================================================
# NAC project scaffolding (generator)
# ===========================================================================
def digest(path):
    """Return the SHA-256 hex digest of *path*, read in 1 MiB blocks."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def _find_sibling_stage(project, nn, stem, prefix=''):
    """Find a sibling stage folder for stage number *nn* with the given
    *stem* (``'bec'`` or ``'rascbec'``), if any.

    The naming token is carried across stages: for a ``<NN>_<prefix>phon``
    working directory the neighbours are ``<NN-1>_<prefix>bec`` (e.g.
    ``08_rebec`` for ``09_rephon``) and ``<NN+1>_<prefix>rascbec``
    (``10_rerascbec``). The exact name ``<NN>_<prefix><stem>`` is preferred;
    a loose ``<NN>_*<stem>*`` glob is the fallback so variants like
    ``03_becout`` are still found. Only the zero-padded two-digit number is
    matched, so unrelated folders (``103_bec``, ``3_bec``) are never
    mistaken for stage 3. Returns the folder's Path, or None.
    """
    digits = f'{nn:02d}'
    exact = f'{digits}_{prefix}{stem}'
    for entry in sorted(project.iterdir()):
        if entry.is_dir() and entry.name == exact:
            return entry
    matches = sorted(
        e for e in project.glob(f'{digits}_*{stem}*')
        if e.is_dir())
    return matches[0] if matches else None


def resolve_project():
    """Validate the working directory and return the project layout.

    The script must be run from a directory named ``<NN>_<prefix>phon``
    -- a number, ``_``, an optional token, then a name containing
    ``phon`` (e.g. ``04_phon``, ``07_phonopy``, ``09_rephon``). The token
    before ``phon`` is the stage family and is carried onto the
    neighbouring stages:

    * BORN input   -- ``<NN-1>_<prefix>bec*``  (e.g. ``08_rebec`` for
                      ``09_rephon``, ``03_bec`` for ``04_phon``), or
                      ``BORN`` in the working directory itself;
    * output stage -- ``<NN+1>_<prefix>rascbec*`` (e.g. ``10_rerascbec``
                      for ``09_rephon``, ``05_rascbec`` for ``04_phon``);
                      an existing sibling is used when present, otherwise
                      the exact name is created.

    The composition folder name is the directory the script is run from.

    Returns
    -------
    source       : Path -- the ``<NN>_<prefix>phon/<composition>`` directory
                           (cwd).
    project      : Path -- the stage's parent (the project root).
    composition  : str  -- the composition folder name.
    target       : Path -- the output root (``Project/<NN+1>_<prefix>
                           rascbec*/<composition>``; created by the caller
                           if needed).
    nn           : int  -- the stage number parsed from the parent name.
    prefix       : str  -- the stage-family token (e.g. ``re``, or ``''``).
    """
    source = Path.cwd().resolve()
    parent_name = source.parent.name
    m = re.match(r'^(\d+)_([a-z]*?)phon', parent_name)
    if not m:
        raise SystemExit(
            f'Run from a <NN>_*phon/<composition> directory (e.g. '
            f'Project/04_phon/<composition> or Project/09_rephon/'
            f'<composition>); got {source}.')
    nn = int(m.group(1))
    prefix = m.group(2)
    project = source.parent.parent
    composition = source.name
    out_stage = _find_sibling_stage(project, nn + 1, 'rascbec', prefix)
    if out_stage is None:
        out_stage = project / f'{nn + 1:02d}_{prefix}rascbec'
    target = out_stage / composition
    return source, project, composition, target, nn, prefix


def read_structure(poscar):
    """Read a VASP POSCAR and return its structural metadata.

    Returns
    -------
    lattice         : ndarray (3, 3) -- lattice vectors (rows).
    nat             : int           -- number of atoms.
    symbols         : list[str]     -- species per atom, in POSCAR order.
    scaled_positions: ndarray (nat, 3) -- fractional coordinates.
    """
    from phonopy.interface.vasp import read_vasp
    cell = read_vasp(str(poscar))
    lattice = np.asarray(cell.cell, dtype=float)
    return (lattice, len(cell), list(cell.symbols),
            np.asarray(cell.scaled_positions, dtype=float))


def verify_target_consistency(target, lattice, nat, symbols, scaled):
    """If the target already holds a POSCAR, confirm it matches the new one.

    Guards against silently regenerating a project whose on-disk structure
    (cell, species order, or positions) differs from the input. Aborts with a
    clear message so the operator can reconcile first.
    """
    existing = target / 'POSCAR'
    if not existing.is_file():
        return
    from phonopy.interface.vasp import read_vasp
    other = read_vasp(str(existing))
    same_cell = np.allclose(np.asarray(other.cell), lattice, atol=1e-7, rtol=0)
    same_symbols = list(other.symbols) == list(symbols)
    delta = (np.asarray(other.scaled_positions) - scaled + 0.5) % 1 - 0.5
    same_pos = delta.shape == scaled.shape and np.allclose(delta, 0, atol=1e-7)
    if not (same_cell and same_symbols and same_pos):
        raise SystemExit(
            '<NN+1>_rascbec POSCAR differs in cell, species/order or positions; '
            'reconcile first before regenerating.')


def build_directions(order, lattice):
    """Return the list of NAC direction rows for *order* and *lattice*.

    Rows are ordered deterministically (by shell then coordinate) so that a
    re-run produces an identical manifest. Each row carries the data
    ``RASCBEC_phonopy.py`` reads back later.

    Returns
    -------
    rows : list[dict] with keys:
        directory   -- folder name, e.g. ``dir07``.
        yaml        -- path (relative to target) of the phonopy output YAML.
        cartesian   -- unit direction in the *lattice* (fractional) basis.
        q_direction -- the ``Q_DIRECTION`` vector to write to direction.conf
                       (lattice @ cartesian, rescaled so its largest
                       component has unit magnitude -- a direction, not a norm).
        weight      -- quadrature weight (sums to 1 across all rows).
    """
    points, weights = lebedev_points(order)   # points (3, m), weights (m,)
    inv_lattice_t = np.linalg.inv(lattice).T

    raw = []
    for i in range(points.shape[1]):
        cart = points[:, i]                      # unit vector in lattice basis
        q = lattice @ cart                       # Cartesian (crystal) direction
        q = q / max(abs(q))                      # rescale: phonopy wants a direction
        # Round-trip sanity check: q -> lattice basis must recover cart.
        back = q @ inv_lattice_t
        back = back / np.linalg.norm(back)
        if not np.allclose(back, cart, atol=1e-12):
            raise RuntimeError('Direction round-trip check failed (lattice inverse).')
        raw.append({
            'cartesian': cart,
            'q_direction': q,
            'weight': float(weights[i]),
            'nnz': int((np.abs(cart) > 1e-12).sum()),
        })

    # Deterministic ordering: fewer non-zero components first (axes, then
    # face-diagonal, then body-diagonal shells), then lexicographic on the
    # coordinate -- stable across runs and independent of scipy's ordering.
    raw.sort(key=lambda r: (r['nnz'],
                            tuple(round(float(c), 12) for c in r['cartesian'])))

    n_expected = ORDER_TO_POINT_COUNT[order]
    if len(raw) != n_expected:
        raise RuntimeError(
            f'Expected {n_expected} directions for order {order}, got {len(raw)}.')
    if not np.isclose(sum(r['weight'] for r in raw), 1.0):
        raise RuntimeError('Quadrature weights do not sum to 1.')

    out = []
    for idx, r in enumerate(raw, 1):
        name = f'dir{idx:02d}'
        out.append({
            'directory': name,
            'yaml': f'{name}/qpoints.yaml',
            'cartesian': r['cartesian'].tolist(),
            'q_direction': r['q_direction'].tolist(),
            'weight': r['weight'],
        })
    return out


def build_manifest(order, composition, nat, lattice, symbols, scaled,
                   inputs, rows):
    """Assemble the ``nac_directions.json`` manifest (single source of truth).

    The consumer (``RASCBEC_phonopy.py``) validates the manifest's structure,
    directions, weights and per-row ``q_direction``/``cartesian`` fields
    against the same shared quadrature rule, so the two must stay in lockstep.
    """
    return {
        'schema': MANIFEST_SCHEMA,
        'rule': f'Lebedev-Laikov order {order}, '
                f'{ORDER_TO_POINT_COUNT[order]} points, weights sum to 1',
        'composition': composition,
        'nat': nat,
        'lattice': lattice.tolist(),
        'symbols': list(symbols),
        'scaled_positions': scaled.tolist(),
        'input_sha256': {k: digest(v) for k, v in inputs.items()},
        'source_paths': {k: str(v) for k, v in inputs.items()},
        'directions': rows,
    }


def write_manifest(mpath, manifest):
    """Write the ``nac_directions.json`` manifest.

    A re-run simply overwrites any pre-existing manifest with the freshly
    built one, so the on-disk manifest always reflects the current inputs and
    settings.
    """
    mpath.write_text(json.dumps(manifest, indent=2) + '\n')


def prepare_direction(work, inputs, row):
    """Create one direction folder: input symlinks + ``direction.conf``.

    Symlinks are idempotent and refuse to clobber an existing non-symlink, so
    a re-run never destroys the real input files it links to.
    """
    work = Path(work)
    work.mkdir(exist_ok=True)
    for name, path in inputs.items():
        link = work / name
        if link.is_symlink() and link.resolve() == path.resolve():
            continue
        if link.exists() or link.is_symlink():
            raise RuntimeError(f'Refusing to overwrite {link}')
        link.symlink_to(path)
    q = ' '.join(f'{x:.17g}' for x in row['q_direction'])
    conf = ('DIM = 1 1 1\n'
            'PRIMITIVE_AXES = 1 0 0 0 1 0 0 0 1\n'
            'FORCE_CONSTANTS = READ\n'
            'QPOINTS = 0 0 0\n'
            'EIGENVECTORS = .TRUE.\n'
            'NAC = .TRUE.\n'
            f'Q_DIRECTION = {q}\n')
    (work / 'direction.conf').write_text(conf)


def _is_direction_folder(name):
    """True if *name* looks like a direction folder (``dir`` + digits), e.g. ``dir07``."""
    return name.startswith('dir') and len(name) > 3 and name[3:].isdigit()


def clean_stale_direction_dirs(target, keep):
    """Remove leftover ``dirNN`` folders whose name is not in *keep*.

    A re-run must leave exactly the current direction set behind (not merely
    overwrite the shared ones). This removes stale ``dirNN`` directories from a
    previous run with a different ``--lebedev-order`` -- e.g. ``dir15`` ...
    ``dir26`` left over after switching from order 7 (26) to order 5 (14) -- so
    the target always reflects the requested order.

    Only directories named ``dir<digits>`` that are not in *keep* are removed.
    ``shutil.rmtree`` unlinks the symlinks inside a folder without following
    them, so the shared POSCAR/FORCE_CONSTANTS/BORN targets are never touched,
    and any non-``dirNN`` entry is left alone. Returns the number removed.
    """
    target = Path(target)
    removed = 0
    if not target.is_dir():
        return 0
    for entry in sorted(target.iterdir()):
        if not _is_direction_folder(entry.name) or entry.name in keep:
            continue
        if entry.is_symlink() or not entry.is_dir():
            entry.unlink()
        else:
            shutil.rmtree(entry)
        removed += 1
    return removed


# ---------------------------------------------------------------------------
# Per-direction phonopy run (worker)
# ---------------------------------------------------------------------------
def _run_direction(payload):
    """Run phonopy for one direction and validate the result.

    Runs as a module-level function so it is picklable for a
    ``ProcessPoolExecutor`` (required for true CPU parallelism of the
    ``phonopy`` subprocess). Each call is independent -- it touches only its
    own ``work/`` directory -- so no cross-process coordination is needed.

    Parameters
    ----------
    payload : tuple
        (work: str, exe: str, nat: int, threads: int)
        ``threads`` caps the BLAS/OpenMP threads each phonopy process may use,
        so that ``workers * threads ~= core count`` (avoids CPU
        oversubscription, see :func:`run_directions`).

    Returns
    -------
    dict -- {'directory': str, 'ok': bool, 'error': str or None}
    """
    work, exe, nat, threads = payload
    work = Path(work)
    directory = work.name
    result = work / 'qpoints.yaml'
    if result.exists():
        result.unlink()

    # Cap this phonopy process's BLAS/OpenMP thread pool so N workers * T
    # threads stays within the machine's core count (each phonopy run would
    # otherwise spawn a thread per core and oversubscribe the box). threads=0
    # means "uncapped" -- leave the variables alone so phonopy uses its own
    # default (note: most BLAS treat "0" as 1 thread, so we must not set it).
    env = os.environ.copy()
    if threads:
        for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                    'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS',
                    'BLIS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
            env[var] = str(threads)

    log = work / 'phonopy.log'
    try:
        with log.open('w') as fh:
            proc = subprocess.run(
                [exe, '-c', 'POSCAR', 'direction.conf'],
                cwd=work, stdout=fh, stderr=subprocess.STDOUT, env=env)
    except Exception as exc:  # noqa: BLE001 -- report any spawn failure per-dir
        return {'directory': directory, 'ok': False, 'error': f'spawn failed: {exc}'}

    if proc.returncode != 0 or not result.is_file():
        return {'directory': directory, 'ok': False,
                'error': f'phonopy failed (returncode={proc.returncode}); see {log}'}

    try:
        data = yaml.safe_load(result.read_text())
    except Exception as exc:  # noqa: BLE001
        return {'directory': directory, 'ok': False,
                'error': f'failed to parse {result}: {exc}'}

    phonon = data.get('phonon', [])
    if len(phonon) != 1:
        return {'directory': directory, 'ok': False,
                'error': f'expected one Gamma point in {result}'}
    bands = phonon[0].get('band', [])
    if len(bands) != 3 * nat or any('eigenvector' not in b for b in bands):
        return {'directory': directory, 'ok': False,
                'error': f'missing modes/eigenvectors in {result}'}

    return {'directory': directory, 'ok': True, 'error': None}


def resolve_worker_count(requested, default):
    """Resolve a ``--jobs`` value to a positive worker count (1 = sequential)."""
    if requested is None:
        return max(1, default)
    if requested < 1:
        raise SystemExit('--jobs must be >= 1 (use --jobs 1 to force sequential).')
    return requested


def resolve_thread_count(requested, workers, cores):
    """Resolve a ``--threads`` value to a per-process BLAS thread cap.

    The cap keeps ``workers * threads`` within the machine's core count so the
    parallel phonopy processes do not oversubscribe the box. With a single
    worker the cap is the full core count (a lone process should use all of
    it). A value of ``0`` is allowed to mean "uncapped" (let phonopy decide).
    """
    if requested is None:
        return cores if workers == 1 else max(1, cores // workers)
    if requested < 0:
        raise SystemExit(
            '--threads must be >= 0 (0 = uncapped, 1 = single-threaded '
            'phonopy).')
    return requested


def fmt3(vec):
    """Format a 3-vector compactly for log lines, e.g. ``[ 0.000  1.000  0.000]``.

    Public so that ``RASCBEC_phonopy.py`` can reuse the identical formatting
    (see :class:`Progress`) and the two scripts' per-direction lines read alike.
    """
    return '[' + ' '.join(f'{x:8.5f}' for x in vec) + ']'


def _direction_label(directory, row):
    """One log line per direction: its folder, cartesian unit vector, the
    phonopy ``Q_DIRECTION``, and the quadrature weight.

    ``row`` is a manifest direction (keys ``cartesian``, ``q_direction``,
    ``weight``). If it is missing (shouldn't happen) a minimal line is used.
    """
    if not row:
        return f'{directory}'
    return (f'{directory}  cart={fmt3(row["cartesian"])} '
            f'q_dir={fmt3(row["q_direction"])}  w={row["weight"]:.6f}')


class Progress(Bar):
    """Backwards-compatible name for :class:`Bar`.

    ``RASCBEC_phonopy.py`` and friends were written against this class
    (``Progress(total)``, ``.tick(label)``, ``.finish()``); it now *is* the
    shared Bar, so every script renders the exact same bar. ``tick(label)``
    keeps logging the per-item line above the bar, as before. The old
    ``width`` argument is accepted for compatibility and ignored (Bar sizes
    itself from the terminal).
    """

    def __init__(self, total, width=None, **kwargs):
        super().__init__(total, **kwargs)


def run_directions(payloads, jobs, threads=None, info=None, ui=None):
    """Run the per-direction phonopy jobs, in parallel when beneficial.

    Prints the parallelism plan (worker count, per-process thread cap, total
    cores) so a run that is unexpectedly slow can be diagnosed at a glance,
    then streams each direction as it completes (folder, cartesian, phonopy
    ``Q_DIRECTION``, weight) behind a live progress bar. Returns a list of
    status dicts (one per payload, order preserved).

    Parameters
    ----------
    payloads : list[tuple]  -- (work, exe, nat) per direction to run.
    jobs     : int or None  -- ``--jobs`` worker count (None = auto).
    threads  : int or None  -- ``--threads`` per-process BLAS cap (None = auto).
    info     : dict         -- directory -> manifest direction row, for logging.
    ui       : UI or None   -- terminal UI (default: a new one on stdout).
    """
    if not payloads:
        return []
    ui = ui or UI()
    info = info or {}
    cores = max(1, mp.cpu_count())
    workers = min(len(payloads), resolve_worker_count(jobs, cores))
    tcap = resolve_thread_count(threads, workers, cores)
    mode = f'{workers} worker(s)' if workers > 1 else 'sequential'
    tshow = 'uncapped' if tcap == 0 else f'{tcap} thread(s)/worker'
    ui.kv('parallelism', f'{mode}, {tshow}, {cores} core(s) '
          f'(workers x threads = {workers} x {tcap or cores})')
    payloads = [(w, e, n, tcap) for (w, e, n) in payloads]
    progress = Progress(len(payloads), ui=ui)

    def _label(res):
        return _direction_label(res['directory'], info.get(res['directory']))

    if workers <= 1 or len(payloads) <= 1:
        results = []
        for p in payloads:
            results.append(_run_direction(p))
            progress.tick(_label(results[-1]))
        progress.finish()
        return results

    try:
        # 'fork' reuses the already-imported module in workers (no re-import of
        # numpy/phonopy); safe here because no threads are running at fork time.
        ctx = mp.get_context('fork')
    except ValueError:  # platforms without fork
        ctx = None
    results: list[dict | None] = [None] * len(payloads)
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        fut_to_idx = {pool.submit(_run_direction, p): i
                      for i, p in enumerate(payloads)}
        for fut in as_completed(fut_to_idx):
            i = fut_to_idx[fut]
            directory = Path(payloads[i][0]).name
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001 -- keep the run going
                res = {'directory': directory, 'ok': False,
                       'error': f'worker raised: {exc!r}'}
            results[i] = res
            progress.tick(_label(res))
    progress.finish()
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _valid_order(order):
    """Validate an order and return it; raise a helpful error if unsupported."""
    if order not in ORDER_TO_POINT_COUNT:
        raise SystemExit(
            f'--lebedev-order {order!r} is not supported; supported orders are '
            f'{", ".join(map(str, SUPPORTED_ORDERS))} '
            f'({ORDER_TO_POINT_COUNT[min(SUPPORTED_ORDERS)]}..'
            f'{ORDER_TO_POINT_COUNT[max(SUPPORTED_ORDERS)]} directions).')
    return order


def parse_args(argv=None):
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(
        description='Generate NAC multi-direction scaffolding for RASCBEC.',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--poscar', default='POSCAR',
                   help='POSCAR to use as the structure (default: POSCAR).')
    p.add_argument('--phonopy', default='phonopy',
                   help='Phonopy executable to run per direction (default: phonopy).')
    p.add_argument('--lebedev-order', dest='lebedev_order', type=int,
                   default=DEFAULT_ORDER,
                   help=f'Lebedev-Laikov quadrature order (default: {DEFAULT_ORDER}). '
                        f'Supported orders (odd 3..15) with point counts: '
                        f'3->6, 5->14, 7->26, 9->38, 11->50, 13->74, 15->86. '
                        f'Order 15 is the cap (keeps dirNN two-digit).')
    p.add_argument('--jobs', type=int, default=None,
                   help='Number of parallel workers for the per-direction phonopy '
                        'runs. Default: auto (min(#directions, CPU count)); use '
                        '--jobs 1 to force sequential.')
    p.add_argument('--threads', type=int, default=None,
                   help='Cap on BLAS/OpenMP threads per phonopy process. Default: '
                        'auto = CPU count / workers (so workers x threads ~= cores); '
                        'use --threads 1 to force single-threaded phonopy, or '
                        '--threads 0 to leave it uncapped (phonopy default).')
    p.add_argument('--help-ref', action='store_true',
                   help='Print the full self-contained reference (the module '
                        'docstring) and exit. Not part of -h to keep it concise.')
    return p.parse_args(argv)


def main(argv=None):
    """Entry point: scaffold (and optionally run) the NAC direction projects."""
    args = parse_args(argv)
    if args.help_ref:
        print((__doc__ or "").strip())
        return
    order = _valid_order(args.lebedev_order)
    ui = UI()

    source, project, composition, target, nn, prefix = resolve_project()
    born = source / 'BORN'
    if not born.is_file() and nn >= 1:
        # Fall back to the previous stage: <NN-1>_<prefix>bec*/<composition>/BORN.
        prev_stage = _find_sibling_stage(project, nn - 1, 'bec', prefix)
        if prev_stage is not None:
            prev_born = prev_stage / composition / 'BORN'
            if prev_born.is_file():
                born = prev_born
    if not born.is_file():
        hint = f'{source / "BORN"}'
        if nn >= 1:
            prev_stage = _find_sibling_stage(project, nn - 1, 'bec', prefix)
            hint += (f' or {prev_stage / composition / "BORN"}'
                     if prev_stage is not None
                     else (f' or {project / f"{nn - 1:02d}_{prefix}bec" / composition / "BORN"}'))
        raise SystemExit(f'Missing BORN: look in {hint}')
    inputs = {
        'POSCAR': Path(args.poscar).resolve(),
        'FORCE_CONSTANTS': source / 'FORCE_CONSTANTS',
        'BORN': born,
    }
    for name, path in inputs.items():
        if not path.is_file():
            raise SystemExit(f'Missing {name}: {path}')

    exe = shutil.which(args.phonopy)
    if not exe:
        raise SystemExit(f'Phonopy executable "{args.phonopy}" not found on PATH.')

    lattice, nat, symbols, scaled = read_structure(inputs['POSCAR'])
    if abs(np.linalg.det(lattice)) < 1e-10:
        raise SystemExit('Singular lattice.')

    target.mkdir(parents=True, exist_ok=True)
    verify_target_consistency(target, lattice, nat, symbols, scaled)

    rows = build_directions(order, lattice)
    manifest = build_manifest(order, composition, nat, lattice, symbols, scaled,
                              inputs, rows)
    mpath = target / 'nac_directions.json'
    keep = {r['directory'] for r in manifest['directions']}

    ui.banner('GEN_NAC', 'NAC multi-direction scaffolder  (RASCBEC suite)', [
        ('sample', f'{composition}  ({nat} atoms)'),
        ('target', target),
        ('quadrature', f'Lebedev order {order}  {ui.g["sep"]}  {len(keep)} directions'),
        ('BORN', born),
        ('phonopy', exe),
    ])

    # 0) Rewrite: drop stale dirNN folders left over from a previous run with a
    #    different order so the target holds exactly the current directions.
    removed = clean_stale_direction_dirs(target, keep)
    if removed:
        ui.warn(f'removed {removed} stale direction folder(s) '
                f'(now {len(keep)} directions, Lebedev order {order})')

    write_manifest(mpath, manifest)
    ui.ok(f'scaffolding {len(keep)} direction folder(s) in {target.name}/')

    # 1) Prepare every direction folder (symlinks + direction.conf).
    for row in manifest['directions']:
        prepare_direction(target / row['directory'], inputs, row)

    # 2) Run the phonopy job for every direction, from scratch.
    #    Re-runs are idempotent: each direction regenerates its qpoints.yaml,
    #    so the outputs always reflect the current inputs and settings.
    ui.out('')
    ui.rule('running phonopy per direction')
    info = {r['directory']: r for r in manifest['directions']}
    payloads = [(str(target / r['directory']), exe, nat)
                for r in manifest['directions']]
    t0 = time.monotonic()
    results = run_directions(payloads, args.jobs, threads=args.threads, info=info, ui=ui)
    dt = time.monotonic() - t0

    # 3) Report.
    #    A worker result can be None if the future never produced a dict;
    #    treat those as failures so we never index into None.
    failed = [r for r in results if r is None or not r['ok']]
    for r in failed:
        label = r['directory'] if r else 'unknown'
        err = r['error'] if r else 'no result returned by worker'
        ui.fail(f'{label}: {err}')
    if failed:
        finish('GEN_NAC', f'{len(failed)} of {len(results)} direction(s) failed',
               stream=ui.stream,
               rows=[('manifest', mpath), ('elapsed', fmt_secs(dt))],
               warnings=[f'{len(failed)} direction(s) failed; see messages above.'])
        raise SystemExit(1)

    finish('GEN_NAC',
           f'All {len(manifest["directions"])} directional eigensystems completed '
           f'(Lebedev order {order}) in {fmt_secs(dt)}',
           stream=ui.stream,
           rows=[('manifest', mpath), ('sample', composition), ('directions', len(results))],
           reward='nac_directions.json is ready for RASCBEC_phonopy.py')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
