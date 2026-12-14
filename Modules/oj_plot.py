"""oj_plot - OpenJij module 5: figures of setups and results, publication quality.

  set_style / figure / save_figure  style contexts ('paper', 'notebook', 'talk'), journal widths,
                               vector/raster export (fonts embedded as Type 42)
  plot_atoms                   geometry with bonds, element colours or a per-atom quantity
  plot_setup / plot_vertices   device, electrodes, vertex regions (and their LP support shell),
                               exchange field per atom
  plot_exchange_kernel         Im[p w K(z)] on the contour (where J comes from)
  plot_orbital_contributions   J by pairs of orbital classes or orbital types (bars or matrix)
  plot_atomic_contributions    map of the per-atom contributions (J_i, J_j or their average)
  plot_atom_pairs              atom-pair exchange J_ab (exact with vertex_projection='lp')
  plot_dos                     DOS of the reference (run_exchange(..., dos_energies=...)), device
                               frame, with the electrode E_F, the contour end mu and the own E_F
  plot_device_fermi_level      DOS of the reference against the levels of the DFT file(s): where
                               the contour ends and which levels it fills
  plot_frozen_energy           frozen-potential energy curve E(phi) and its harmonics
  plot_J_vs_distance           J against distance for several runs / references
  plot_lambda_scan             J(lambda)/lambda^2 of run_exchange(method='lambda_scan'): where the
                               weak-field (second-order) expansion holds
All plot functions take an ExchangeRun / ReferenceRuns or a results folder (the geometry plots
also a Device / DysonSystem) and title=None/False/str. Return convention: the figure first.
One-panel plots accept ax=... (draw into an existing axes, multi-panel figures) and return
(fig, ax), or (fig, data) when they compute something worth keeping (plot_dos: curves,
plot_orbital_contributions: values, plot_device_fermi_level: curves and levels; plot_atom_pairs:
(fig, ax, pairs)). Plots with several panels of their own (plot_exchange_kernel,
plot_atomic_contributions) return fig; plot_vertices returns a list with one figure per
region, or one figure with combined=True.

Style (8 Dec 2026). Every function draws inside the current style context, without touching
the global matplotlib settings (set_style(..., apply=True) does that on request):
  'paper'     base / legend / tick font 9 / 8 / 7 pt, no titles: final size at a journal width
              (figure(width='single') 3.5 in, 'onehalf' 5.5 in, 'double' 7.2 in)
  'notebook'  (default) 11 / 10 / 9 pt, titles
  'talk'      20 / 18 / 16 pt
Open frame (left and bottom spines), outward ticks, frameless legends below the plot, colour-blind
safe colours (Okabe-Ito; region i vermillion, region j blue, electrodes green; spin up vermillion,
spin down blue), signed quantities on a diverging map centred on zero with symmetric limits,
atoms as discs in data units with their bonds (also across the cell boundary).
"""
from __future__ import annotations
import functools
import importlib
import os
import re
from pathlib import Path
from typing import Optional, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import sisl
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

from scipy import sparse

import oj_device as ojd
from oj_exchange import ExchangeRun, load_results

__all__ = ['PALETTE', 'REGION_COLORS', 'ELECTRODE_COLOR', 'WIDTH', 'atomic_contributions_table',
           'draw_anchors', 'draw_electrodes', 'draw_regions', 'draw_support', 'figure',
           'optional_import', 'plot_all', 'plot_atom_pairs', 'plot_atomic_contributions',
           'plot_atoms', 'plot_contour', 'plot_device_fermi_level', 'plot_dos',
           'plot_exchange_kernel', 'plot_frozen_energy', 'plot_J_vs_distance', 'plot_lambda_scan',
           'plot_orbital_contributions', 'plot_pz_bands', 'plot_setup', 'plot_vertices',
           'region_atoms', 'save_figure', 'set_style', 'style_context']


# ============================================================================
# Style
# ============================================================================
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000")
REGION_COLORS = ("#D55E00", "#0072B2")        # vertex region of defect i / defect j
SPIN_COLORS = {"up": "#D55E00", "0": "#D55E00", "dn": "#0072B2", "down": "#0072B2", "1": "#0072B2",
               "nm": "0.15"}
ELECTRODE_COLOR = "#009E73"
SUPPORT_ALPHA = 0.55                          # LP support shell (dashed rings)
WIDTH = {"single": 3.5, "onehalf": 5.5, "double": 7.2}   # inches (89 / 140 / 183 mm)
_SIZES = {"paper": (9, 8, 7), "notebook": (11, 10, 9), "talk": (20, 18, 16)}
_STATE = {"context": "notebook", "titles": True, "font": None, "usetex": False}
# Element colours (light, so a region ring or a value colour stays visible) and sizes relative
# to a carbon atom
ELEMENT_COLORS = {1: "#FFFFFF", 5: "#F4A6B8", 6: "#B8B8B8", 7: "#7FA7E0", 8: "#E68A8A",
                  16: "#E8D36B"}
ELEMENT_SCALE = {1: 0.55, 5: 1.1, 6: 1.0, 7: 1.05, 8: 1.05}


def _rc() -> dict:
    base, mid, small = _SIZES[_STATE["context"]]
    rc = {"font.size": base, "axes.labelsize": base, "axes.titlesize": base,
          "legend.fontsize": mid, "legend.title_fontsize": mid,
          "xtick.labelsize": small, "ytick.labelsize": small,
          "axes.spines.top": False, "axes.spines.right": False,
          "xtick.direction": "out", "ytick.direction": "out",
          "xtick.major.size": 3.0, "ytick.major.size": 3.0,
          "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
          "xtick.major.width": 0.8, "ytick.major.width": 0.8,
          "axes.linewidth": 0.8, "lines.linewidth": 0.8, "lines.markersize": 4.5,
          "legend.frameon": False, "legend.handlelength": 1.6,
          "axes.titlelocation": "left", "axes.titleweight": "normal",
          "axes.prop_cycle": mpl.cycler(color=PALETTE),
          "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
          "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
          "mathtext.fontset": "dejavusans", "image.cmap": "viridis"}
    if _STATE["context"] == "talk":
        rc.update({"axes.linewidth": 1.2, "lines.linewidth": 2.2, "lines.markersize": 7})
    if _STATE["font"]:
        rc["font.family"] = _STATE["font"]
    if _STATE["usetex"]:
        rc["text.usetex"] = True
    return rc


def set_style(context: str = "notebook", font: Optional[str] = None, usetex: bool = False,
              titles: Optional[bool] = None, apply: bool = False) -> dict:
    """Choose the style of every OpenJij figure.

    context : 'paper' (9/8/7 pt, no titles; draw at the journal width with figure(width=...)),
              'notebook' (default, 11/10/9 pt, titles) or 'talk' (20/18/16 pt)
    font    : font family (e.g. 'Arial', 'Helvetica', 'serif'); None keeps matplotlib's
    usetex  : LaTeX text rendering (needs a LaTeX installation)
    titles  : panel titles on/off (default: off for 'paper', on otherwise)
    apply   : also update the global matplotlib rcParams (other figures of the session)
    Returns the rc dictionary."""
    if context not in _SIZES:
        raise ValueError(f"context must be one of {tuple(_SIZES)}")
    _STATE.update(context=context, font=font, usetex=bool(usetex),
                  titles=(context != "paper") if titles is None else bool(titles))
    rc = _rc()
    if apply:
        mpl.rcParams.update(rc)
    return rc


def style_context():
    """Context manager with the OpenJij style (for figures drawn by hand next to ours)."""
    return plt.rc_context(_rc())


def _styled(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with plt.rc_context(_rc()):
            return fn(*args, **kwargs)
    return wrapper


def _width(width) -> float:
    if width is None:
        return WIDTH["single"] if _STATE["context"] == "paper" else 6.0
    return WIDTH[width] if isinstance(width, str) else float(width)


@_styled
def figure(width="single", height: Optional[float] = None, aspect: float = 0.72,
           nrows: int = 1, ncols: int = 1, **kwargs):
    """(fig, axes) at a journal width ('single' 3.5 in, 'onehalf' 5.5 in, 'double' 7.2 in or
    inches), height = aspect * width unless given; kwargs go to plt.subplots."""
    w = _width(width)
    kwargs.setdefault("constrained_layout", True)
    return plt.subplots(nrows, ncols, figsize=(w, height if height is not None else aspect * w),
                        **kwargs)


def save_figure(fig, path, formats: Optional[Sequence[str]] = None, dpi: int = 400, **kwargs):
    """Save a figure for publication: tight bounding box, fonts embedded (Type 42), `dpi` for
    raster images. path with a suffix ('fig.pdf') or formats=('pdf', 'png'). Returns the paths."""
    path = Path(path)
    fmts = list(formats) if formats else [path.suffix.lstrip(".") or "pdf"]
    out = []
    with plt.rc_context(_rc()):
        for f in fmts:
            p = path.with_suffix("." + f)
            p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(p, dpi=dpi, bbox_inches="tight", pad_inches=0.03, **kwargs)
            out.append(p)
    return out


def _new_ax(ax, width=None, aspect: float = 0.72, height=None):
    if ax is not None:
        return ax.figure, ax
    w = _width(width)
    fig, ax = plt.subplots(figsize=(w, height if height is not None else aspect * w),
                           constrained_layout=True)
    return fig, ax


def _title(ax, auto: str, title=None) -> None:
    """title None: the automatic title when the style shows titles; False: none; str: it."""
    if title is False:
        return
    if isinstance(title, str):
        ax.set_title(title)
    elif _STATE["titles"] and auto:
        ax.set_title(auto)


def _nice(x: float) -> float:
    """Smallest of 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8 x 10^k that is >= x."""
    if not np.isfinite(x) or x <= 0:
        return 1.0
    e = np.floor(np.log10(x))
    for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if m * 10 ** e >= x * (1 - 1e-9):
            return float(m * 10 ** e)
    return float(10 ** (e + 1))


def _symmetric_norm(values, vabs=None) -> TwoSlopeNorm:
    """Diverging norm centred on zero with symmetric, rounded limits (or +/- vabs)."""
    v = np.asarray(values, dtype=float)
    lim = float(vabs) if vabs is not None else _nice(float(np.nanmax(np.abs(v))) if v.size else 1.0)
    lim = lim if lim > 0 else 1.0
    return TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)


def _colorbar(fig, ax, mappable, label: str, centred: bool = True,
              horizontal: bool = False):
    orientation = "horizontal" if horizontal else "vertical"
    cb = fig.colorbar(mappable, ax=ax, orientation=orientation, shrink=0.9,
                      pad=0.06 if horizontal else 0.035, aspect=24)
    cb.ax.tick_params(length=2.5, pad=2)
    cb.set_label(label)
    cb.outline.set_linewidth(0.6)
    if centred:
        lo, hi = mappable.norm.vmin, mappable.norm.vmax
        cb.set_ticks([lo, lo / 2, 0.0, hi / 2, hi])
        cb.formatter = mpl.ticker.FormatStrFormatter("%g")
        cb.update_ticks()
    return cb


def optional_import(module: str, purpose: str = "this plot"):
    """Import an optional plotting library, with a clear message if it is missing."""
    try:
        return importlib.import_module(module)
    except ImportError as err:
        raise ImportError(f"{purpose} needs the optional package '{module}' "
                          f"(pip install {module.split('.')[0]})") from err


def _dir(run_or_dir) -> Path:
    return run_or_dir.results_dir if isinstance(run_or_dir, ExchangeRun) else Path(run_or_dir)


# ============================================================================
# What the geometry plots need, from a run, a Device or a DysonSystem
# ============================================================================
def _view(src, method=None):
    """Geometry, vertices (on their supports), regions, anchors and electrodes of a source.

    src: an ExchangeRun, a built Device / DysonSystem, or a builder after build() (its last
    build is shown). method: for a Device / DysonSystem, the method whose vertices are shown
    (default: the one it was built for; a DysonSystem follows info['vertices'])."""
    from types import SimpleNamespace
    from oj_device import canonical_method
    if isinstance(src, ExchangeRun):
        obj, cfg = src.obj, src.config
        Ds, orbs = src.vertices()
        regions = src.regions()
        meth, builder = src.method, cfg["builder"]
        region = cfg.get("region", "")
        if region == "disjoint":
            region += " (" + (cfg.get("region_assign") or
                              ("nearest" if builder == "DFTDevice" else "dominant")) + ")"
        vertex = ojd.check_vertex(cfg.get("vertex_projection") or cfg.get("vertex") or "block")
    else:
        # a builder (DFTDevice, SuperpositionDyson) after build(): its last build
        obj = src._last_build() if hasattr(src, "_last_build") else src
        info = getattr(obj, "info", {})
        if obj.__class__.__name__ == "DysonSystem":
            meth = canonical_method(method) if method else "liechtenstein_sup"
            total = info.get("vertices", "region") == "region"
            Ds = list(obj.vertex_total if total else obj.vertex_own)
            orbs = list(obj.orbs)
            regions = [obj.R[l] for l in obj.regions]
            builder = "SuperpositionDyson"
        else:
            meth = canonical_method(method) if method else info.get("built_method", obj.methods[0])
            Ds, orbs = obj.vertices(meth) if method else (obj.Deltas, obj.orbs)
            recs = getattr(obj, "vertex_data", {}).get(meth)
            regions = ([r["region"] for r in recs] if recs else
                       list(obj.regions) if len(getattr(obj, "regions", [])) else list(orbs))
            builder = obj.kind
        region = info.get("region_text", "")
        vertex = ojd.check_vertex(info.get("vertex", "block"))
    return SimpleNamespace(obj=obj, H=obj.H, g=obj.H.geometry, Ds=Ds, orbs=orbs,
                           regions=regions, method=meth, builder=builder, region=region,
                           vertex=vertex, anchors=list(obj.anchors), left=obj.left_orbs,
                           right=obj.right_orbs, info=getattr(obj, "info", {}),
                           distance=obj.anchor_distance)


def region_atoms(src, method=None):
    """Device atoms of the two vertex regions (static part + folded carbons)."""
    v = src if hasattr(src, "Ds") else _view(src, method)
    return [np.unique(v.g.o2a(np.asarray(o, dtype=int))) for o in v.regions]


def _support_shell(v):
    """Atoms of each LP support that are not in its region (bonds crossing the surface)."""
    out = []
    for o, r in zip(v.orbs, v.regions):
        a_s = np.unique(v.g.o2a(np.asarray(o, dtype=int)))
        a_r = np.unique(v.g.o2a(np.asarray(r, dtype=int)))
        out.append(np.setdiff1d(a_s, a_r))
    return out


# ============================================================================
# Geometry primitives
# ============================================================================
def _bonds(xyz, Z, cut: float = 1.77, hydrogen_cut: float = 1.25):
    """Bonded atom pairs (heavy-heavy within cut, X-H within hydrogen_cut)."""
    from scipy.spatial import cKDTree
    pairs = np.array(sorted(cKDTree(xyz).query_pairs(cut)), dtype=int).reshape(-1, 2)
    if not len(pairs):
        return pairs
    d = np.linalg.norm(xyz[pairs[:, 0]] - xyz[pairs[:, 1]], axis=1)
    h = (Z[pairs[:, 0]] == 1) | (Z[pairs[:, 1]] == 1)
    return pairs[~h | (d < hydrogen_cut)]


def _bond_segments(geometry, cut: float = 1.77, hydrogen_cut: float = 1.25,
                   periodic: bool = True) -> np.ndarray:
    """(n, 2, 2) in-plane segments of the bonds of a geometry. periodic=True adds the bonds that
    cross the cell boundary along an in-plane lattice vector, drawn from the atom to the image
    of its partner (a stub at each edge)."""
    from scipy.spatial import cKDTree
    xyz, Z = np.asarray(geometry.xyz), np.asarray(geometry.atoms.Z)
    segs = [xyz[_bonds(xyz, Z, cut, hydrogen_cut)][:, :, :2].reshape(-1, 2, 2)]
    if periodic:
        tree = cKDTree(xyz)
        for a in np.asarray(geometry.cell)[:2]:
            for shift in (a, -a):
                for j, near in enumerate(tree.query_ball_point(xyz + shift, cut)):
                    for i in near:
                        d = np.linalg.norm(xyz[i] - xyz[j] - shift)
                        if Z[i] != 1 and Z[j] != 1 or d < hydrogen_cut:
                            segs.append(np.array([[xyz[i, :2], (xyz[j] + shift)[:2]]]))
    return np.concatenate(segs, axis=0)


CC_BOND = 1.42                  # Ang; atom discs are drawn in data units (scale-free)


def _diameters(geometry, atoms, frac: float = 0.62) -> np.ndarray:
    """Disc diameters (Ang): frac * C-C bond for carbon, scaled per element."""
    Z = np.asarray(geometry.atoms.Z)[np.asarray(atoms, dtype=int)]
    return frac * CC_BOND * np.array([ELEMENT_SCALE.get(int(z), 1.0) for z in Z])


def _discs(ax, xy, diam, zorder=2, **kwargs):
    """Circles of the given diameters in data units (EllipseCollection, units='xy')."""
    from matplotlib.collections import EllipseCollection
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    diam = np.broadcast_to(np.asarray(diam, dtype=float), (len(xy),))
    array, cmap, norm = kwargs.pop("array", None), kwargs.pop("cmap", None), kwargs.pop("norm", None)
    ec = EllipseCollection(diam, diam, np.zeros(len(xy)), units="xy", offsets=xy,
                           offset_transform=ax.transData, zorder=zorder, **kwargs)
    if array is not None:
        ec.set_array(np.asarray(array, dtype=float))
        ec.set_cmap(cmap)
        ec.set_norm(norm)
    ax.add_collection(ec)
    return ec


def _span(xyz, window=None, centre=None, pad: float = 1.5) -> np.ndarray:
    """(x, y) extent (Ang) shown by _limits."""
    if window is not None and centre is not None:
        c = np.asarray(centre)
        x0, x1 = c[:, 0].min() - window, c[:, 0].max() + window
        sel = (xyz[:, 0] >= x0) & (xyz[:, 0] <= x1)
        y = xyz[sel, 1] if sel.any() else xyz[:, 1]
        return np.array([x1 - x0, min(np.ptp(y) + 2 * pad, np.ptp(c[:, 1]) + 2 * window)])
    return np.ptp(xyz[:, :2], axis=0) + 2 * pad


def _limits(ax, xy, window=None, centre=None, pad: float = 1.5):
    """x: anchors +/- window (or all atoms); y: the atoms inside that x range +/- pad (no
    vacuum of the cell), at most +/- window around the anchors."""
    if window is not None and centre is not None:
        c = np.asarray(centre)
        x0, x1 = c[:, 0].min() - window, c[:, 0].max() + window
        inside = (xy[:, 0] >= x0) & (xy[:, 0] <= x1)
        y = xy[inside, 1] if inside.any() else xy[:, 1]
        y0 = max(y.min() - pad, c[:, 1].min() - window)
        y1 = min(y.max() + pad, c[:, 1].max() + window)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
    else:
        ax.set_xlim(xy[:, 0].min() - pad, xy[:, 0].max() + pad)
        ax.set_ylim(xy[:, 1].min() - pad, xy[:, 1].max() + pad)


@_styled
def plot_atoms(geometry, values=None, ax=None, *, cmap: str = "RdBu_r", vabs=None, norm=None,
               label: Optional[str] = None, bonds: bool = True, periodic_bonds: bool = True,
               annotate: bool = False, colorbar: bool = True, width="double", window=None,
               centre=None, atom_frac: float = 1, scale=None,background_color=None):
    """Top view of a geometry: bonds and atoms (discs in data units, element colours), or
    coloured by a per-atom quantity `values` (signed: diverging map centred on zero with
    symmetric limits `vabs`; or any matplotlib `norm`).

    geometry : sisl.Geometry (or anything with .geometry)
    values   : (na,) per-atom values (NaN or 0: element colour)
    periodic_bonds : also the bonds across the cell boundary (stubs at the edges)
    window   : half-width (Ang) around `centre` (array of points); None = whole geometry
    scale    : (na,) factor on the disc diameter of the coloured atoms (e.g. by |value|)
    Returns (fig, ax); the coloured collection is ax.oj_values (for a shared colour bar)."""
    g = getattr(geometry, "geometry", geometry)
    xyz = np.asarray(g.xyz)
    Z = np.asarray(g.atoms.Z)
    span = _span(xyz, window, centre)
    fig, ax = _new_ax(ax, width, aspect=min(1.0, max(0.40, span[1] / max(span[0], 1e-9) + 0.12)))
    ax.set_aspect("equal")
    _limits(ax, xyz, window, centre)
    if bonds:
        from matplotlib.collections import LineCollection
        segs = _bond_segments(g, periodic=periodic_bonds)
        if len(segs):
            ax.add_collection(LineCollection(segs, colors="0.55", linewidths=0.6, zorder=1))
    diam = _diameters(g, np.arange(len(xyz)), atom_frac)
    face = face = (  background_color  if background_color is not None  else [ELEMENT_COLORS.get(int(z), "#CCCCCC") for z in Z])
    _discs(ax, xyz[:, :2], diam, facecolors=face, edgecolors="0.3", linewidths=0.3, zorder=2)
    ax.oj_values = None
    if values is not None:
        vals = np.asarray(values, dtype=float)
        sel = np.isfinite(vals) & (np.abs(vals) > 0)
        nrm = norm if norm is not None else _symmetric_norm(vals[np.isfinite(vals)], vabs)
        d_sel = diam[sel] * (np.asarray(scale, dtype=float)[sel] if scale is not None else 1.0)
        sc = _discs(ax, xyz[sel, :2], d_sel, array=vals[sel], cmap=cmap, norm=nrm,
                    edgecolors="0.2", linewidths=0.3, zorder=3)
        ax.oj_values = sc
        if colorbar:
            _colorbar(fig, ax, sc, label or "value", centred=norm is None)
    if annotate:
        for i, p in enumerate(xyz):
            ax.text(p[0], p[1], str(i), fontsize=4, ha="center", va="center", zorder=9)
    ax.set_xlabel("$x$ (Å)")
    ax.set_ylabel("$y$ (Å)")
    return fig, ax


def draw_regions(ax, geometry, regions, colors=REGION_COLORS, lw: float = 1.0,
                 alpha: float = 1.0, bond: float = 1.77, labels=("region $i$", "region $j$"),
                 style: str = "rings", atom_frac: float = 0.62):
    """Mark each vertex region (i vermillion, j blue).

    style 'rings' (default): an open ring on every atom of the region, of the atom's size,
          so the colour underneath stays visible; 'outline': lines along the perimeter;
          'bonds': every bond inside the region as a thick line.
    Returns the legend handles."""
    from matplotlib.collections import LineCollection
    if style not in ("rings", "outline", "bonds"):
        raise ValueError("style must be 'rings', 'outline' or 'bonds'")
    g = getattr(geometry, "geometry", geometry)
    xyz = np.asarray(g.xyz)
    Z = np.asarray(g.atoms.Z)
    handles = []
    pairs = _bonds(xyz, Z, bond) if style != "rings" else None
    for k, (atoms, col) in enumerate(zip(regions, colors)):
        atoms = np.asarray(atoms, dtype=int)
        if style == "rings":
            _discs(ax, xyz[atoms, :2], 1.3 * _diameters(g, atoms, atom_frac), facecolors="none",
                   edgecolors=col, linewidths=lw, alpha=alpha, zorder=6)
            handles.append(Line2D([0], [0], marker="o", ls="none", markerfacecolor="none",
                                  markeredgecolor=col, markeredgewidth=lw, markersize=6,
                                  label=f"{labels[k]} ({len(atoms)} atoms)"))
            continue
        inside = np.zeros(len(xyz), dtype=bool)
        inside[atoms] = True
        sel = pairs[inside[pairs[:, 0]] & inside[pairs[:, 1]]] if len(pairs) else pairs
        draw = sel
        if style == "outline" and len(sel):
            n_in = np.bincount(sel.ravel(), minlength=len(xyz))
            border = inside & (n_in < 3)
            draw = sel[border[sel[:, 0]] & border[sel[:, 1]]]
        if len(draw):
            ax.add_collection(LineCollection(xyz[draw][:, :, :2], colors=col, linewidths=2 * lw,
                                             alpha=alpha, zorder=6, capstyle="round"))
        handles.append(Line2D([0], [0], color=col, lw=2 * lw, alpha=alpha,
                              label=f"{labels[k]} ({int(inside.sum())} atoms)"))
    return handles


def draw_support(ax, geometry, shells, colors=REGION_COLORS, lw: float = 0.8,
                 atom_frac: float = 0.62):
    """Dashed rings on the atoms that the LP vertices reach beyond their regions (half of the
    bonds crossing the surface). Returns the legend handles."""
    g = getattr(geometry, "geometry", geometry)
    xyz = np.asarray(g.xyz)
    n = sum(len(s) for s in shells)
    for atoms, col in zip(shells, colors):
        atoms = np.asarray(atoms, dtype=int)
        if len(atoms):
            _discs(ax, xyz[atoms, :2], 1.3 * _diameters(g, atoms, atom_frac), facecolors="none",
                   edgecolors=col, linewidths=lw, linestyles=(0, (2, 1.5)), alpha=SUPPORT_ALPHA,
                   zorder=5)
    return [Line2D([0], [0], marker="o", ls="none", markerfacecolor="none", markeredgecolor="0.3",
                   markeredgewidth=lw, markersize=6, alpha=SUPPORT_ALPHA,
                   label=f"LP support shell ({n} atoms)")] if n else []


def draw_electrodes(ax, src, color: str = ELECTRODE_COLOR, lw: float = 1.0,
                    atom_frac: float = 0.62):
    """Open rings (atom size) on the left and right electrode cells of the device."""
    v = src if hasattr(src, "Ds") else _view(src)
    g = v.g
    if not len(v.left) and not len(v.right):
        return []
    at = np.unique(np.concatenate([g.o2a(np.asarray(o, dtype=int)) for o in (v.left, v.right)]))
    _discs(ax, g.xyz[at, :2], 1.3 * _diameters(g, at, atom_frac), facecolors="none",
           edgecolors=color, linewidths=lw, zorder=6)
    return [Line2D([0], [0], marker="o", ls="none", markerfacecolor="none", markeredgecolor=color,
                   markeredgewidth=lw, markersize=6, label="electrodes")]


def draw_anchors(ax, src, colors=REGION_COLORS, diameter: float = 3.4, lw: float = 1.5):
    """Dashed circles (diameter in Ang) on the two defect anchors."""
    v = src if hasattr(src, "Ds") else _view(src)
    g = v.g
    handles = []
    for i, col in enumerate(colors):
        a = int(v.anchors[i])
        _discs(ax, g.xyz[[a], :2], diameter, facecolors="none", edgecolors=col, linewidths=lw,
               linestyles=(0, (3, 2)), zorder=7)
        handles.append(Line2D([0], [0], marker="o", ls="none", markerfacecolor="none",
                              markeredgecolor=col, markersize=8, markeredgewidth=lw,
                              linestyle="none", label=f"defect ${'ij'[i]}$ anchor"))
    return handles


def _legend_below(ax, handles, ncol=None):
    """Legend below the plot: a figure legend under everything when the axes is alone in its
    figure (constrained layout makes room), else below the axes' x label."""
    if not handles:
        return
    kw = dict(handles=handles, ncol=ncol or min(len(handles), 3), frameon=False,
              columnspacing=1.2, handletextpad=0.4)
    fig = ax.figure
    data_axes = [a for a in fig.axes if not hasattr(a, "_colorbar")]
    if len(data_axes) == 1 and fig.get_layout_engine() is not None:
        fig.legend(loc="outside lower center", **kw)
    else:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), borderaxespad=3.4, **kw)


# ============================================================================
# Setup and vertices
# ============================================================================
@_styled
def plot_setup(src, method: Optional[str] = None, ylim=None, show_regions: bool = True,
               region_lw: float = 1.0, region_style: str = "rings", window=None, ax=None,
               show_support: bool = True, legend: bool = True, title=None, width="double"):
    """Device geometry with the vertex regions (rings: i vermillion, j blue; the Mulliken moment
    of every defect cloud inside each region in the legend when available), the LP support
    shell (dashed rings), the electrodes (green rings) and the anchors (dashed circles).

    src    : ExchangeRun, Device or DysonSystem (also device.plot_setup()).
    window : None (whole device, default) or half-width (Ang) around the anchors.
    Returns (fig, ax)."""
    v = _view(src, method)
    g = v.g
    fig, ax = plot_atoms(g, ax=ax, width=width, window=window, centre=g.xyz[v.anchors, :2])
    if ylim is not None:
        ax.set_ylim(*ylim)
    handles = []
    if show_regions:
        labels = ["region $i$", "region $j$"]
        rep = v.info.get("region_moments_muB")
        if rep:
            for k in range(2):
                vals = [r["regions"][k] for r in rep.values()]
                labels[k] += ", $m$ = " + " / ".join(f"{x:+.2f}" for x in vals) + r" $\mu_B$"
        handles += draw_regions(ax, g, region_atoms(v), lw=region_lw, labels=labels,
                                style=region_style)
        if show_support and v.vertex == "lp":
            handles += draw_support(ax, g, _support_shell(v))
    handles += draw_anchors(ax, v)
    handles += draw_electrodes(ax, v)
    if legend:
        _legend_below(ax, handles)
    _title(ax, f"{v.method}: device ({v.builder}), regions {v.region}, "
               f"$d$ = {v.distance:.2f} Å", title)
    return fig, ax


def _vertex_per_atom(H, D, orbs, quantity: str, orbitals=None):
    """Per-atom value of a vertex on its orbitals: 'diagonal' = sum of the diagonal elements of
    the given orbital types (signed), 'norm' = Frobenius norm of the atom's rows (all bonds,
    so the half bonds of the LP support shell are visible)."""
    orbs = np.asarray(orbs, dtype=int)
    if quantity == "diagonal":
        if orbitals is None:
            atoms = H.geometry.o2a(orbs)
            out = np.full(H.geometry.na, np.nan)
            out[atoms] = 0.0
            np.add.at(out, atoms, np.asarray(D.diagonal()).ravel().real)
            return out
        if isinstance(orbitals, str):
            orbitals = (orbitals,)
        return sum(ojd.get_Delta_orbital_atoms(H, D, o, orb_host=orbs) for o in orbitals)
    if quantity != "norm":
        raise ValueError("quantity must be 'diagonal' or 'norm'")
    C = sparse.coo_matrix(D)
    out = np.zeros(H.geometry.na)
    np.add.at(out, H.geometry.o2a(orbs[C.row]), np.abs(C.data) ** 2)
    out = np.sqrt(out)
    out[out == 0] = np.nan
    return out


@_styled
def plot_vertices(src, method: Optional[str] = None, ylim=None, vabs: Optional[float] = None,
                  show_regions: bool = True, region_lw: float = 0.5, both_regions: bool = True,
                  region_style: str = "rings", window: Optional[float] = 25.0,
                  quantity: str = "diagonal", orbitals=None, combined: bool = False,
                  show_support: bool = True, title=None, width="double"):
    """Exchange field of the two vertices per atom.

    src          : ExchangeRun, Device or DysonSystem (also device.plot_vertices()).
    quantity     : 'diagonal' (default) sum of the diagonal spin splitting of the `orbitals`
                   types (signed, eV; diverging map centred on 0) or 'norm' (norm of each atom's
                   rows of the vertex, all bonds: shows the half bonds of the LP support shell)
    orbitals     : None sums all vertex orbitals; pass a type or tuple for a filtered diagonal.
    window       : zoom, anchors +/- window Ang (default 25); None = whole device.
    show_regions : regions as rings (i vermillion, j blue), LP support shell dashed;
                   both_regions: both regions on each panel (default) or only its own.
    combined     : one figure with the two vertices stacked (shared colour scale) instead of
                   one figure per vertex.
    vabs         : colour limit (eV); default: the largest |value| of the two vertices.
    For the Dyson methods the static part is shown; folded adatoms add an energy-dependent
    term inside the exchange calculation.
    Returns the list of figures (one figure if combined=True)."""
    v = _view(src, method)
    H, g = v.H, v.g
    vals = [_vertex_per_atom(H, D, o, quantity, orbitals) for D, o in zip(v.Ds, v.orbs)]
    lim = vabs if vabs is not None else _nice(float(np.nanmax([np.nanmax(np.abs(x)) for x in vals])))
    regions = region_atoms(v) if show_regions else None
    shells = _support_shell(v) if (show_regions and show_support and v.vertex == "lp") else None
    centre = g.xyz[v.anchors, :2]
    if combined:
        sx, sy = _span(np.asarray(g.xyz), window, centre)
        w = _width(width)
        h_ax = 0.84 * w * sy / sx                   # equal aspect: panel height from its width
        fig, axes = plt.subplots(2, 1, figsize=(w, 2 * max(0.75, h_ax) + 1.65), constrained_layout=True,
                                 sharex=True)
    else:
        fig, axes = None, [None, None]
    figs = []
    label = (r"$\Delta$ on site (eV)" if quantity == "diagonal"
             else r"$\|V\|$ per atom (eV)")
    cmap = "coolwarm_r" if quantity == "diagonal" else "magma_r"
    for k in range(2):
        f, ax = plot_atoms(g, vals[k], ax=axes[k], vabs=0.1*lim, cmap=cmap, label=label,
                           width=width, window=window, centre=centre, colorbar=not combined,
                           norm=None if quantity == "diagonal" else mpl.colors.Normalize(0, lim))
        if ylim is not None:
            ax.set_ylim(*ylim)
        handles = draw_electrodes(ax, v)
        if show_regions:
            show = [0, 1] if both_regions else [k]
            handles += draw_regions(ax, g, [regions[i] for i in show],
                                    colors=[REGION_COLORS[i] for i in show], lw=region_lw,
                                    labels=[("region $i$", "region $j$")[i] for i in show],
                                    style=region_style)
            if shells is not None:
                handles += draw_support(ax, g, [shells[i] for i in show],
                                        colors=[REGION_COLORS[i] for i in show])
        handles += draw_anchors(ax, v)
        if not combined or k == 1:
            _legend_below(ax, handles)
        if combined and k == 0:
            ax.set_xlabel("")
        _title(ax, rf"$V_{'ij'[k]}$ ({v.vertex}), {v.method}", title)
        if not combined:
            figs.append(f)
    if combined:
        sc = axes[0].oj_values or axes[1].oj_values
        if sc is not None:
            _colorbar(fig, list(axes), sc, label, centred=quantity == "diagonal")
        return fig
    return figs


# ============================================================================
# Plots from the results folder (any method, also results from the cluster)
# ============================================================================
def _orbital_labels(geo, side, by: str, group_shells: bool = True):
    """Label of every orbital of the orbital-resolved arrays of one side.
    by='class': C pz / adatom / d (the adatoms are the saved adatom_atoms, else the H atoms);
    by='orbital': element and orbital type ('C-pz', 'C-dxz', 'H-s', ...; group_shells drops the
    principal quantum number, the zeta and the polarization mark, so 2pzZ1 and 2pzZ2 are one 'pz')."""
    names = np.asarray(geo[f"orbital_names_{side}"]).astype(str)
    atoms = np.asarray(geo[f"atoms_{side}"], dtype=int)
    Z = np.asarray(geo["Z"])[atoms]
    if by == "orbital":
        table = sisl.PeriodicTable()
        sym = {int(z): table.Z_label(int(z)) for z in np.unique(Z) if 1 <= z <= 118}
        clean = [re.sub(r"Z\d+P?$", "", re.sub(r"^\d+", "", n)) if group_shells else n for n in names]
        return np.array([f"{sym.get(int(z), f'Z{int(z)}')}-{c}" for z, c in zip(Z, clean)])
    if by != "class":
        raise ValueError("by must be 'class' or 'orbital'")
    ad = geo["adatom_atoms"] if "adatom_atoms" in geo else []
    h = (Z == 1) | np.isin(atoms, np.asarray(ad, dtype=int))
    lab = np.where(h, "adatom", np.where(np.char.find(names, "d") >= 0, "d",
                                         np.where((Z == 6) & (np.char.find(names, "pz") >= 0), "C-pz", "other")))
    return lab


_CLASS_TEX = {"C-pz": r"C $p_z$", "adatom": "adatom", "d": "$d$", "other": "other"}


@_styled
def plot_orbital_contributions(run_or_dir, by: str = "orbital", style: str = "bar",
                               top: Optional[int] = None, group_shells: bool = True,
                               color=None, ax=None, title=None, width=None):
    """J from pairs of orbital groups (region i group - region j group).

    by    : 'orbital' (element and orbital type: C-pz, C-dxz, H-s, ...) or 'class' (C pz, adatom, d) or 
    style : 'bar' (horizontal bars, largest |J| on top, the total J dashed; `top` largest pairs)
            or 'heatmap' (matrix of the groups, rows i, columns j, diverging colours)
    color : one colour for all bars (default: vermillion J > 0, blue J < 0)
    With vertex_projection='lp' the groups are on the regions (exchange of the orbital LP vertices), so
    every split sums to J. Returns (fig, {'group_i - group_j': J (meV)})."""
    res, geo, cfg = load_results(_dir(run_or_dir))
    if "J_orb_meV" not in res.files:
        raise ValueError("no orbital-resolved arrays: run with orbital_resolved=True")
    J_orb = np.asarray(res["J_orb_meV"])
    li = _orbital_labels(geo, "i", by, group_shells)
    lj = _orbital_labels(geo, "j", by, group_shells)
    gi, gj = list(dict.fromkeys(li)), list(dict.fromkeys(lj))
    M = np.array([[J_orb[np.ix_(li == a, lj == b)].sum() for b in gj] for a in gi])
    tex = (lambda s: _CLASS_TEX.get(s, s)) if by == "class" else (lambda s: s)
    out = {f"{a} - {b}": float(M[r, c]) for r, a in enumerate(gi) for c, b in enumerate(gj)}
    J_total = float(res["J_meV"])
    if style == "heatmap":
        fig, ax = _new_ax(ax, width, height=max(2.6, 1.4 + 0.75 * _width(width) * min(len(gi) / len(gj), 2.0)))
        im = ax.imshow(M, cmap="RdBu_r", norm=_symmetric_norm(M), aspect="equal",
                       interpolation="nearest")
        ax.set_xticks(range(len(gj)), [tex(b) for b in gj], rotation=45, ha="right")
        ax.set_yticks(range(len(gi)), [tex(a) for a in gi])
        ax.set_xlabel("region $j$")
        ax.set_ylabel("region $i$")
        ax.spines[:].set_visible(False)
        _colorbar(fig, ax, im, "$J$ contribution (meV)")
    elif style == "bar":
        keys = sorted(out, key=lambda k: abs(out[k]))[-top:] if top else sorted(out, key=lambda k: abs(out[k]))
        vals = np.array([out[k] for k in keys])
        fig, ax = _new_ax(ax, width, height=1.65 + max(0.22, mpl.rcParams["font.size"] / 48) * len(vals))
        y = np.arange(len(vals))
        cols = color if color is not None else [PALETTE[1] if x > 0 else PALETTE[0] for x in vals]
        ax.barh(y, vals, color=cols, height=0.6, zorder=2)
        ax.set_yticks(y, [" – ".join(tex(s) for s in k.split(" - ")) for k in keys])
        ax.axvline(0, color="0.2", lw=0.8, zorder=1)
        ax.axvline(J_total, color="0.2", ls="--", lw=1.0, zorder=3,
                   label=f"total $J$ = {J_total:.4g} meV")
        ax.set_xlabel("$J$ contribution (meV)")
        ax.margins(x=0.08, y=0.08)
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), borderaxespad=0.0)
    else:
        raise ValueError("style must be 'bar' or 'heatmap'")
    _title(ax, f"{str(res['method'])}: J by orbital {'classes' if by == 'class' else 'types'} "
               f"(i – j; sum {M.sum():.4g} meV)", title)
    return fig, out



@_styled
def plot_exchange_kernel(run_or_dir, title=None, width=None, x: str = "index",
                         by: str = "orbital", group_shells: bool = True):
    """Where J comes from: the weighted kernel Im[p w K(z)] of every contour point (top: total
    and its running sum, which ends at J; middle: pairs of orbital classes or orbital types)
    and the contour in the complex plane (bottom; the points carry the same colours as their index).

    by: 'class' (C pz, adatom, d, other) or 'orbital' (element and orbital type, e.g. C-pz,
        C-dxz, H-s), matching plot_orbital_contributions. For 'orbital', the run must contain
        weighted_orbital_kernel.npy. group_shells merges principal quantum numbers, zeta and
        polarization labels, as in plot_orbital_contributions.
    x: 'index' (default: contour point number, the points crowd near E_F) or 're' (Re z).
    Returns the figure."""
    if by not in ("class", "orbital"):
        raise ValueError("by must be 'class' or 'orbital'")
    d = _dir(run_or_dir)
    res, geo, cfg = load_results(d)
    z = res["energies"]
    K = res["weighted_kernel_kE"][0]
    idx = np.arange(len(z))
    xv = idx if x == "index" else z.real
    w = _width(width)
    fig = plt.figure(figsize=(w, 1.3 * w), constrained_layout=True)
    gs = fig.add_gridspec(3, 1, height_ratios=(1.2, 1.2, 0.9))
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1], sharex=ax0)
    ax2 = fig.add_subplot(gs[2])
    ax0.plot(xv, 1000 * K.imag, "o-", ms=2.2, lw=0.7, color=PALETTE[0], label=r"Im $pwK(z)$")
    ax0.plot(xv, np.cumsum(1000 * K.imag), "-", lw=1.2, color=PALETTE[1],
             label=f"running sum (end: $J$ = {1000 * K.imag.sum():.4g} meV)")
    ax0.axhline(0, color="0.6", lw=0.6)
    ax0.set_ylabel("meV")
    ax0.legend(loc="upper left")
    plt.setp(ax0.get_xticklabels(), visible=False)
    korb = d / "weighted_orbital_kernel.npy"
    if by == "class" and "weighted_class_kernel_kE" in res.files:
        Kc = res["weighted_class_kernel_kE"][0]
        names_i, names_j = res["class_names_i"], res["class_names_j"]
        for a_, na in enumerate(names_i):
            for b_, nb in enumerate(names_j):
                if np.abs(Kc[:, a_, b_]).max() > 0:
                    ax1.plot(xv, 1000 * Kc[:, a_, b_].imag, "o-", ms=1.8, lw=0.7,
                             label=f"{_CLASS_TEX.get(str(na), na)} – {_CLASS_TEX.get(str(nb), nb)}")
        ax1.legend(loc="upper left", ncol=2)
    elif korb.is_file():
        K_orb = np.load(korb, mmap_mode="r")[0]
        li = _orbital_labels(geo, "i", by, group_shells)
        lj = _orbital_labels(geo, "j", by, group_shells)
        for a_ in dict.fromkeys(li):
            for b_ in dict.fromkeys(lj):
                mi, mj = li == a_, lj == b_
                Kab = np.asarray(K_orb[:, mi][:, :, mj]).sum(axis=(1, 2))
                if np.abs(Kab).max() > 0:
                    tex = _CLASS_TEX.get(a_, a_) if by == "class" else a_
                    tex_b = _CLASS_TEX.get(b_, b_) if by == "class" else b_
                    ax1.plot(xv, 1000 * Kab.imag, "o-", ms=1.8, lw=0.7,
                             label=f"{tex} – {tex_b}")
        ax1.legend(loc="upper left", ncol=2)
    elif by == "orbital":
        raise ValueError("orbital-resolved kernel unavailable: this run needs weighted_orbital_kernel.npy")
    else:
        raise ValueError("no class- or orbital-resolved kernel data available for this run")
    ax1.axhline(0, color="0.6", lw=0.6)
    ax1.set_ylabel("meV (class pairs)" if by == "class" else "meV (orbital pairs)")
    ax1.set_xlabel("contour point" if x == "index" else "Re $z$ (eV)")
    ax2.plot(z.real, z.imag, "-", lw=0.6, color="0.6", zorder=1)
    sc = ax2.scatter(z.real, z.imag, c=idx, cmap="viridis", s=8, zorder=2)
    top = int(np.argmax(np.abs(K.imag)))
    ax2.scatter([z.real[top]], [z.imag[top]], s=40, facecolors="none", edgecolors=PALETTE[1],
                linewidths=1.2, zorder=3, label="largest |Im $pwK$|")
    cb = _colorbar(fig, ax2, sc, "contour point", centred=False, horizontal=True)
    cb.locator = mpl.ticker.MaxNLocator(nbins=5, integer=True)
    cb.update_ticks()
    ax2.set_xlabel("Re $z$ (eV)")
    ax2.set_ylabel("Im $z$ (eV)")
    ax2.legend(loc="best")
    _title(ax0, f"{str(res['method'])}: kernel along the contour", title)
    return fig


def _atomic(res, geo):
    J_orb = res["J_orb_meV"]
    xyz = geo["xyz"]
    ai, aj = geo["atoms_i"].astype(int), geo["atoms_j"].astype(int)
    Ji, Jj = np.zeros(len(xyz)), np.zeros(len(xyz))
    np.add.at(Ji, ai, J_orb.sum(axis=1))
    np.add.at(Jj, aj, J_orb.sum(axis=0))
    selected = np.union1d(ai, aj)
    return Ji, Jj, 0.5 * (Ji + Jj), selected


def atomic_contributions_table(run_or_dir, top: Optional[int] = None) -> None:
    """Print the atom-resolved contributions J_i (atom of region i with all of j), J_j and
    their average (largest |J_a| first when `top` is given)."""
    res, geo, cfg = load_results(_dir(run_or_dir))
    Ji, Jj, Ja, selected = _atomic(res, geo)
    xyz, Z = geo["xyz"], geo["Z"]
    if top:
        selected = selected[np.argsort(np.abs(Ja[selected]))[::-1][:top]]
    print(f"{'Atom':>6} {'Z':>4} {'x [Å]':>10} {'y [Å]':>10} {'J_i [meV]':>14} {'J_j [meV]':>14} {'J_a [meV]':>14}")
    print("-" * 78)
    for a in selected:
        print(f"{a:6d} {Z[a]:4d} {xyz[a, 0]:10.3f} {xyz[a, 1]:10.3f} {Ji[a]:14.6f} {Jj[a]:14.6f} {Ja[a]:14.6f}")
    print("-" * 78)
    print(f"Total J = {float(res['J_meV']):.6f} meV")


@_styled
def plot_atomic_contributions(run_or_dir, component: str = "average", label_top: int = 2,
                              cmap: str = "RdBu_r", vabs: Optional[float] = None,
                              size_scale: float = 0.0, window: Optional[float] = None,
                              xlim=None, ylim=None, side_view: bool = True, anchors: bool = True,
                              title=None, width="double"):
    """Map of the per-atom contributions, diverging colours centred on zero.

    component  : 'average' (default) J_a = (J_i + J_j)/2, 'i' (J_i: atom of region i with all of
                 region j) or 'j'. With vertex_projection='lp' these are sums of the atom-pair exchanges of
                 the atomic LP vertices.
    label_top  : the largest |J| are labelled; vabs: colour limit (meV)
    size_scale : discs enlarged by 1 + size_scale |J|/max|J| (0: all the same size)
    window     : half-width (Ang) around the anchors; xlim / ylim override the limits
    side_view  : add the x-z view below; anchors: dashed circles on the anchors
    Returns the figure."""
    res, geo, cfg = load_results(_dir(run_or_dir))
    Ji, Jj, Ja, selected = _atomic(res, geo)
    comp = {"average": (Ja, "$J_a = (J_i + J_j)/2$"), "i": (Ji, "$J_i$"), "j": (Jj, "$J_j$")}
    if component not in comp:
        raise ValueError("component must be 'average', 'i' or 'j'")
    J_atom, sym = comp[component]
    xyz = np.asarray(geo["xyz"])
    g = sisl.Geometry(xyz, atoms=[sisl.Atom(int(z)) for z in geo["Z"]], lattice=geo["cell"])
    vals = np.full(len(xyz), np.nan)
    vals[selected] = J_atom[selected]
    lim = float(vabs) if vabs is not None else _nice(float(np.nanmax(np.abs(vals))) if selected.size else 1.0)
    scale = 1.0 + size_scale * np.clip(np.nan_to_num(np.abs(vals)) / lim, 0, 1)
    w = _width(width)
    centre = xyz[geo["defect_atoms"], :2]
    if side_view:
        sx, sy = _span(xyz, window, centre)
        h_top = 0.84 * w * sy / sx
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(w, h_top + 0.32 * h_top + 1.65), sharex=True,
                                      constrained_layout=True,
                                      gridspec_kw=dict(height_ratios=(1.0, 0.32)))
    else:
        fig, ax = _new_ax(None, width, aspect=0.4)
    plot_atoms(g, vals, ax=ax, cmap=cmap, vabs=lim, label=f"{sym} (meV)", window=window,
               centre=centre, scale=scale, background_color="white")
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if anchors:
        for k, a in enumerate(np.asarray(geo["defect_atoms"], dtype=int)):
            _discs(ax, xyz[[a], :2], 3.4, facecolors="none", edgecolors=REGION_COLORS[k % 2],
                   linewidths=1.2, linestyles=(0, (3, 2)), zorder=7)
    top = selected[np.argsort(np.abs(J_atom[selected]))[::-1][:label_top]]
    #for a in top:
    #    ax.annotate(f"{J_atom[a]:.2g}", xyz[a, :2], fontsize=mpl.rcParams["xtick.labelsize"],
    #                xytext=(0, 9), textcoords="offset points", ha="center", zorder=10,
    #                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    _title(ax, f"{str(res['method'])}: atomic contributions {sym}, "
               f"$J$ = {float(res['J_meV']):.4f} meV", title)
    if side_view:
        ax.set_xlabel("")
        x0, x1 = ax.get_xlim()
        norm = _symmetric_norm(J_atom[selected], lim)
        from matplotlib.collections import LineCollection
        pairs = _bonds(xyz, np.asarray(geo["Z"], dtype=int))
        if len(pairs):
            side_bonds = xyz[pairs][:, :, [0, 2]]
            ax2.add_collection(LineCollection(side_bonds, colors="0.55", linewidths=0.5,
                                              zorder=1))
        ax2.scatter(xyz[:, 0], xyz[:, 2], s=6, c='white',edgecolors='k',linewidths=0.2,  zorder=1)
        ax2.scatter(xyz[selected, 0], xyz[selected, 2], c=J_atom[selected], cmap=cmap, norm=norm,
                    s=12 * scale[selected] ** 2, edgecolors="0.2", linewidths=0.2, zorder=2)
        adatoms = geo["adatom_atoms"] if "adatom_atoms" in geo else []
        if len(adatoms):
            ax2.scatter(xyz[adatoms, 0], xyz[adatoms, 2], s=18, facecolors="white",
                        edgecolors="k", linewidths=1, zorder=3)
            #ax2.legend(loc="upper right")
        ax2.set_xlim(x0, x1)
        zz = xyz[(xyz[:, 0] >= x0) & (xyz[:, 0] <= x1), 2]
        ax2.set_ylim(zz.min() - 0.5, zz.max() + 2.5)
        ax2.set_xlabel("$x$ (Å)")
        ax2.set_ylabel("$z$ (Å)")
    return fig




@_styled
def plot_atom_pairs(src, top: int = 30, ax=None, cmap: str = "RdBu_r", title=None,
                    width="single", annotate: Optional[bool] = None):
    """Atom-pair exchange J_ab (meV) between the `top` atoms of region i and of region j with
    the largest |sum_b J_ab| / |sum_a J_ab| (rows i, columns j; diverging colours centred on
    zero). With vertex_projection='lp' these are the exchanges of the atomic LP vertices and the full
    matrix sums to J exactly (oj_exchange.atom_pair_J). Returns (fig, ax, (atoms_i, atoms_j, J_ab))."""
    from oj_exchange import atom_pair_J
    ai, aj, J = atom_pair_J(src)
    ri = np.argsort(np.abs(J.sum(axis=1)))[::-1][:top]
    rj = np.argsort(np.abs(J.sum(axis=0)))[::-1][:top]
    M = J[np.ix_(ri, rj)]
    fig, ax = _new_ax(ax, width, aspect=1.0)
    im = ax.imshow(M, cmap=cmap, norm=_symmetric_norm(M), aspect="equal", interpolation="nearest")
    ax.set_xticks(range(len(rj)), [str(a) for a in aj[rj]], rotation=90)
    ax.set_yticks(range(len(ri)), [str(a) for a in ai[ri]])
    ax.set_xlabel("atom $b$ of region $j$")
    ax.set_ylabel("atom $a$ of region $i$")
    ax.spines[:].set_visible(False)
    if annotate if annotate is not None else M.size <= 64:
        for (r, c), val in np.ndenumerate(M):
            ax.text(c, r, f"{val:.2g}", ha="center", va="center",
                    fontsize=mpl.rcParams["xtick.labelsize"] - 1)
    _colorbar(fig, ax, im, "$J_{ab}$ (meV)")
    _title(ax, f"atom pairs (sum of all = {J.sum():.4f} meV)", title)
    return fig, ax, (ai, aj, J)


# ============================================================================
# DOS, frozen energy, J against distance, contour, bands
# ============================================================================
# Energies of every DOS plot are in the DEVICE frame: the electrode Fermi level is 0, the contour
# ends at mu (run_exchange(mu='auto'): the own Fermi level mu_f of the DFT file(s) for gapped
# electrodes, 0 for metallic electrodes or a TranSiesta file).
FERMI_STYLE = dict(electrode=dict(color="0.25", ls="-", lw=0.7),
                   mu=dict(color=PALETTE[2], ls="--", lw=1.1),
                   own=dict(color=PALETTE[3], ls=":", lw=1.1))
BAND_COLOR = "0.9"
SOURCE_TEXT = {"file": "own $E_F$ of the file", "electrode": "electrode $E_F$",
               "electrode (metallic)": "electrode $E_F$, metallic leads",
               "electrode (no file data)": "electrode $E_F$, no Fermi data",
               "transiesta": "TranSiesta, 0 V", "manual": "given", "given": "given",
               "periodic": "own $E_F$ of the cell"}


def _chemical_potential(src) -> dict:
    """Chemical-potential record of a run (run_config.json 'chemical_potential'), or {}."""
    if isinstance(src, ExchangeRun):
        return dict(src.config.get("chemical_potential") or {})
    try:
        cfg = load_results(_dir(src))[2] or {}
    except Exception:
        cfg = {}
    return dict(cfg.get("chemical_potential") or {})


def _fermi_lines(ax, cp: dict, vertical: bool = True, labels: bool = True):
    """Electrode E_F (0), contour end mu, own E_F of the file(s) and the electrode bands."""
    line = ax.axvline if vertical else ax.axhline
    span = ax.axvspan if vertical else ax.axhspan
    el = cp.get("electrode") or {}
    if el and not el.get("metallic", True):
        lo, hi = ax.get_xlim() if vertical else ax.get_ylim()
        first = labels
        if el.get("vbm") is not None and el["vbm"] > lo:
            span(lo, el["vbm"], color=BAND_COLOR, lw=0, zorder=0,
                 label="electrode bands" if first else None)
            first = False
        if el.get("cbm") is not None and el["cbm"] < hi:
            span(el["cbm"], hi, color=BAND_COLOR, lw=0, zorder=0,
                 label="electrode bands" if first else None)
    line(0.0, **FERMI_STYLE["electrode"], label="electrode $E_F$ (0)" if labels else None)
    mu, mu_f = cp.get("mu"), cp.get("mu_f")
    if mu_f is not None and (mu is None or abs(mu_f - mu) > 1e-6):
        line(mu_f, **FERMI_STYLE["own"], label=r"own $E_F$ of the file(s), $\mu_f$" if labels else None)
    if mu is not None:
        src = SOURCE_TEXT.get(cp.get("source", ""), cp.get("source", ""))
        line(mu, **FERMI_STYLE["mu"], zorder=5,
             label=rf"contour end $\mu$ = {mu:+.3f} eV ({src})" if labels else None)


@_styled
def plot_dos(run_or_dir, energies=None, eta: float = 1e-2, orbitals="region", fermi: bool = True,
             ax=None, title=None, width=None):
    """DOS of the reference of the method, with a comparison where it exists.

    rkky                         pristine host on the defect region R
    liechtenstein_sup            defect region R, compared with the pristine host on R (dashed)
    liechtenstein                device (FM or AFM file), spin up and down
    Without `energies`, the curves computed by run_exchange(dos_energies=...) are plotted (from
    the run, or from results_name/dos.npz for a results folder); otherwise they are computed
    here (serially). orbitals: DFT device, 'region' (defect regions, default), None (total
    device DOS) or device orbital indices. Energies in the device frame (electrode E_F = 0);
    fermi=True marks the electrode E_F, the contour end mu and the own Fermi level of the DFT
    file(s) and shades the electrode bands (gapped electrodes). Spin up vermillion, down blue.
    Returns (fig, curves)."""
    from oj_device import dos_curves, load_dos
    is_run = isinstance(run_or_dir, ExchangeRun)
    d = _dir(run_or_dir)
    curves = None
    if energies is None:
        curves = run_or_dir.dos if is_run and run_or_dir.dos else load_dos(d)
    if curves is None:
        if not is_run:
            raise ValueError(f"{d} has no dos.npz: run run_exchange(..., dos_energies=...) "
                             "or pass the ExchangeRun and energies")
        E = np.linspace(-1, 1, 201) if energies is None else np.asarray(energies)
        import oj_exchange as oje
        curves = dos_curves(run_or_dir.obj, oje.FROZEN_METHODS.get(run_or_dir.method, run_or_dir.method),
                            run_or_dir.config["builder"], E, eta=eta, orbitals=orbitals)
    curves = dict(curves)
    meta = curves.pop("_meta", None)
    method = run_or_dir.method if is_run else (meta or {}).get("method", "")
    builder = run_or_dir.config["builder"] if is_run else ""
    E = next(iter(curves.values()))["energies"]
    fig, ax = _new_ax(ax, width, aspect=0.75)
    ax.set_xlim(np.min(E), np.max(E))
    for n_c, (label, c) in enumerate(curves.items()):
        many = len(c["spins"]) > 1
        for k, sp in enumerate(c["spins"]):
            col = SPIN_COLORS.get(str(sp), "0.15") if many else ("0.15" if n_c == 0 else "0.5")
            ax.plot(E, np.atleast_2d(c["dos"])[k], color=col, lw=1.1, ls="-" if n_c == 0 else "--",
                    label=f"{label} ({sp})" if many else label)
    if fermi:
        _fermi_lines(ax, _chemical_potential(run_or_dir))
    ax.set_xlabel("$E$ (eV; electrode $E_F$ = 0)")
    region = builder == "SuperpositionDyson" or (meta or {}).get("orbitals", orbitals) == "region"
    ax.set_ylabel("DOS (states/eV" + (", defect region)" if region else ")"))
    ax.set_ylim(0, None)
    _legend_below(ax, ax.get_legend_handles_labels()[0], ncol=2)
    _title(ax, f"{method}: DOS of the reference", title)
    return fig, curves


def _builder_name(obj) -> str:
    return "SuperpositionDyson" if type(obj).__name__ == "DysonSystem" else "DFTDevice"


@_styled
def plot_device_fermi_level(src, method: Optional[str] = None, energies=None, eta: float = 5e-3,
                            orbitals="region", window: float = 1.0, mu=None, ax=None,
                            verbose: bool = True, title=None, width=None):
    """DOS of the reference with the Fermi levels that decide the contour end.

    src     : ExchangeRun, or a built Device (DFTDevice) or DysonSystem (SuperpositionDyson)
              of this version (it stores the Fermi data of its files).
    method  : method of the reference (default: the run's, or the build's).
    energies: device-frame energies of the DOS (default: the electrode gap +- 0.2 eV, at most
              +-window around the Fermi levels).
    mu      : contour end (eV); default the run's, else reference_chemical_potential(mu='auto')
              without the count.
    Draws the DOS of the reference per spin (x) against E (y, device frame), the electrode bands
    (grey), the electrode E_F (0), the own Fermi level of the DFT file(s) (mu_f) and the contour
    end, and the Gamma levels of the DFT file(s) (ticks at the left, up vermillion / down blue,
    shifted to the device frame). The window between mu_f and the contour end is shaded: levels
    there are filled by the contour although empty in the DFT state (or the reverse).
    Returns (fig, dict(curves, levels, mu, report))."""
    import oj_exchange as oje
    if isinstance(src, ExchangeRun):
        obj = src.obj
        method = method or src.method
        cp = _chemical_potential(src)
        if mu is None:
            mu = cp.get("mu")
    else:
        obj, cp = (src._last_build() if hasattr(src, "_last_build") else src), {}
        method = method or (getattr(obj, "info", {}) or {}).get("built_method") or \
            ("liechtenstein_sup" if type(obj).__name__ == "DysonSystem" else "liechtenstein")
    method = oje.FROZEN_METHODS.get(method, method)
    rep = None
    if not cp:
        rep = ojd.reference_chemical_potential(obj, method, mu="auto", in_gap_check="off",
                                               verbose=False)
        cp = rep.as_dict()
        if mu is None:
            mu = rep.mu
        elif abs(float(mu) - rep.mu) > 1e-9:
            cp["source"] = ("electrode" if abs(float(mu)) < 1e-12 else
                            "file" if cp.get("mu_f") is not None and abs(float(mu) - cp["mu_f"]) < 1e-9
                            else "given")
    cp["mu"] = float(mu)
    el = cp.get("electrode") or {}
    mu_f = cp.get("mu_f")
    marks = [0.0, float(mu)] + ([mu_f] if mu_f is not None else [])
    if energies is None:
        lo = max(min(marks) - window, (el.get("vbm") or min(marks) - 0.2) - 0.2)
        hi = min(max(marks) + window, (el.get("cbm") or max(marks) + 0.2) + 0.2)
        energies = np.linspace(lo, hi, 401)
    E = np.asarray(energies, dtype=float)
    curves = ojd.dos_curves(obj, method, _builder_name(obj), E, eta=eta, orbitals=orbitals)
    c = curves[method]
    dos = np.atleast_2d(c["dos"])
    levels = ojd.fermi_levels(obj, window=max(window, float(np.ptp(E))))
    fig, ax = _new_ax(ax, width if width is not None else 3.6, aspect=1.35)
    ax.set_ylim(E.min(), E.max())
    xmax = float(np.nanmax(dos)) * 1.05 if np.size(dos) else 1.0
    lo_w, hi_w = sorted((mu_f if mu_f is not None else float(mu), float(mu)))
    for k, sp in enumerate(c["spins"]):
        col = SPIN_COLORS.get(str(sp), "0.15")
        ax.plot(dos[k], E, color=col, lw=1.0, label=f"reference ({sp})")
        sel = (E >= lo_w) & (E <= hi_w)
        if sel.sum() > 1:
            ax.fill_betweenx(E[sel], 0, dos[k][sel], color=col, alpha=0.25, lw=0)
    nfile = max(len(levels), 1)                      # DFT levels (Gamma) of the file(s)
    for n, (label, lv) in enumerate(levels.items()):
        for s, name in enumerate(("up", "dn")):
            e = lv[name]
            e = e[(e > E.min()) & (e < E.max())]
            x0 = -0.15 * xmax + (n * 2 + s + 0.5) * 0.14 * xmax / (2 * nfile)
            ax.plot(np.full(e.size, x0), e, "_", ms=7, mew=1.4, color=SPIN_COLORS[name],
                    label=f"DFT levels ({name}, Gamma)" if n == 0 else None)
    ax.axvline(0, color="0.6", lw=0.5)
    ax.set_xlim(-0.16 * xmax, xmax)
    _fermi_lines(ax, cp, vertical=False)
    if abs(hi_w - lo_w) > 1e-6:
        ax.axhspan(lo_w, hi_w, xmin=0, xmax=0.135, color=PALETTE[2], alpha=0.12, lw=0)
    ax.set_xticks([t for t in ax.get_xticks() if 0 <= t <= xmax])
    ax.set_xlim(-0.16 * xmax, xmax)
    ax.set_xlabel("DOS (states/eV" + (", defect regions)" if orbitals == "region" else ")"))
    ax.set_ylabel("$E$ (eV; electrode $E_F$ = 0)")
    _legend_below(ax, ax.get_legend_handles_labels()[0], ncol=1)
    _title(ax, f"{method}: Fermi levels", title)
    if verbose:
        ojd.check_device_fermi_level(obj, mu=float(mu), window=window, verbose=True)
    return fig, dict(curves=curves, levels=levels, mu=float(mu), report=rep or cp)



def _frozen(src):
    """FrozenResult of an ExchangeRun, a FrozenResult or a results folder."""
    import oj_exchange as oje
    if isinstance(src, oje.FrozenResult):
        return src
    if isinstance(src, ExchangeRun):
        return src.result
    return oje.FrozenResult.load(Path(src) / "FrozenResult.npz")


@_styled
def plot_frozen_energy(src, ax=None, show_model: bool = True, label: Optional[str] = None,
                       title=None, width=None, color=None):
    """Frozen-potential energy E(phi) - E(0) against the angle phi between the moments.

    src : ExchangeRun / FrozenResult / results folder of a 'frozen' or 'frozen_sup' run, or a
          ReferenceRuns (both references on one plot). The dashed line is the bilinear +
          biquadratic part J' cos phi + B cos^2 phi of the curve (b_1 and b_2); the difference
          is the weight of the higher harmonics. Returns (fig, ax)."""
    import oj_exchange as oje
    if isinstance(src, oje.ReferenceRuns):
        fig, ax = _new_ax(ax, width, aspect=0.75)
        for n_c, (ref, run) in enumerate((("FM", src.FM), ("AFM", src.AFM))):
            plot_frozen_energy(run, ax=ax, show_model=show_model, label=f"{ref} reference",
                               title=title, color=PALETTE[n_c])
        return fig, ax
    r = _frozen(src)
    fig, ax = _new_ax(ax, width, aspect=0.75)
    phi = np.linspace(0, np.pi, 181)
    lab = label or f"{r.method}, rotate {r.region}"
    line, = ax.plot(phi, r.omega(phi), lw=1.5, color=color, label=lab)
    if show_model:
        model = r.J_prime * (np.cos(phi) - 1) + r.B * (np.cos(phi) ** 2 - 1)
        ax.plot(phi, model, ls="--", lw=1.0, color=line.get_color(),
                label=rf"$J'\cos\phi + B\cos^2\phi$ ($J'$ = {r.J_prime:.3f}, $B$ = {r.B:.3f} meV)")
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_xticks([0, np.pi / 2, np.pi], ["0", r"$\pi/2$", r"$\pi$"])
    ax.set_xlabel(r"angle between the moments $\phi$")
    ax.set_ylabel(r"$E(\phi) - E(0)$ (meV)")
    ax.margins(x=0.02)
    ax.legend(loc="best")
    _title(ax, "Frozen-potential energy curve", title)
    return fig, ax


@_styled
def plot_J_vs_distance(runs, ax=None, absolute: bool = True, label: Optional[str] = None,
                       title=None, width=None, legend_outside: bool = True):
    """J against the anchor distance for a list of ExchangeRun / ReferenceRuns / results
    folders. One series per method, pair (defect_i-defect_j) and reference (ReferenceRuns: FM
    and AFM references as two series), so different pair types are never joined by a line.
    absolute=True: |J| on a log axis, filled markers J < 0 (FM coupling), open markers J > 0
    (AFM coupling). label: one label for everything (single series). Returns (fig, ax)."""
    import oj_exchange as oje
    series = {}
    for r in runs:
        items = ((("FM ref", r.FM), ("AFM ref", r.AFM)) if isinstance(r, oje.ReferenceRuns)
                 else ((None, r),))
        for tag, run in items:
            if isinstance(run, ExchangeRun):
                cfg = run.config
                J, d = run.J_meV, run.obj.anchor_distance
            else:
                _, _, cfg = load_results(run)
                J, d = cfg["J_meV"], cfg["anchor_distance"]
            pair = f"{cfg.get('defect_i', '?')}-{cfg.get('defect_j', '?')}"
            if tag is None and cfg.get("method") in oje.REFERENCE_METHODS and cfg.get("reference"):
                tag = f"{cfg['reference']} ref"
            key = label or ", ".join(x for x in (cfg["method"], pair, tag) if x)
            series.setdefault(key, []).append((d, J))
    fig, ax = _new_ax(ax, width, aspect=0.62)
    markers = ("o", "s", "^", "D", "v", "P", "X")
    for n_s, (key, pts) in enumerate(series.items()):
        pts = np.array(sorted(pts))
        d, J = pts[:, 0], pts[:, 1]
        y = np.abs(J) if absolute else J
        col, mk = PALETTE[n_s % len(PALETTE)], markers[n_s % len(markers)]
        ax.plot(d, y, lw=0.9, color=col, label=key)
        ax.scatter(d[J < 0], y[J < 0], color=col, marker=mk, s=22, zorder=3)
        ax.scatter(d[J >= 0], y[J >= 0], facecolors="white", edgecolors=col, marker=mk, s=22,
                   linewidths=1.0, zorder=3)
    if absolute:
        ax.set_yscale("log")
        lo, hi = ax.get_ylim()
        if hi / lo > 30:                          # decades: 10^n labels
            ax.yaxis.set_major_formatter(mpl.ticker.LogFormatterMathtext())
        else:                                     # narrow range: plain numbers
            ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    else:
        ax.axhline(0, color="0.6", lw=0.6)
    ax.ticklabel_format(axis="x", useOffset=False, style="plain")
    ax.set_xlabel("anchor distance (Å)")
    ax.set_ylabel("$|J|$ (meV)" if absolute else "$J$ (meV)")
    ax.margins(0.05)
    kw = dict(title="filled: FM ($J<0$), open: AFM" if absolute else None)
    if legend_outside:
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0, **kw)
    else:
        ax.legend(loc="best", **kw)
    _title(ax, "", title)
    return fig, ax


@_styled
def plot_contour(E_list, eta_list, W_real, W_imag, main_folder_local=None, ax=None, width=None,
                 title=None, cmap: str = "viridis"):
    """Complex energy contour coloured by Im w (diverging, centred on 0), marker area by Re w.
    Returns (fig, ax); with main_folder_local saves plots/CC.pdf there."""
    fig, ax = _new_ax(ax, width, aspect=0.6)
    W_real = np.asarray(W_real)
    s = 10 + 40 * np.abs(W_real) / max(np.abs(W_real).max(), 1e-300)
    ax.plot(E_list, eta_list, color="0.5", lw=0.6, zorder=1)
    sc = ax.scatter(E_list, eta_list, c=W_imag, s=s, cmap=cmap, norm=_symmetric_norm(W_imag),zorder=2)
    _colorbar(fig, ax, sc, r"Im $w(z)$")
    ax.set_xlabel("Re $z$ (eV)")
    ax.set_ylabel("Im $z$ (eV)")
    _title(ax, "Integration contour", title)
    if main_folder_local is not None:
        save_figure(fig, os.path.join(main_folder_local, "plots", "CC.pdf"))
    return fig, ax


@_styled
def plot_pz_bands(H_0, H_0_DFT, path, sym_names, main_folder_local=None, ax=None,
                  width=None, title=None, ylim=(-2, 2), npts: int = 60):
    """Band structure of the DFT Hamiltonian (black) and of the reduced basis (vermillion,
    dashed) along `path` (sisl.BandStructure points, labels `sym_names`). Returns (fig, ax)."""
    fig, ax = _new_ax(ax, width if width is not None else 2.6, aspect=1.6)
    for ham, col, ls, lab in ((H_0_DFT, "0.1", "-", "DFT"), (H_0, PALETTE[1], "--", "reduced basis")):
        band = sisl.BandStructure(ham, path, npts, sym_names)
        lk, kt, kl = band.lineark(True)
        bs = np.array([e for e in band.apply.eigh()])
        for n_b, bk in enumerate(bs.T):
            ax.plot(lk, bk, color=col, ls=ls, lw=1.0, label=lab if n_b == 0 else None)
    for k in kt:
        ax.axvline(k, color="0.7", lw=0.6)
    ax.axhline(0, color="0.6", lw=0.6, ls=":")
    ax.set_xticks(kt, kl)
    ax.set_xlim(kt[0], kt[-1])
    ax.set_ylim(*ylim)
    ax.set_ylabel(r"$E - E_F$ (eV)")
    ax.legend(loc="lower right")
    _title(ax, "", title)
    if main_folder_local is not None:
        save_figure(fig, os.path.join(main_folder_local, "plots", "Bands.pdf"))
    return fig, ax


@_styled
def plot_lambda_scan(scans, ax=None, labels=None, title=None, width=None):
    """J(lambda)/lambda^2 of one or several run_exchange(method='lambda_scan') results.

    Filled markers: the reference keeps the DFT occupation at that lambda (in-gap count passes);
    open markers: it does not (a level crossed or reached mu). Dashed: the second-order limit of
    the perturbative branch, when one exists; dotted: the lambda where that branch ends. A
    symmetric-log axis is used when the values span more than two decades (resonant points).
    Returns (fig, ax)."""
    scans = scans if isinstance(scans, (list, tuple)) else [scans]
    fig, ax = _new_ax(ax, width, aspect=0.72)
    allv = []
    for k, sc in enumerate(scans):
        cfg = sc.runs[-1].config
        lab = labels[k] if labels else (f"{cfg.get('defect_i')}-{cfg.get('defect_j')} "
                                         f"n={cfg.get('n_dist')} ({cfg.get('reference_used', '')})")
        y = sc.J_over_lam2
        allv.extend(np.abs(y))
        col = PALETTE[k % len(PALETTE)]
        ax.plot(sc.lams, y, "-", lw=1.0, color=col, label=lab)
        ax.plot(sc.lams[sc.ok], y[sc.ok], "o", ms=5, color=col)
        ax.plot(sc.lams[~sc.ok], y[~sc.ok], "o", ms=5, mfc="white", mec=col)
        if sc.second_order_meV is not None:
            ax.axhline(sc.second_order_meV, color=col, ls="--", lw=0.8)
        if sc.lam_break is not None:
            ax.axvline(sc.lam_break, color=col, ls=":", lw=0.8)
    v = np.asarray(allv)
    v = v[v > 0]
    if v.size and v.max() / max(np.median(v), 1e-12) > 100:
        ax.set_yscale("symlog", linthresh=max(float(np.median(v)), 1e-3))
    ax.axhline(0, color="0.7", lw=0.5)
    ax.set_xlabel(r"$\lambda$ (splitting scale, $\Delta \to \lambda\Delta$)")
    ax.set_ylabel(r"$J(\lambda)/\lambda^2$ (meV)")
    _legend_below(ax, ax.get_legend_handles_labels()[0])
    _title(ax, "filled: DFT occupation kept; open: a level at or across $\\mu$", title)
    return fig, ax


def plot_all(run: ExchangeRun, dos: bool = True, ylim=None):
    """Every visualization of the tutorials for this run (orbital-resolved runs for the
    contribution plots)."""
    print(run.summary())
    plot_setup(run, ylim=ylim)
    plot_vertices(run, combined=True)
    plot_exchange_kernel(run)
    if run.result.J_orb_meV is not None:
        plot_orbital_contributions(run)
        plot_orbital_contributions(run, by="orbital", top=10)
        plot_atomic_contributions(run)
        if (run.config.get("vertex_projection") or run.config.get("vertex")) == "lp":
            plot_atom_pairs(run)
        atomic_contributions_table(run, top=15)
    if dos:
        plot_dos(run)
        if run.config.get("builder") in ("DFTDevice", "SuperpositionDyson"):
            plot_device_fermi_level(run, verbose=False)
    plt.show()

