"""Paired-pole evaluation of the T -> 0+ diagonal correction.

This numerical helper is not connected to the stationary solver. It assumes
epsilon(-z*)=epsilon(z)* and requires independently confirmed roots on both
sides of the full search rectangle before exploiting that symmetry.
"""
from dataclasses import dataclass

import numpy as np

from .epsilon_roots import SearchResult, make_dielectric_derivative, pair_roots


@dataclass(frozen=True, slots=True)
class PoleResidues:
    """One right-hand representative per confirmed pair; axial poles once.

    Residues are r=(1+C)/(2i*epsilon_prime), not Res(K) or Res(-K).
    The companion of a right-hand pole p has exactly location -p* and
    residue r*. No second derivative evaluation is performed there.
    """
    right_poles: tuple[complex, ...]
    right_residues: tuple[complex, ...]
    axis_poles: tuple[complex, ...]
    axis_residues: tuple[float, ...]

    def delta(self, omega):
        """Evaluate paired contributions directly as 2*Re(term_right)."""
        values = np.asarray(omega)
        if not np.isrealobj(values) or not np.all(np.isfinite(values)):
            raise ValueError("omega must be real and finite.")
        values = values.astype(float)
        result = np.zeros_like(values)
        nonzero = values != 0
        if not np.any(nonzero):
            return float(result) if result.ndim == 0 else result
        w = values[nonzero]
        total = np.zeros_like(w)
        for p, r in zip(self.right_poles, self.right_residues):
            log = (np.log(np.hypot(p.real, -p.imag)/abs(w))
                   + 1j*np.arctan2(p.real, -p.imag))
            total += 2*np.real(r*log/(w*w-p*p))
        for p, r in zip(self.axis_poles, self.axis_residues):
            # p=-i*Gamma: logarithm and denominator are real. Include once.
            total += r*np.log((-p.imag)/abs(w))/(w*w+p.imag*p.imag)
        result[nonzero] = (2*w/np.pi)*total
        return float(result) if result.ndim == 0 else result


def prepare_pole_residues(epsilon, C: float, search: SearchResult, *,
                          epsilon_prime=None, derivative_step=1e-4,
                          position_tol=1e-10, residual_tol=1e-9,
                          symmetry_rtol=1e-7) -> PoleResidues:
    """Cache residues only for confirmed right-hand representatives/axis.

    Refuse partial results, unmatched roots and unresolved counts. Pairing is
    checked from the actual roots, rather than trusting cached diagnostics.
    The same derivative callable as the root search should be supplied when
    a custom one was used there.
    """
    if not np.isfinite(C) or np.imag(C) != 0 or C == -1:
        raise ValueError("C must be finite and real, with C != -1.")
    if not search.stable or search.unresolved_cells or search.pending_edges:
        raise ValueError("Root search has unstable or unresolved cells/edges.")
    if not search.pole_counts_known:
        raise ValueError("Dielectric pole orders are unknown.")
    roots = [cell.root for cell in search.cells if cell.count == 1 and cell.root is not None]
    if any(abs(p-q) <= position_tol for i,p in enumerate(roots) for q in roots[:i]):
        raise ValueError("Duplicate roots must be resolved before caching residues.")
    pairs, axis, unpaired = pair_roots(roots, atol=position_tol, rtol=symmetry_rtol)
    if unpaired:
        raise ValueError(f"Incomplete root pairs: {unpaired!r}")
    for p in roots:
        if p.imag >= 0 or not np.isfinite(epsilon(p)) or abs(epsilon(p)+C) > residual_tol:
            raise ValueError(f"Invalid lower-half-plane root: {p!r}")
    derivative = epsilon_prime or make_dielectric_derivative(
        epsilon,poles=search.dielectric_poles,frequency_scale=search.derivative_frequency_scale,
        max_step=derivative_step)

    def residue(p):
        slope = complex(derivative(p))
        if not np.isfinite(slope) or slope == 0:
            raise ValueError(f"Invalid derivative at {p!r}")
        return (1+C)/(2j*slope)

    right, residues = [], []
    for pair in pairs:
        if abs(epsilon(pair.left)+C) > residual_tol:
            raise ValueError("Reflected companion fails the root residual check.")
        right.append(pair.right)
        residues.append(residue(pair.right))
    axial, axial_residues = [], []
    for p in axis:
        p = complex(0, p.imag)
        if abs(epsilon(p)+C) > residual_tol:
            raise ValueError("Axial projection fails the root residual check.")
        r = residue(p)
        if abs(r.imag) > position_tol+symmetry_rtol*abs(r):
            raise ValueError("Axial residue is inconsistent with dielectric symmetry.")
        axial.append(p)
        axial_residues.append(float(r.real))
    return PoleResidues(tuple(right), tuple(residues), tuple(axial), tuple(axial_residues))
