"""Independent Fourier-integral checks of epsilon+C roots and residues.

This module validates the root search only; it does not change the stationary
kernel. It assumes a meromorphic G, no real-axis poles and a vanishing closing
arc for t > 0. Agreement is numerical evidence, not a completeness proof.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass, replace
from functools import lru_cache
import heapq

import numpy as np

from oqs_pcm.epsilon_roots import SearchResult, find_epsilon_roots, four_point_derivative


@dataclass(frozen=True, slots=True)
class FourierIntegral:
    W: float
    t: float
    atol: float
    rtol: float
    value: complex
    error_estimate: float
    evaluations: int
    converged: bool


@dataclass(frozen=True, slots=True)
class FourierComparison:
    label: str
    search: SearchResult
    left: complex
    right: complex
    difference: complex
    absolute_difference: float
    root_count: int
    roots: tuple[complex, ...]
    residues: tuple[complex, ...]
    flags: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FourierValidation:
    C: float
    t: float
    W: float
    quadratures: tuple[FourierIntegral, ...]
    comparisons: tuple[FourierComparison, ...]
    cutoff_change: float
    tolerance_change: float
    cutoff_converged: bool
    quadrature_converged: bool

    @property
    def width_change(self) -> float:
        return abs(self.comparisons[1].right - self.comparisons[0].right)

    @property
    def depth_change(self) -> float:
        return abs(self.comparisons[2].right - self.comparisons[0].right)


def _validate_C(C):
    if not np.isfinite(C) or np.imag(C) != 0 or C == -1:
        raise ValueError("C must be real and finite, with C != -1.")


@lru_cache(maxsize=2)
def _gauss_rule(order):
    return np.polynomial.legendre.leggauss(order)


def fourier_integral(epsilon, C: float, W: float, *, t: float = 1.0,
                     atol: float = 1e-8, rtol: float = 1e-8,
                     max_panels: int = 8192) -> FourierIntegral:
    """Integrate complex exp(-i*w*t)*G(w) on [-W,W], using NumPy only.

    Adaptive 16/32-point Gauss-Legendre panels use the difference as an error
    estimate. An initial uniform partition resolves the oscillatory factor
    independently of the root locations; no pole list seeds the quadrature.
    Separate tolerance/cutoff repetitions are still required, since paired
    quadrature rules can miss an unsampled narrow feature.
    """
    _validate_C(C)
    if not np.isfinite(W) or W <= 0 or not np.isfinite(t) or t <= 0:
        raise ValueError("W and t must be positive and finite.")
    if not np.isfinite(atol) or atol <= 0 or not np.isfinite(rtol) or rtol < 0:
        raise ValueError("atol must be positive and rtol nonnegative, both finite.")
    if type(max_panels) is not int or max_panels < 2:
        raise ValueError("max_panels must be an integer >= 2.")
    evaluations = 0

    def evaluate(a, b):
        nonlocal evaluations
        a, b = np.atleast_1d(a), np.atleast_1d(b)
        midpoint, half = (a + b) / 2, (b - a) / 2
        integrals = []
        for order in (16, 32):
            nodes, weights = _gauss_rule(order)
            w = midpoint[:, None] + half[:, None] * nodes
            try:
                eps = np.broadcast_to(np.asarray(epsilon(w), dtype=complex), w.shape)
            except (TypeError, ValueError):
                eps = np.array([epsilon(float(x)) for x in w.ravel()]).reshape(w.shape)
            response = (eps - 1) / (eps + C)
            if not np.all(np.isfinite(response)):
                raise ValueError("G is not finite on a quadrature node; check real-axis singularities.")
            integrals.append(half * np.sum(weights * np.exp(-1j * w * t) * response, axis=1))
            evaluations += w.size
        return integrals[1], np.abs(integrals[1] - integrals[0])

    # At least four panels per period; the lower bound also resolves smooth
    # nonoscillatory structure without using the root-search results.
    requested = max(32, int(np.ceil(4 * W * t / np.pi)))
    initial = min(max_panels, requested)
    axis = np.linspace(-W, W, initial + 1)
    values, errors = evaluate(axis[:-1], axis[1:])
    total, error = complex(np.sum(values)), float(np.sum(errors))
    heap = [(-float(e), k, float(axis[k]), float(axis[k + 1]), complex(v))
            for k, (v, e) in enumerate(zip(values, errors, strict=True))]
    heapq.heapify(heap)
    counter = initial
    while error > atol + rtol * abs(total) and len(heap) < max_panels:
        negative_error, _, a, b, old = heapq.heappop(heap)
        midpoint = (a + b) / 2
        if midpoint == a or midpoint == b:
            heapq.heappush(heap, (negative_error, counter, a, b, old))
            break
        new, estimates = evaluate([a, midpoint], [midpoint, b])
        total += complex(np.sum(new)) - old
        error = max(0.0, error + negative_error + float(np.sum(estimates)))
        for left, right, value, estimate in zip((a, midpoint), (midpoint, b), new, estimates, strict=True):
            counter += 1
            heapq.heappush(heap, (-float(estimate), counter, left, right, complex(value)))
    converged = error <= atol + rtol * abs(total) and requested <= max_panels
    return FourierIntegral(W, t, atol, rtol, total, error, evaluations, converged)


def fourier_pole_comparison(epsilon, C: float, search: SearchResult, left: complex, *,
                            t: float = 1.0, epsilon_prime=None, position_tol=1e-10,
                            derivative_step=1e-4, residual_tol=1e-9, label="base") -> FourierComparison:
    """Clockwise residue sum, including simple negative-imaginary-axis roots."""
    _validate_C(C)
    if not np.isfinite(t) or t <= 0:
        raise ValueError("t must be positive and finite.")
    derivative = epsilon_prime or (lambda z: four_point_derivative(epsilon, z, derivative_step))
    # The axis flag is informational: these simple roots enter the sum normally.
    flags = [f for f in search.flags if f != "negative_imaginary_axis_root"]
    if not search.stable:
        flags.append("unstable_search_counts")
    if search.unresolved_cells:
        flags.append("unresolved_cells_or_clusters")
    roots, residues = [], []
    for cell in search.cells:
        p = cell.root
        if cell.count != 1 or p is None:
            continue
        if p.imag >= 0:
            flags.append("root_not_in_lower_half_plane")
            continue
        if any(abs(p - previous) <= position_tol for previous in roots):
            flags.append("duplicate_root_not_summed_twice")
            continue
        if not (cell.real_bounds[0] < p.real < cell.real_bounds[1]
                and cell.imag_bounds[0] < p.imag < cell.imag_bounds[1]):
            flags.append("root_not_inside_cell")
            continue
        if not np.isfinite(epsilon(p)) or abs(epsilon(p) + C) > residual_tol:
            flags.append("root_residual_too_large")
            continue
        try:
            slope = complex(derivative(p))
        except (ValueError, ZeroDivisionError, FloatingPointError, OverflowError):
            flags.append("unresolved_derivative")
            continue
        if not np.isfinite(slope) or slope == 0:
            flags.append("zero_or_nonfinite_derivative")
            continue
        roots.append(p)
        residues.append(-(1 + C) / slope)
    right = complex(-2j * np.pi * sum(np.exp(-1j * p * t) * r for p, r in zip(roots, residues, strict=True)))
    difference = complex(left - right)
    return FourierComparison(label, search, complex(left), right, difference, abs(difference),
                             len(roots), tuple(roots), tuple(residues), tuple(dict.fromkeys(flags)))


def validate_fourier_roots(
    epsilon, C: float, omega_max: float, *, t: float = 1.0,
    cutoffs=(20.0, 40.0, 80.0), quadrature_tolerances=(1e-6, 1e-8),
    comparison_atol=1e-6, comparison_rtol=1e-6, width_factor=2.0, depth_factor=2.0,
    real_bounds=None, imag_bounds=None, grid=(48, 12), refinements=3,
    grid_shift=0.23, poles=None, epsilon_prime=None, position_tol=1e-10,
    residual_tol=1e-9, derivative_step=1e-4, max_panels=8192,
) -> FourierValidation:
    """Vary the real-axis cutoff, quadrature accuracy and each domain size.

    W is independent of the root rectangle. Quadrature tolerances are absolute
    (rtol=0), tested at every cutoff. The same final real-axis integral is used
    for the base, width-only, depth-only, and combined-expanded rectangles.
    No agreement is certified until quadrature and cutoff are both stable.
    """
    _validate_C(C)
    if len(cutoffs) < 2 or any(not np.isfinite(w) or w <= 0 for w in cutoffs) or np.any(np.diff(cutoffs) <= 0):
        raise ValueError("Provide at least two positive, finite, increasing cutoffs W.")
    if len(quadrature_tolerances) < 2 or any(not np.isfinite(a) or a <= 0 for a in quadrature_tolerances) or np.any(np.diff(quadrature_tolerances) >= 0):
        raise ValueError("Provide at least two positive, finite, decreasing quadrature tolerances.")
    if any(not np.isfinite(f) or f <= 1 for f in (width_factor, depth_factor)):
        raise ValueError("Domain expansion factors must be finite and greater than one.")
    if not np.isfinite(omega_max) or omega_max <= 0:
        raise ValueError("omega_max must be positive and finite.")
    if any(not np.isfinite(a) or a < 0 for a in (comparison_atol, comparison_rtol)):
        raise ValueError("Comparison tolerances must be finite and nonnegative.")
    quadratures = tuple(fourier_integral(epsilon, C, W, t=t, atol=atol, rtol=0,
                                        max_panels=max_panels)
                        for W in cutoffs for atol in quadrature_tolerances)
    tight = quadratures[len(quadrature_tolerances) - 1::len(quadrature_tolerances)]
    last = tight[-1]
    threshold = comparison_atol + comparison_rtol * abs(last.value)
    cutoff_change = abs(tight[-1].value - tight[-2].value)
    tolerance_change = max(abs(quadratures[k].value - quadratures[k - 1].value)
                           for k in range(len(quadrature_tolerances) - 1, len(quadratures), len(quadrature_tolerances)))
    quadrature_converged = all(q.converged for q in quadratures) and tolerance_change <= threshold
    cutoff_converged = cutoff_change <= threshold

    xb = (-omega_max, omega_max) if real_bounds is None else tuple(real_bounds)
    yb = (-omega_max / 10, 0.0) if imag_bounds is None else tuple(imag_bounds)
    center = (xb[0] + xb[1]) / 2
    half_width = (xb[1] - xb[0]) / 2
    wide = (center - width_factor * half_width, center + width_factor * half_width)
    deep = (yb[1] - depth_factor * (yb[1] - yb[0]), yb[1])
    derivative = epsilon_prime or (lambda z: four_point_derivative(epsilon, z, derivative_step))
    comparisons = []
    wide_grid = int(np.ceil(grid[0] * width_factor))
    deep_grid = int(np.ceil(grid[1] * depth_factor))
    for label, xbounds, ybounds, search_grid in (
        ("base", xb, yb, tuple(grid)),
        ("width_only", wide, yb, (wide_grid, grid[1])),
        ("depth_only", xb, deep, (grid[0], deep_grid)),
        ("width_and_depth", wide, deep, (wide_grid, deep_grid)),
    ):
        search = find_epsilon_roots(epsilon, C, omega_max, real_bounds=xbounds, imag_bounds=ybounds,
                                    grid=search_grid, refinements=refinements, grid_shift=grid_shift,
                                    poles=poles, epsilon_prime=derivative,
                                    position_tol=position_tol, residual_tol=residual_tol)
        result = fourier_pole_comparison(epsilon, C, search, last.value, t=t,
                                         epsilon_prime=derivative, position_tol=position_tol,
                                         residual_tol=residual_tol, label=label)
        if not quadrature_converged or not cutoff_converged:
            result = replace(result, flags=result.flags + ("real_axis_integral_not_stabilized",))
        elif result.absolute_difference > threshold:
            result = replace(result, flags=result.flags + ("fourier_mismatch",))
        comparisons.append(result)
    return FourierValidation(float(np.real(C)), t, float(cutoffs[-1]), quadratures,
                             tuple(comparisons), float(cutoff_change), float(tolerance_change),
                             bool(cutoff_converged), bool(quadrature_converged))


def _json_value(value):
    if is_dataclass(value):
        return _json_value(asdict(value))
    if isinstance(value, dict):
        return {k: _json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main(argv=None):
    """Developer check for the dielectric parameters in an existing TOML."""
    import argparse
    import json
    from pathlib import Path
    import tomllib
    from types import SimpleNamespace

    from oqs_pcm.dielectric import build_dielectric_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--C", type=float, nargs="+", required=True, dest="constants")
    parser.add_argument("--t", type=float, nargs="+", default=[1.0], dest="times")
    parser.add_argument("--omega-max", type=float, required=True, help="Base rectangle scale in Hartree")
    parser.add_argument("--real-bounds", type=float, nargs=2)
    parser.add_argument("--imag-bounds", type=float, nargs=2)
    parser.add_argument("--cutoffs", type=float, nargs="+", default=[20., 40., 80.])
    parser.add_argument("--quadrature-tolerances", type=float, nargs="+", default=[1e-6, 1e-8])
    parser.add_argument("--comparison-atol", type=float, default=1e-6)
    parser.add_argument("--comparison-rtol", type=float, default=1e-6)
    parser.add_argument("--width-factor", type=float, default=2.)
    parser.add_argument("--depth-factor", type=float, default=2.)
    parser.add_argument("--grid", type=int, nargs=2, default=[48, 12])
    parser.add_argument("--refinements", type=int, default=3)
    parser.add_argument("--grid-shift", type=float, default=0.23)
    parser.add_argument("--include-ir", action="store_true")
    parser.add_argument("--output", type=Path, required=True, help="New JSON report; existing files are preserved")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Report already exists: {args.output}; choose a new path.")
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    model = build_dielectric_model(SimpleNamespace(**config["dielectric"]))
    epsilon = lambda z: model.epsilon_complex(z, include_ir=args.include_ir)
    poles = model.complex_poles(include_ir=args.include_ir)
    reports = []
    for C in args.constants:
        for t in args.times:
            result = validate_fourier_roots(
                epsilon, C, args.omega_max, t=t, cutoffs=args.cutoffs,
                quadrature_tolerances=args.quadrature_tolerances,
                comparison_atol=args.comparison_atol, comparison_rtol=args.comparison_rtol,
                width_factor=args.width_factor, depth_factor=args.depth_factor,
                real_bounds=args.real_bounds, imag_bounds=args.imag_bounds,
                grid=args.grid, refinements=args.refinements, grid_shift=args.grid_shift, poles=poles)
            reports.append(_json_value(result) | {"width_change": result.width_change,
                                                  "depth_change": result.depth_change})
            print(f"C={C:g}, t={t:g}: quadrature={result.quadrature_converged}, "
                  f"cutoff={result.cutoff_converged}", flush=True)
            for comparison in result.comparisons:
                print(f"  {comparison.label}: roots={comparison.root_count}, "
                      f"|L-R|={comparison.absolute_difference:.6g}, "
                      f"flags={comparison.flags}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump({"config": str(args.config.resolve()), "include_ir": args.include_ir,
                   "frequency_units": "Hartree", "time_units": "inverse Hartree",
                   "known_dielectric_poles": _json_value(poles), "reports": reports}, handle,
                  indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
