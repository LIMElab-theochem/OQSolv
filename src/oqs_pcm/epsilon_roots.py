"""Argument-principle search using directly integrated edge phase turns.

The dielectric must be meromorphic on the rectangle and all derivative
stencils, with branch cuts outside that domain. Quadrature and refinement
provide numerical evidence; callers should also check any known total.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import heapq

import numpy as np


@dataclass(frozen=True, slots=True)
class RootCell:
    real_bounds: tuple[float, float]
    imag_bounds: tuple[float, float]
    count: int | None
    root: complex | None
    residual: float | None
    pole_order: int | None = 0
    location_depth: int = 0
    location_bounds: tuple[tuple[float, float], tuple[float, float]] | None = None
    location_flags: tuple[str, ...] = ()

    @property
    def status(self) -> str:
        if self.zero_count is None:
            return "count_pending"
        if self.count == 1:
            return "resolved" if self.root is not None else "one_zero_pending_location"
        return "cluster" if self.count > 1 else "invalid_count"

    @property
    def zero_count(self) -> int | None:
        return self.count if self.pole_order is not None else None

    @property
    def net_winding(self) -> int | None:
        return None if self.count is None else self.count - (self.pole_order or 0)


@dataclass(frozen=True, slots=True)
class PhaseEdge:
    start: complex
    end: complex
    turn: float
    error: float
    converged: bool
    endpoint_error: float
    reason: str = ""


@dataclass(frozen=True, slots=True)
class RootPair:
    right: complex
    observed_left: complex
    mismatch: float

    @property
    def left(self) -> complex:
        """Exactly reflected companion, after independent confirmation."""
        return complex(-self.right.real, self.right.imag)


@dataclass(frozen=True, slots=True)
class SearchResult:
    cells: tuple[RootCell, ...]
    counts_by_level: tuple[int | None, ...]
    stable: bool
    max_phase_step: float
    real_bounds: tuple[float, float] | None = None
    imag_bounds: tuple[float, float] | None = None
    pole_counts_known: bool = True
    flags: tuple[str, ...] = ()
    grid_shift: float = 0.23
    line_shifts: tuple[tuple[str, float, float, int], ...] = ()
    initial_grid: tuple[int, int] = (48, 12)
    refinements: int = 3
    pending_edges: tuple[PhaseEdge, ...] = ()
    pairs: tuple[RootPair, ...] = ()
    axis_roots: tuple[complex, ...] = ()
    unpaired_roots: tuple[complex, ...] = ()
    symmetry_checked: bool = False
    dielectric_poles: tuple[tuple[complex, int], ...] = ()
    derivative_frequency_scale: float = 1.0

    @property
    def unresolved_cells(self) -> tuple[RootCell, ...]:
        return tuple(c for c in self.cells if c.zero_count is None or c.count != 1 or c.root is None)

    @property
    def pending_counts(self) -> tuple[RootCell, ...]:
        return tuple(c for c in self.cells if c.zero_count is None)

    @property
    def pending_roots(self) -> tuple[RootCell, ...]:
        return tuple(c for c in self.cells if c.zero_count == 1 and c.root is None)


def four_point_derivative(epsilon, z: complex, h: float = 1e-4, *,
                          rtol: float = 1e-6, atol: float = 1e-10,
                          max_halvings: int = 10) -> complex:
    """Fourth-order analytic stencil, checked at h and h/2.

    The same positive real h is used on both axes. The callable must keep
    the four evaluations on the same analytic sheet. Return the finer
    stencil; raise rather than accept a derivative that fails refinement.
    """
    h=np.asarray(h,dtype=float)
    if not np.all(np.isfinite(h)) or np.any(h <= 0):
        raise ValueError("Derivative step h must be positive and finite.")

    points = np.asarray(z, dtype=complex)

    def stencil(step):
        return (_evaluate(epsilon, 0, points + step) - _evaluate(epsilon, 0, points - step)
                - 1j * (_evaluate(epsilon, 0, points + 1j * step)
                        - _evaluate(epsilon, 0, points - 1j * step))) / (4 * step)

    coarse = stencil(h)
    result = np.full(points.shape, complex(np.nan))
    done = np.zeros(points.shape, dtype=bool)
    for _ in range(max_halvings + 1):
        h *= 0.5
        fine = stencil(h)
        difference=abs(fine-coarse)
        good = (np.isfinite(fine) & np.isfinite(coarse)
                & (difference <= atol+rtol*abs(fine))
                & (difference <= .01*abs(fine)))
        result = np.where(good & ~done, fine, result)
        done |= good
        if np.all(done):
            return complex(result) if points.ndim == 0 else result
        coarse = fine
    if points.ndim:
        return result  # Failed array entries stay nonfinite and mark pending edges.
    raise ValueError(f"Dielectric derivative at {z} is unstable under h -> h/2.")


def make_dielectric_derivative(epsilon, *, poles=(), frequency_scale=1., max_step=1e-4):
    """Same four-point stencil for Newton, edge quadrature and residues.

    Scale h to the local frequency and distance to known dielectric poles.
    The h/h2 check also rejects estimates whose uncertainty would appreciably
    change a Newton step, including small slopes hidden by an absolute atol.
    """
    if not np.isfinite(frequency_scale) or frequency_scale <= 0:
        raise ValueError("frequency_scale must be positive and finite.")
    if not np.isfinite(max_step) or max_step <= 0:
        raise ValueError("max_step must be positive and finite.")
    def derivative(z):
        points=np.asarray(z,dtype=complex)
        scale=np.maximum(abs(points),frequency_scale*1e-3)
        for pole,_ in poles:
            scale=np.minimum(scale,abs(points-pole))
        scale=np.maximum(scale,32*np.finfo(float).eps*np.maximum(frequency_scale,abs(points)))
        return four_point_derivative(epsilon,points,h=np.minimum(max_step,.02*scale))
    return derivative


def _refine_axis(axis):
    finer = np.empty(2 * len(axis) - 1)
    finer[::2] = axis
    finer[1::2] = (axis[:-1] + axis[1:]) / 2
    return finer


def _evaluate(epsilon, C, vertices):
    """Evaluate a grid line, supporting both scalar and array callables."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        try:
            return np.asarray(np.broadcast_to(np.asarray(epsilon(vertices), dtype=complex) + C,
                                              vertices.shape)).copy()
        except (TypeError, ValueError, ZeroDivisionError, FloatingPointError, OverflowError):
            values = []
            for z in vertices.ravel():
                try:
                    values.append(complex(epsilon(complex(z))) + C)
                except (ZeroDivisionError, FloatingPointError, OverflowError):
                    values.append(complex(np.inf))
            return np.asarray(values, dtype=complex).reshape(vertices.shape)


def _regularize_grid(epsilon, C, x, y, values, poles, tolerance, level,
                     zero_candidates=()):
    """Shift only suspect interior lines and reevaluate their grid vertices.

    Outer boundaries are fixed. A shift invalidates earlier parent/children
    agreements; the caller must obtain new agreements on subsequent globally
    refined grids. Grid vertices do not certify the full edge interior.
    """
    shifts = []
    for _ in range(12):
        columns, rows, flags = set(), set(), set()
        for point in [p for p, _ in poles] + list(zero_candidates):
            if x[0] <= point.real <= x[-1] and y[0] <= point.imag <= y[-1]:
                for axis, coordinate, targets in ((x, point.real, columns), (y, point.imag, rows)):
                    for index in np.flatnonzero(np.abs(axis - coordinate) <= tolerance):
                        if index in (0, len(axis) - 1):
                            flags.add("singularity_on_outer_boundary")
                        else:
                            targets.add(int(index))

        # Exact zeros at vertices are another detectable grid collision.
        for row, col in np.argwhere(values == 0):
            if row in (0, len(y) - 1) or col in (0, len(x) - 1):
                flags.add("zero_on_outer_boundary")
            else:
                columns.add(int(col))
                rows.add(int(row))

        if flags:
            return shifts, tuple(sorted(flags))
        if not columns and not rows:
            flags = () if np.all(np.isfinite(values)) else ("nonfinite_grid_vertex",)
            return shifts, flags
        for name, axis, indices in (("real", x, columns), ("imag", y, rows)):
            for index in sorted(indices):
                old = float(axis[index])
                step = 0.01 * min(axis[index] - axis[index - 1], axis[index + 1] - axis[index])
                axis[index] += step
                if axis[index] == old:
                    return shifts, ("grid_shift_below_float_resolution",)
                shifts.append((name, old, float(axis[index]), level))
        for col in columns:
            values[:, col] = _evaluate(epsilon, C, x[col] + 1j * y)
        for row in rows:
            values[row] = _evaluate(epsilon, C, x + 1j * y[row])
    return shifts, ("unresolved_grid_edge",)


@lru_cache(maxsize=2)
def _phase_rule(order):
    return np.polynomial.legendre.leggauss(order)


def _panel_turns(epsilon, C, derivative, a, b):
    """8/16-point direct quadrature of Im[(b-a)*epsilon'/F]."""
    estimates = []
    for order in (8, 16):
        nodes, weights = _phase_rule(order)
        z = a[:, None] + (b-a)[:, None] * (nodes+1)/2
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            density = np.imag((b-a)[:, None] * _evaluate(derivative, 0, z)
                              / _evaluate(epsilon, C, z))
            estimates.append(np.sum(density * weights, axis=1)/2)
    error = abs(estimates[1]-estimates[0])
    error[~np.isfinite(error)] = np.inf
    return estimates[1], error


def _endpoint_error(epsilon, C, a, b, turn):
    """Auxiliary endpoint consistency only; this cannot count full turns.

    For a separately resolved subsegment with continuous |turn| < pi this
    is equivalent to comparing against Arg[F(b)/F(a)]. In general compare
    unit complex phases without treating Arg's range as a phase bound.
    Neither this test nor a wrapped difference decides quadrature convergence.
    """
    fa, fb = _evaluate(epsilon, C, a), _evaluate(epsilon, C, b)
    with np.errstate(divide="ignore", invalid="ignore"):
        error = abs(np.exp(1j*turn)*fa/abs(fa) - fb/abs(fb))
    return np.where(np.isfinite(error), error, np.inf)


def _initial_turns(epsilon, C, derivative, a, b):
    estimates, errors = [], []
    for n in (1, 2, 4):
        fractions = np.arange(n+1)/n
        ends = a[:, None] + (b-a)[:, None]*fractions
        turns, error = _panel_turns(epsilon, C, derivative,
                                    ends[:, :-1].ravel(), ends[:, 1:].ravel())
        estimates.append(turns.reshape(-1, n).sum(axis=1))
        errors.append(error.reshape(-1, n).sum(axis=1))
    # Compare accumulated turns DIRECTLY, never modulo 2*pi.
    error = np.maximum.reduce([errors[-1], abs(estimates[1]-estimates[0]),
                               abs(estimates[2]-estimates[1])])
    return estimates[-1], error


def integrate_phase_edge(epsilon, C, derivative, a, b, *, atol=1e-7, rtol=1e-7,
                         max_panels=1024):
    """Integrate one oriented edge without reducing its accumulated turn.

    Independent 8/16-point rules, accumulated turns on 1/2/4 panels, and
    further adaptive subdivisions check quadrature convergence. All error
    estimates are numerical, not a certificate against arbitrarily narrow
    features of an otherwise unknown meromorphic callable.
    """
    a, b = complex(a), complex(b)
    if not np.isfinite(a) or not np.isfinite(b) or a == b:
        raise ValueError("An edge requires distinct finite endpoints.")
    if not np.isfinite(atol) or atol <= 0 or not np.isfinite(rtol) or rtol < 0:
        raise ValueError("Invalid edge quadrature tolerances.")
    if not isinstance(max_panels, int) or max_panels < 4:
        raise ValueError("max_panels must be an integer >= 4.")
    total, initial_error = _initial_turns(epsilon, C, derivative, np.array([a]), np.array([b]))
    total, error = float(total[0]), float(initial_error[0])
    auxiliary = float(_endpoint_error(epsilon, C, np.array([a]), np.array([b]), total)[0])
    endpoint_tol = max(10*atol, 1e-6)
    if error <= atol+rtol*abs(total) and auxiliary <= endpoint_tol:
        return PhaseEdge(a, b, total, error, True, auxiliary)
    ends = a+(b-a)*np.arange(5)/4
    turns, errors = _panel_turns(epsilon, C, derivative, ends[:-1], ends[1:])
    heap = [(-float(e), k, complex(ends[k]), complex(ends[k+1]), float(v))
            for k, (v, e) in enumerate(zip(turns, errors))]
    heapq.heapify(heap)
    agreements, serial = 0, 4
    while len(heap) < max_panels:
        _, _, u, v, _ = heapq.heappop(heap)
        midpoint = (u+v)/2
        if midpoint in (u, v):
            break
        values, estimates = _panel_turns(epsilon, C, derivative,
                                         np.array([u, midpoint]), np.array([midpoint, v]))
        for l, r, value, estimate in zip((u, midpoint), (midpoint, v), values, estimates):
            serial += 1
            heapq.heappush(heap, (-float(estimate), serial, l, r, float(value)))
        previous, total = total, sum(panel[4] for panel in heap)
        error = sum(-panel[0] for panel in heap)
        change = abs(total-previous)  # Deliberately not wrapped.
        tolerance = atol+rtol*abs(total)
        agreements = agreements+1 if np.isfinite(change) and change <= tolerance else 0
        if agreements >= 2 and error <= tolerance:
            auxiliary = float(_endpoint_error(epsilon, C, np.array([a]), np.array([b]), total)[0])
            if auxiliary <= endpoint_tol:
                return PhaseEdge(a, b, total, max(error, change), True, auxiliary)
            # A converged integral inconsistent with endpoint phases suggests
            # an edge singularity; the caller probes it before moving a line.
            return PhaseEdge(a, b, total, error, False, auxiliary, "endpoint_disagreement")
    return PhaseEdge(a, b, total, error, False, auxiliary, "quadrature_not_converged")


def _integrate_grid_edges(epsilon, C, derivative, a, b, atol, rtol, max_panels):
    turns, errors = np.empty(a.size), np.empty(a.size)
    good = np.zeros(a.size, dtype=bool)
    pending = []
    for start in range(0, a.size, 256):
        stop = min(start+256, a.size)
        sl = slice(start, stop)
        values, estimates = _initial_turns(epsilon, C, derivative, a[sl], b[sl])
        aux = _endpoint_error(epsilon, C, a[sl], b[sl], values)
        valid = ((estimates <= atol+rtol*abs(values)) & (aux <= max(10*atol, 1e-6)))
        turns[sl], errors[sl], good[sl] = values, estimates, valid
        for local in np.flatnonzero(~valid):
            i = start+local
            edge = integrate_phase_edge(epsilon, C, derivative, a[i], b[i],
                                        atol=atol, rtol=rtol, max_panels=max_panels)
            turns[i], errors[i], good[i] = edge.turn, edge.error, edge.converged
            if not edge.converged:
                pending.append(edge)
    return turns, errors, good, tuple(pending)


def _cell_counts(epsilon, C, derivative, x, y, poles, *, atol=1e-7, rtol=1e-7,
                 max_panels=1024, integer_tol=1e-6, cache=None):
    """Each shared edge is integrated once; adjacent cells use opposite signs.

    A same-grid retry after moving lines reuses all unchanged edge integrals.
    Pending/noninteger cells stay NaN rather than receiving a rounded count.
    """
    hshape, vshape = (len(y), len(x)-1), (len(y)-1, len(x))
    reuse = cache is not None and cache['h'].shape == hshape
    data = {'x': x.copy(), 'y': y.copy()}
    pending = []
    for name, shape in (('h', hshape), ('v', vshape)):
        if reuse:
            dx, dy = cache['x'] != x, cache['y'] != y
            changed = ((dx[:-1] | dx[1:])[None, :] | dy[:, None] if name == 'h'
                       else dx[None, :] | (dy[:-1] | dy[1:])[:, None])
            turn, error, good = (cache[name+suffix].copy() for suffix in ('', '_error', '_good'))
        else:
            changed = np.ones(shape, dtype=bool)
            turn, error, good = np.empty(shape), np.empty(shape), np.zeros(shape, dtype=bool)
        row, col = np.nonzero(changed)
        a = x[col]+1j*y[row]
        b = (x[col+1]+1j*y[row] if name == 'h' else x[col]+1j*y[row+1])
        if a.size:
            values, estimates, valid, failed = _integrate_grid_edges(
                epsilon, C, derivative, a, b, atol, rtol, max_panels)
            turn[row, col], error[row, col], good[row, col] = values, estimates, valid
            pending.extend(failed)
        # Include unchanged pending edges in the current diagnostic.
        if reuse:
            for edge in cache['pending']:
                r = np.searchsorted(y, edge.start.imag)
                c = np.searchsorted(x, edge.start.real)
                if r < shape[0] and c < shape[1] and not changed[r, c] and not good[r, c]:
                    actual_start = x[c]+1j*y[r]
                    actual_end = (x[c+1]+1j*y[r] if name == 'h' else x[c]+1j*y[r+1])
                    if edge.start == actual_start and edge.end == actual_end:
                        pending.append(edge)
        data[name], data[name+'_error'], data[name+'_good'] = turn, error, good
    h, v = data['h'], data['v']
    # Counterclockwise: bottom/right minus top/left.
    winding = (h[:-1]+v[:, 1:]-h[1:]-v[:, :-1])/(2*np.pi)
    eh, ev = data['h_good'], data['v_good']
    edge_good = eh[:-1] & ev[:, 1:] & eh[1:] & ev[:, :-1]
    eh_error,ev_error=data['h_error'],data['v_error']
    uncertainty=(eh_error[:-1]+ev_error[:,1:]+eh_error[1:]+ev_error[:,:-1])/(2*np.pi)
    integral = (np.isfinite(winding) & (uncertainty < .25)
                & (abs(winding-np.rint(winding)) <= integer_tol+uncertainty))
    counts = np.where(edge_good & integral, np.rint(winding), np.nan)
    for pole, order in poles:
        if x[0] < pole.real < x[-1] and y[0] < pole.imag < y[-1]:
            counts[np.searchsorted(y, pole.imag)-1, np.searchsorted(x, pole.real)-1] += order
    data['pending'] = tuple(pending)
    maximum = max(float(np.max(abs(h), where=np.isfinite(h), initial=0.)),
                  float(np.max(abs(v), where=np.isfinite(v), initial=0.)))
    return counts, maximum, tuple(pending), bool(np.any(edge_good & ~integral)), data


def pair_roots(roots, *, atol=1e-10, rtol=1e-7):
    """Confirm p <-> -p* from independently found roots on BOTH sides."""
    right, left, axis = [], [], []
    for p in roots:
        if abs(p.real) <= atol:
            axis.append(p)
        elif p.real > 0:
            right.append(p)
        else:
            left.append(p)
    pairs, unmatched = [], []
    for p in sorted(right, key=lambda z: (z.real, z.imag)):
        if left:
            j = min(range(len(left)), key=lambda k: abs(left[k]+p.conjugate()))
            error = abs(left[j]+p.conjugate())
            if error <= atol+rtol*abs(p):
                pairs.append(RootPair(p, left.pop(j), float(error)))
                continue
        unmatched.append(p)
    return tuple(pairs), tuple(axis), tuple(unmatched+left)


def _newton_in_cell(f, derivative, xb, yb, position_tol, residual_tol, z):
    for _ in range(80):
        try:
            value = f(z)
            slope = derivative(z)
        except (ValueError, ZeroDivisionError, FloatingPointError, OverflowError):
            return None, None
        if not np.isfinite(slope) or slope == 0:
            return None, None
        step = value / slope
        if abs(value) <= residual_tol and abs(step) <= position_tol:
            return z, float(abs(value))
        # A safeguarded Newton step must remain in its counted cell.
        for _ in range(40):
            candidate = z - step
            if xb[0] < candidate.real < xb[1] and yb[0] < candidate.imag < yb[1]:
                try:
                    next_value = f(candidate)
                except (ZeroDivisionError, FloatingPointError, OverflowError):
                    next_value = complex(np.inf)
                if np.isfinite(next_value) and abs(next_value) < abs(value):
                    break
            step *= 0.5
        else:
            return None, None
        z = candidate
    return None, None


def _refine_root(f, derivative, xb, yb, position_tol, residual_tol):
    # A correctly counted cell can contain both a dielectric pole and a zero.
    # If its center lies in the pole's basin, try four near-corner points;
    # every trial retains the same safeguards and stays in the counted cell.
    for u,v in ((.5,.5),(.1,.1),(.1,.9),(.9,.1),(.9,.9)):
        z=complex(xb[0]+u*(xb[1]-xb[0]),yb[0]+v*(yb[1]-yb[0]))
        root,residual=_newton_in_cell(f,derivative,xb,yb,position_tol,residual_tol,z)
        if root is not None:
            return root,residual
    return None,None


def _locate_subcell(epsilon, C, f, derivative, xb, yb, poles, position_tol,
                     residual_tol, remaining, options, depth=1):
    """Recount a bisected cell before restarting Newton in its one-zero child."""
    x=np.linspace(*xb,3)
    y=np.linspace(*yb,3)
    values=_evaluate(epsilon,C,x[None,:]+1j*y[:,None])
    for _ in range(5):
        _,flags=_regularize_grid(epsilon,C,x,y,values,poles,position_tol,depth)
        if flags:
            return None,None,depth,None,("local_boundary_pending",)
        counts,_,pending,noninteger,_=_cell_counts(epsilon,C,derivative,x,y,poles,**options)
        collisions=[p for edge in pending if (p:=_edge_zero(f,derivative,edge,position_tol,residual_tol)) is not None]
        if not collisions:
            break
        _,flags=_regularize_grid(epsilon,C,x,y,values,poles,position_tol,depth,collisions)
        if flags:
            return None,None,depth,None,("local_boundary_pending",)
    else:
        return None,None,depth,None,("local_boundary_pending",)
    if pending or noninteger or not np.all(np.isfinite(counts)):
        return None,None,depth,None,("local_count_pending",)
    if counts.sum()!=1 or np.any(counts<0):
        return None,None,depth,None,("local_count_inconsistent",)
    row,col=np.argwhere(counts==1)[0]
    child_x=(float(x[col]),float(x[col+1]))
    child_y=(float(y[row]),float(y[row+1]))
    root,residual=_refine_root(f,derivative,child_x,child_y,position_tol,residual_tol)
    if root is not None:
        return root,residual,depth,(child_x,child_y),()
    if remaining>1:
        return _locate_subcell(epsilon,C,f,derivative,child_x,child_y,poles,
                              position_tol,residual_tol,remaining-1,options,depth+1)
    return None,None,depth,(child_x,child_y),("one_zero_pending_location",)


def _root_cells(counts, x, y, poles, poles_known, f, derivative, position_tol, residual_tol,
                 *, epsilon=None,C=0.,local_refinements=0,options=None):
    cells, collisions = [], []
    for row, col in np.argwhere(counts != 0):
        xb = (float(x[col]), float(x[col + 1]))
        yb = (float(y[row]), float(y[row + 1]))
        count = int(counts[row, col]) if np.isfinite(counts[row, col]) else None
        pole_order = (sum(m for p, m in poles if xb[0] < p.real < xb[1]
                          and yb[0] < p.imag < yb[1]) if poles_known else None)
        root, residual = None, None
        depth,bounds,location_flags=0,None,()
        if count == 1:
            root, residual = _refine_root(f, derivative, xb, yb, position_tol, residual_tol)
            if root is None and poles_known and local_refinements:
                root,residual,depth,bounds,location_flags=_locate_subcell(
                    epsilon,C,f,derivative,xb,yb,poles,position_tol,residual_tol,
                    local_refinements,options)
            if root is not None and (np.any(np.abs(x - root.real) <= position_tol)
                                     or np.any(np.abs(y - root.imag) <= position_tol)):
                collisions.append(root)
        cells.append(RootCell(xb, yb, count, root, residual, pole_order,depth,bounds,location_flags))
    return tuple(cells), collisions


def _edge_zero(f, derivative, edge, position_tol, residual_tol):
    """Confirm a zero on an edge before moving its integration line."""
    for fraction in (0.5, 0.25, 0.75):
        z = edge.start+fraction*(edge.end-edge.start)
        for _ in range(30):
            try:
                value, slope = f(z), derivative(z)
                if not np.isfinite(value) or not np.isfinite(slope) or slope == 0:
                    break
                step = value/slope
            except (ValueError, ZeroDivisionError, FloatingPointError, OverflowError):
                break
            if abs(value) <= residual_tol and abs(step) <= position_tol:
                coordinate = (z-edge.start)/(edge.end-edge.start)
                if (-position_tol <= coordinate.real <= 1+position_tol
                        and abs(coordinate.imag)*abs(edge.end-edge.start) <= position_tol):
                    return z
                break
            z -= step
    return None


def find_epsilon_roots(
    epsilon, C: float, omega_max: float, *, real_bounds=None, imag_bounds=None,
    grid=(48, 12), refinements=3, grid_shift=0.23, poles=None, epsilon_prime=None,
    position_tol=1e-10, residual_tol=1e-9, edge_atol=1e-7, edge_rtol=1e-7,
    edge_max_panels=1024, integer_tol=1e-6, check_symmetry=True,
    symmetry_rtol=1e-7, local_refinements=3,
) -> SearchResult:
    """Search [-omega_max, omega_max] x [-omega_max/10, 0].

    Refine the entire same grid, even cells with zero previous count. Add
    known dielectric pole orders to winding counts. Require two consecutive
    parent/children count agreements for stability. Count > 1 denotes a
    cluster; count == 1 with no root needs further position refinement.
    Integrate each shared edge once, retaining its continuous phase turn.
    Check quadrature refinements without wrapping their differences. Pending
    edges and noninteger windings leave affected cell counts unresolved.
    poles=None reports NET WINDING with unknown zero counts. Set poles=()
    only for a known holomorphic dielectric. Negative imaginary-axis roots
    are valid roots, returned with all others.

    Confirmed zeros/poles on interior lines cause small line displacements
    and recounts. The rectangle is fixed; outer collisions are flagged.
    Check p <-> -p* against roots independently found on both sides; do not
    invent a missing partner. Symmetry diagnostics do not replace counts.
    """
    if not np.isfinite(omega_max) or omega_max <= 0:
        raise ValueError("omega_max must be positive and finite.")
    if not np.isfinite(C) or np.imag(C) != 0:
        raise ValueError("C must be real and finite.")
    if len(grid) != 2 or any(not isinstance(n, int) or n < 2 for n in grid):
        raise ValueError("grid must contain two integers >= 2.")
    if not isinstance(refinements, int) or refinements < 2:
        raise ValueError("Use at least two grid refinements.")
    if not -0.5 < grid_shift < 0.5:
        raise ValueError("grid_shift must lie between -0.5 and 0.5.")
    if any(not np.isfinite(t) or t <= 0 for t in (position_tol, residual_tol)):
        raise ValueError("Tolerances must be positive and finite.")
    if any(not np.isfinite(t) or t <= 0 for t in (edge_atol, integer_tol)):
        raise ValueError("Edge and integer tolerances must be positive and finite.")
    if integer_tol >= .25:
        raise ValueError("integer_tol must be less than 0.25 turns.")
    if any(not np.isfinite(t) or t < 0 for t in (edge_rtol, symmetry_rtol)):
        raise ValueError("Relative tolerances must be nonnegative and finite.")
    if not isinstance(edge_max_panels, int) or edge_max_panels < 4:
        raise ValueError("edge_max_panels must be an integer >= 4.")
    if not isinstance(local_refinements,int) or local_refinements<0:
        raise ValueError("local_refinements must be an integer >= 0.")
    poles_known = poles is not None
    poles = tuple((complex(p), m) for p, m in (() if poles is None else poles))
    if any(not np.isfinite(p) or not isinstance(m, int) or m < 1 for p, m in poles):
        raise ValueError("Each pole requires a finite position and positive integer order.")
    if len({p for p, _ in poles}) != len(poles):
        raise ValueError("List each dielectric pole once with its total order.")

    def initial_axis(bounds, n):
        lo, hi = bounds
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            raise ValueError("Bounds must be finite and increasing.")
        axis = np.linspace(lo, hi, n + 1)
        axis[1:-1] += grid_shift * (hi - lo) / n
        if np.any(np.diff(axis) <= 0):
            raise ValueError("Grid spacing is below floating-point resolution.")
        return axis

    x = initial_axis((-omega_max, omega_max) if real_bounds is None else real_bounds, grid[0])
    y = initial_axis((-omega_max / 10, 0) if imag_bounds is None else imag_bounds, grid[1])
    derivative = epsilon_prime or make_dielectric_derivative(epsilon,poles=poles,frequency_scale=omega_max)
    f = lambda z: complex(epsilon(z)) + C
    values = np.empty((len(y), len(x)), dtype=complex)
    totals, previous, consecutive_agreements = [], None, 0
    line_shifts, edge_flags, pending = [], (), ()
    noninteger = False
    parent_agreements=None
    for level in range(refinements + 1):
        # Evaluate one row at a time: no full-grid index/vertex temporaries.
        for row, yi in enumerate(y):
            cols = slice(1, None, 2) if level and row % 2 == 0 else slice(None)
            vertices = x[cols] + 1j * yi
            values[row, cols] = _evaluate(epsilon, C, vertices)
        shifts, edge_flags = _regularize_grid(
            epsilon, C, x, y, values, poles, position_tol, level)
        line_shifts.extend(shifts)
        if shifts:
            previous, consecutive_agreements = None, 0
        if edge_flags:
            return SearchResult((), tuple(totals), False, float("nan"),
                                (float(x[0]), float(x[-1])), (float(y[0]), float(y[-1])),
                                poles_known, edge_flags, grid_shift, tuple(line_shifts), tuple(grid), refinements)
        cache = None
        # Repair only confirmed edge singularities. Reuse integrals of all
        # unchanged edges on a same-grid retry after moving a line.
        for _ in range(5):
            counts, max_phase_step, pending, noninteger, cache = _cell_counts(
                epsilon, C, derivative, x, y, poles, atol=edge_atol, rtol=edge_rtol,
                max_panels=edge_max_panels, integer_tol=integer_tol, cache=cache)
            cells, collisions = _root_cells(counts, x, y, poles, poles_known, f,
                derivative, position_tol, residual_tol,epsilon=epsilon,C=C,
                local_refinements=local_refinements if level==refinements else 0,
                options=dict(atol=edge_atol,rtol=edge_rtol,max_panels=edge_max_panels,integer_tol=integer_tol))
            for edge in pending:
                zero = _edge_zero(f, derivative, edge, position_tol, residual_tol)
                if zero is not None:
                    collisions.append(zero)
            if not collisions:
                break
            shifts, edge_flags = _regularize_grid(
                epsilon, C, x, y, values, poles, position_tol, level, collisions)
            line_shifts.extend(shifts)
            if shifts:
                previous, consecutive_agreements = None, 0
            if edge_flags:
                break
        else:
            edge_flags = ("unresolved_refined_zero_on_grid_line",)
        totals.append(int(counts.sum()) if np.all(np.isfinite(counts)) else None)
        resolved = bool(not edge_flags and not pending and not noninteger and np.all(counts >= 0))
        if previous is not None:
            children = counts.reshape(len(y) // 2, 2, len(x) // 2, 2).sum(axis=(1, 3))
            matching=np.isfinite(children) & np.isfinite(previous) & (children==previous)
            agreements=np.repeat(np.repeat(np.where(matching,parent_agreements+1,0),2,axis=0),2,axis=1)
            consecutive_agreements = (consecutive_agreements + 1 if resolved and previous_resolved
                                      and np.array_equal(children, previous) else 0)
        else:
            agreements=np.zeros(counts.shape,dtype=int)
        if level < refinements:
            previous, previous_resolved = counts, resolved
            parent_agreements=agreements
            x, y = _refine_axis(x), _refine_axis(y)
            finer = np.empty((len(y), len(x)), dtype=complex)
            finer[::2, ::2] = values
            values = finer

    # Report unstable LOCAL counts as pending, even if global candidate
    # totals happen to agree. Do not expose their rounded candidates as zeros.
    unstable=(agreements<2) & np.isfinite(counts)
    if np.any(unstable):
        indexed={(np.searchsorted(y,c.imag_bounds[0]),np.searchsorted(x,c.real_bounds[0])):c for c in cells}
        for row,col in np.argwhere(unstable):
            key=(int(row),int(col))
            cell=indexed.get(key)
            if cell is not None:
                indexed[key]=replace(cell,count=None,root=None,residual=None,
                    location_flags=("unstable_cell_count",))
            else:
                xb=(float(x[col]),float(x[col+1]));yb=(float(y[row]),float(y[row+1]))
                order=sum(m for p,m in poles if xb[0]<p.real<xb[1] and yb[0]<p.imag<yb[1]) if poles_known else None
                indexed[key]=RootCell(xb,yb,None,None,None,order,location_flags=("unstable_cell_count",))
        cells=tuple(indexed[key] for key in sorted(indexed))
    flags = list(edge_flags) + ([] if poles_known else ["unknown_dielectric_pole_orders"])
    if np.any(unstable):
        flags.append("unstable_cell_counts")
    if pending:
        flags.append("pending_edge_quadrature")
    if noninteger:
        flags.append("noninteger_cell_winding")
    if any(c.status=="one_zero_pending_location" for c in cells):
        flags.append("one_zero_pending_location")
    if any(c.root is not None and abs(c.root.real) <= position_tol and c.root.imag < 0 for c in cells):
        flags.append("negative_imaginary_axis_root")
    roots = [c.root for c in cells if c.root is not None]
    pairs, axis, unpaired = pair_roots(roots, atol=position_tol, rtol=symmetry_rtol) if check_symmetry else ((), (), ())
    if unpaired:
        flags.append("incomplete_root_pairs")
    return SearchResult(tuple(cells), tuple(totals), consecutive_agreements >= 2 and not edge_flags, max_phase_step,
                        (float(x[0]), float(x[-1])), (float(y[0]), float(y[-1])),
                        poles_known, tuple(flags), grid_shift, tuple(line_shifts), tuple(grid), refinements,
                        pending, pairs, axis, unpaired, check_symmetry,poles,omega_max)
