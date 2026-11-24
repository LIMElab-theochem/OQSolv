# Root search and Fourier validation (developer checks)

`oqs_pcm.epsilon_roots` searches for zeros of `epsilon(z) + C` on one
rectangle with global grid refinement. `epsilon_roots_validation` checks
those roots against a separately integrated Fourier transform. Neither
module changes the solver kernel.

The callable must be the analytic continuation of the same dielectric
expression used on the real axis. It must be meromorphic on the chosen
sheet, with no branch cut crossing the rectangle or derivative stencils.
`DielectricModel.epsilon_complex(z)` provides this continuation for the
rational Debye/Lorentz model; `epsilon(omega)` keeps its real-frequency API.

## Search diagnostics

- Supply dielectric poles as `(location, order)` pairs. `poles=()` declares
  a holomorphic dielectric; `poles=None` means unknown orders. In the latter
  case `RootCell.count` is the net winding, `zero_count` is `None`, and the
  corresponding cells remain unresolved.
- Each oriented edge is integrated directly as
  `integral Im[(b-a)*epsilon_prime(a+s*(b-a))/(epsilon(a+s*(b-a))+C)] ds`.
  Shared edges are evaluated once, with opposite signs for adjacent cells.
  Their turns are never reduced to the principal argument interval.
  Adaptive 8/16-point Gauss-Legendre panels compare accumulated turns on
  1, 2 and 4 panels and subsequent subdivisions **without wrapping differences**.
  Endpoint phases are an auxiliary consistency check; their principal range
  never certifies a bound on the continuous turn. In particular, numerical
  agreement of finite quadratures is evidence, not an analytic error bound.
- `edge_atol`, `edge_rtol`, and `edge_max_panels` control edge integration.
  `integer_tol`, together with the summed edge error estimates, checks the counterclockwise cell sum divided by `2*pi`
  **before** rounding. Failed edge quadratures and noninteger windings leave
  `RootCell.count=None` and appear in `unresolved_cells`; affected totals are
  `None` in `counts_by_level`. `pending_edges` records endpoints, turn,
  estimated error and reason. `max_phase_step` now means the largest integrated
  edge turn magnitude; a value greater than pi is valid.
- Confirmed zeros or known poles on interior lines move that line by 1% of
  its nearest neighbor spacing. Unchanged edge integrals are reused on the
  same-grid retry. A failed quadrature alone never licenses moving a line.
  Only interior lines move; an outer collision is flagged for revised bounds.
- `line_shifts` records the axis, old/new coordinate, and refinement level.
  Moving a line resets the parent/children agreement history. At least two
  new consecutive agreements are needed for `stable=True`. Cells without
  two local parent/child agreements have `count=None` and flag
  `unstable_cell_counts`, even if candidate global totals agree.
- Simple roots must lie strictly inside their cells and meet residual and
  Newton-step tolerances, both evaluated at the candidate: `residual_tol`
  bounds dimensionless `abs(epsilon(p)+C)`; `position_tol` bounds the **full**
  correction `abs((epsilon(p)+C)/epsilon_prime(p))` in frequency units,
  irrespective of any damping used during iteration.
  `make_dielectric_derivative` scales the same four-point stencil to the
  local frequency and distance from known dielectric poles and checks `h`
  against `h/2`. A small derivative is not accepted solely through the
  absolute derivative tolerance if its uncertainty changes the Newton step
  appreciably. Negative-imaginary-axis roots are returned with the others.
- Newton starts at the center, then at four points 10% inward from the corners
  if needed. Steps leaving the cell are shortened in the same direction.
  During global refinement a failed locator is retried in the refined grid.
  At the final global level, `local_refinements` (default 3, 0 to disable)
  additionally bisects a one-zero cell and recounts its children before
  restarting Newton in the one-zero child. Internal edge collisions are
  repaired before recounting. `location_depth`, `location_bounds` and
  `location_flags` record this local search, without changing the parent
  count history. `pending_roots`/`one_zero_pending_location` means a counted
  zero remains unlocated; `pending_counts`/`count_pending` means its zero
  count is unresolved. These cases are distinct, even when counts are stable.
- The complete rectangle is searched. For a real causal response satisfying
  `epsilon(-z.conjugate())=epsilon(z).conjugate()`, pairing is checked from
  roots independently found on both sides. `pairs` retains the observed
  left root as a diagnostic; its `left` property reflects the right root
  exactly. `unpaired_roots` and `incomplete_root_pairs` flag missing partners.
  Axis roots appear separately, once. `check_symmetry=False` is available
  for generic meromorphic functions without this symmetry. Count stability
  is distinct from root refinement and pairing completeness.

## Fourier check

For each real `C != -1` and `t > 0`, the validator compares

```text
L_W = integral[-W,W] exp(-i*w*t) * (epsilon(w)-1)/(epsilon(w)+C) dw
R_D = -2*pi*i * sum exp(-i*p*t) * (-(1+C)/epsilon_prime(p))
```

Each simple lower-half-plane root enters once, including roots on the
negative imaginary axis. Duplicate candidates, unstable counts, unresolved
cells, and derivative/residual failures are explicit flags. The comparison
requires that `G` have no real-axis poles and that the closing arc vanish.
The rational dielectric tends to 1, providing the required asymptotic decay.

Quadrature uses adaptive 16/32-point Gauss-Legendre panels and supports complex
integrands directly, without an additional dependency. Its initial partition
is independent of the root list. Error estimates are numerical; narrow
features can require tighter tolerances and additional cutoff repetitions.

Every `W` is evaluated at both requested quadrature tolerances. The report
separates the tolerance change from the last cutoff change. The base rectangle,
a width-only expansion, a depth-only expansion and a combined expansion all
use the **same** final `L_W`. `W` never sets the root-search bounds. A failed
cutoff or quadrature check prevents treating a Fourier match as validated.
The expanded grids gain cells in the expanded direction, keeping their
initial spacings at least as fine as the base grid. Each report records the
actual grid size and number of refinements.

Run with the `[dielectric]` section of an existing TOML:

```bash
PYTHONPATH=src .venv/bin/python -m oqs_pcm.epsilon_roots_validation CONFIG.toml \
  --C 0 1 --t 1 0.2 --omega-max 7 \
  --cutoffs 40 80 160 --quadrature-tolerances 1e-6 1e-8 \
  --grid 48 12 --refinements 5 --output run/root_fourier_check.json
```

This is a diagnostic starting grid, not a guaranteed converged setting.
Increase refinement until the reported local counts stabilize and all needed
roots resolve. Frequencies and `W` are in Hartree; `t` is in inverse Hartree.
The default is the fast dielectric response. `--include-ir` additionally
includes Debye and infrared terms. `--real-bounds` and `--imag-bounds` override
the base rectangle. Smaller `t` reduces suppression of deep poles and may
require larger real-axis cutoffs. Reports preserve existing files.

JSON returns `L_W`, `R_D`, their complex difference and modulus, the number
of roots included, individual roots/residues, bounds, count history, shifts,
quadrature estimates, cutoff/tolerance changes and flags for every `C,t` pair.

## Paired no-Matsubara correction helper

`zero_temperature.prepare_pole_residues(epsilon, C, search)` requires a
stable search with known pole orders, no pending cells/edges and complete
pairs. Supply the same `epsilon_prime` callback if the search used a custom
derivative. The default reuses the search's local derivative settings,
including its recorded dielectric poles and frequency scale.
It computes `r=(1+C)/(2j*epsilon_prime(p)) = Res[K]/(2j)` only at the
right-hand representative, where `K=-(epsilon-1)/(epsilon+C)`. The companion
is exactly `-p.conjugate()` with residue `r.conjugate()`.

The returned immutable cache evaluates the debug approximation
`delta(omega)=-Im sum_pairs [r/(omega-p)-conj(r)/(omega+conj(p))]` once per
confirmed pair. It evaluates zero frequency directly; a complete pair must
cancel to numerical precision. Imaginary-axis poles are unsupported and raise
an explicit error; they are never omitted or assigned `sign(Re(p))=0`.
Partial or duplicate roots are rejected. `models.pcm_correction` substitutes
this real correction in the stationary coefficient. The imaginary kernel and
the existing dissipation term remain unchanged, so this approximation does not
remove Matsubara contributions from the entire complex kernel. See the
developer manual for integration and persistent per-mode cache details.

The water regression retains a continuous turn of approximately -3.257155 rad
where the endpoint argument is +3.026030 rad. Its neighboring cell counts
are `[0,1]`, preserving the total while correcting root ownership.

Run the focused tests with:

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/test_epsilon_roots.py tests/test_epsilon_roots_validation.py tests/test_zero_temperature.py
```
