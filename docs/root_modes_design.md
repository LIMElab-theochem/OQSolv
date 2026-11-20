# Root-mode interface proposal

Status: **design for discussion; the commands and options marked proposed
below are not implemented.** Existing automatic preparation and `cache_dir`
reuse are documented in the user manual. This document proposes how to expose
the already tested components without coupling dielectric preparation to an
electronic solve.

## Public operations

| Operation | Proposed command | Required scientific inputs | Main outputs |
|---|---|---|---|
| Inspect specified constants | `oqs-pcm roots dielectric.toml --C 0 1 --output-dir check_roots` | Dielectric parameters and optional search settings | One two-panel PDF per C, roots, analytic fit poles, discrepancy metrics and curve data |
| Prepare a cavity's constants | `oqs-pcm roots calculation.toml --cavity-modes --output-dir cavity_roots` | Dielectric and validated Lambda, or cavity matrices needed to build Lambda | A complete per-mode manifest and reusable pole/residue cache |
| Solve normally | Existing `oqs-pcm run calculation.toml --mode solve --variants full` | Normal molecular and dielectric inputs | Electronic states and energies; automatic compatible root reuse/preparation |

`--C` and `--cavity-modes` would be mutually exclusive. Use the same `roots`
command for both scopes; avoid a second independent numerical implementation.

## Specified-C diagnostics

- Accept a minimal TOML containing `[dielectric]` and optional search settings.
  A complete calculation TOML is also accepted. Do not require `paths`,
  electronic state counts, energies, potentials or a cavity for this operation.
- C is a user-provided real constant. It is not interpreted as a raw Lambda.
  C=-1 requires a different asymptotic reconstruction and is rejected explicitly.
- Default to the fast optical response used downstream. Proposed `--include-ir`
  additionally selects Debye and infrared terms for a complete-fit diagnostic.
- Generate the PDF by default: real and imaginary parts of epsilon+C, direct
  and reconstructed curves, C and frequency units, expected/found zero counts,
  maximum absolute error and its frequency. Include a Debye-region inset when
  appropriate. Save JSON metadata and TSV curve/root data beside the PDF.
- Use only actual observations from both sides for reconstruction. Report
  unresolved cells, missing partners and incomplete domain coverage. Valid
  imaginary-axis zeros enter once. No missing roots are supplied by symmetry.
- Complete fits may require documented zoom rectangles. Deduplicate repeated
  observations without adding unobserved roots or changing multiplicities.

## Cavity preparation without an electronic solve

- Read each actual Lambda and form C_i=(2*pi+Lambda_i)/(2*pi-Lambda_i).
  Respect the existing cavity-basis construction/reuse choice; if construction
  is requested, regenerate Lambda and Sm12T together from mat_SD and cavity.
- Prepare all geometry modes, independently of the electronic RI, corrected
  state count or diagonalization dimension. Do not read potential/dipole files
  or solve the inertial reference.
- Use the same optical response and cache schema as automatic preparation.
  Complete-response diagnostics do not become production optical caches.
- Put directly consumable cache files and the mode manifest in `output-dir`.
  A downstream TOML can then set `[zero_temperature].cache_dir` to that same
  directory; it need not know an internal nested filename convention.
- Do not create hundreds of PDFs by default. A proposed `--plot-modes` list
  could request diagnostics for selected one-based geometry-mode indices.
- Record partial preparation and failed modes. Preserve compatible entries
  so that preparation can resume; never pass an incomplete required mode to
  the electronic solver.

## Downstream preparation policies

Existing behavior is **automatic**: reuse compatible entries, calculate missing
ones and then solve. Preserve this default for all six dielectric-dependent
variants; static/inertial/cutoff-only calculations do not need root preparation.

Proposed addition: `cache_policy = "require"` alongside default `"auto"` in
`[zero_temperature]`. Under `require`, validate that every needed mode already
has a compatible cache, stop if any is missing/incompatible, and perform no
root search. This makes an explicitly separated preparation/solve workflow
computationally predictable. The policy does not disable Delta or redefine K_d.

Illustrative, **proposed** split workflow:

```bash
oqs-pcm roots calculation.toml --cavity-modes --output-dir cavity_roots
oqs-pcm run calculation.toml --mode solve --variants full_nodisp_nodiss full_nodiss full
```

The second command already exists. Its TOML points `cache_dir` to `cavity_roots`;
the optional proposed `cache_policy = "require"` would forbid new root searches.
Without that new option, existing automatic reuse already handles compatible
files in the specified directory.

## Documentation and acceptance criteria

- README: purpose, three operations, default automatic preparation and links.
- User manual: required input subsets, commands, artifacts, optical/full response
  selection, examples for reuse and clearly explained incomplete diagnostics.
- Developer manual: shared numerical entry points, config loaders, cache identity,
  raw-root versus paired-residue representations, and stage boundaries.
- Command glossary: only executable commands after implementation.
- CLI tests must cover minimal dielectric input, no electronic I/O during
  preparation, PDF/JSON/TSV creation, user-C selection and cavity-mode selection,
  compatible cache reuse and strict rejection of incomplete caches.
- Scientific regressions retain the water-edge winding, optical/full-water
  rational reconstruction and the independently reconstructed DL Hamiltonians.
