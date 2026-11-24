# User Manual

## What This Program Does

OQSolv is a command-line tool for running OQS-PCM(omega) calculations and the
related approximation schemes supported by the package.

The program can:

- build the PCM normal-mode potential used by the solver
- run the configured OQS-PCM and approximation variants
- postprocess raw solver outputs into figure-ready tables
- render figures from those tables

Useful terminology:

- `frozen-solvent basis`: basis obtained from the external frozen-solvent
  calculation
- `inertial-solvent basis`: basis after the inertial part of the solvent
  polarization has been incorporated
- `dynamic response`: fast, frequency-dependent solvent electronic response
  used in the OQS correction

## Before You Start

You need:

- Python 3.11 or newer
- the input files referenced in `example_config.toml`
- permission to read those files and write into an output directory

## Installation

For a robust Linux installation from a machine with no prepared Python
environment, follow the [Linux Installation Guide](installation_linux.md).

The minimal commands after Python 3.11 and `python3-venv` are available are:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e .
```

## Configuration

Copy `example_config.toml` and edit the file paths.

Important fields:

- `paths.ci_potential`: input used to build the normal-mode potential
- `paths.normal_mode_potential`: output file for the transformed potential, and later input for the solver
- `paths.ci_energy`: CI energies file for the generated and intermediate
  routes; it may be omitted only for the complete direct inertial-input route
- `paths.inertial_normal_mode_potential`: optional complete normal-mode
  potential already transformed to the inertial basis
- `paths.inertial_energy`: optional complete inertial energy vector in Hartree,
  including the ground state shifted to zero
- `paths.inertial_energy_offset`: one-line inertial ground-state energy relative
  to the frozen reference; required for absolute levels in the direct route
- `paths.inertial_dipoles`: optional complete state/transition dipole tensor
  already expressed in the inertial basis
- `paths.sm12t`: normal-mode transformation matrix
- `paths.lambda_file`: `Lambda.dat`
- `paths.output_dir`: directory for solver results

About `problem.nsts`:

- you set this explicitly in the config
- it should match the number of states implied by your input files
- it includes the ground state, so the number of excited states is
  `problem.nsts - 1`

Other run parameters:

- `problem.diagonalization_states`: size of the Hamiltonian you explicitly
  diagonalize
- `problem.resolution_of_identity_states`: size of the RI space used in the sum
  over intermediate states
- `problem.corrected_states`: number of solvated states you actually correct

These must satisfy:

- `resolution_of_identity_states` cannot be smaller than
  `diagonalization_states`
- `corrected_states` cannot be larger than `diagonalization_states`
- neither can exceed `nsts`

Execution switches:

- `build_cavity_mode_basis`:
  rebuild `Lambda.dat` and `Sm12T.dat` from `mat_SD.inp` and `cavity.inp`
  using the Eq. 22/24 transformation convention. It defaults to `true` when
  omitted. Set it to `false` only when reusing a validated pair of basis files.
- `build_potential_modes`:
  rebuild `ci_pot_normal_mode.inp`
- `solve_inertial_basis`:
  solve and use the inertial basis before running downstream variants such as
  `ss_pol`, `full`, `bo`, `cutoff`, and `fit_cutoff`
- `reuse_inertial_cache`:
  reuse an existing inertial calculation instead of recomputing it.  There are
  two reuse modes; the complete direct-input mode is described below, while
  the intermediate mode reuses `newenergies.dat` and `newstates.dat` and
  transforms the available frozen normal-mode data in memory.
- `write_inertial_potentials` and `write_inertial_dipoles`:
  opt-in exports of complete potential and dipole tensors in the inertial basis;
  both default to `false`

Practical rule:

- you may skip the normal-mode rebuild and still recompute the inertial basis
- for direct complete-input reuse, set `build_cavity_mode_basis = false`,
  `build_potential_modes = false`, `solve_inertial_basis = true`, and
  `reuse_inertial_cache = true`
- when `paths.inertial_dipoles` is provided on that route, postprocessing uses
  it directly as an inertial-basis tensor; it does not transform it again
- `fit_cutoff` follows the same basis-choice rule as `cutoff`; it differs only
  by using `[problem].fit_epsilon` and `[problem].fit_cutoff`

### Inertial-basis artifacts

When `solve_inertial_basis = true`, OQSolv always writes the small shifted
energy artifact below `[paths].output_dir/inertial_artifacts/`:

- `ci_energy_inertial.inp`: the complete inertial energy vector in Hartree,
  shifted so that the ground-state entry is zero
- `ci_energy_inertial_offset.inp`: one-line ground-state energy of the
  unshifted inertial reference relative to the frozen ground-state reference

The following complete-basis artifacts are large and remain opt-in:

- `ci_pot_inertial.inp` and `ci_pot_normal_mode_inertial.inp` when
  `write_inertial_potentials = true`
- `ci_mut_inertial.inp` when `write_inertial_dipoles = true`

These files contain the full `N x N` basis used by the run. They are not reduced
when `problem.selected_states` is set; state selection is applied only to the
subsequent solver or postprocessing calculation.

### Three inertial workflows

OQSolv supports three deliberately distinct workflows:

1. **New inertial calculation.** Use `potential_basis = "normal_mode"` with
   `solve_inertial_basis = true`. OQSolv builds or reads
   `ci_pot_normal_mode.inp`, solves the inertial reference problem, and writes
   `newenergies.dat`, `newstates.dat`, and the shifted
   `ci_energy_inertial.inp`. Set `write_inertial_potentials = true` and/or
   `write_inertial_dipoles = true` if those complete artifacts will be reused.

2. **Intermediate cache reuse.** This is for a calculation that has
   `newenergies.dat` and `newstates.dat` but did not write the transformed
   potential or dipoles. Keep `potential_basis = "normal_mode"`, set
   `reuse_inertial_cache = true`, and provide the frozen normal-mode potential.
   OQSolv loads both cache files, transforms the potential in memory, and can
   transform frozen dipoles during postprocessing. It can also regenerate the
   inertial artifacts by enabling the two export switches. Both cache files are
   required; `newstates.dat` alone is insufficient.

3. **Direct complete-input reuse.** Use
   `potential_basis = "normal_mode_inertial"` with
   `reuse_inertial_cache = true`, and provide
   `paths.inertial_normal_mode_potential` and `paths.inertial_energy`. The
   latter must be the shifted `ci_energy_inertial.inp`. For absolute level
   energies and convergence tables, also provide
   `paths.inertial_energy_offset`, generated alongside it. This route does not
   read `ci_energy.inp`, `newenergies.dat`, or `newstates.dat`, and never
   rotates the supplied potential again. To postprocess oscillator strengths
   without a state-cache transformation, also provide
   `paths.inertial_dipoles`; it is selected automatically unless an explicit
   dipole file is supplied.

The generated route is the default. Direct reuse is not available merely
because an inertial solve was performed: the required complete artifacts must
first have been written.

## Input Files

Minimal format summary:

- `ci_energy.inp`:
  whitespace-separated numeric table whose last column contains excitation
  energies in eV
- `ci_energy_inertial.inp` (when used through `paths.inertial_energy`):
  one atomic-unit energy per state, including the ground state at zero; it is
  already the inertial reference vector and is not converted or prepended
- `ci_energy_inertial_offset.inp` (when used through
  `paths.inertial_energy_offset`): one atomic-unit value restoring the
  inertial ground-state reference relative to frozen energies
- `ci_pot_normal_mode_inertial.inp` (when used through
  `paths.inertial_normal_mode_potential`): complete normal-mode potential in
  the inertial basis; it is loaded without a second transformation
- `ci_mut_inertial.inp` (when used through `paths.inertial_dipoles`): complete
  state/transition dipole tensor in the inertial basis
- PCM `ci_pot.inp`:
  text file containing state/transition electrostatic potentials on PCM cavity
  tesserae
- Completed `ci_mut.inp`:
  text file containing general state/transition electric dipole moments.  It is
  used by OQS-Onsager coupling and by oscillator-strength postprocessing for
  OQS-PCM and OQS-Onsager.
- `Sm12T.dat`:
  numeric transformation matrix for the PCM normal-mode step
- `Lambda.dat`:
  PCM cavity-eigenvalue table

Practical notes:

- `ci_energy.inp` contains excitation energies only, so the program treats the
  ground-state reference energy separately.
- `ci_pot.inp` contains state and transition electrostatic potentials on the
  PCM cavity tesserae.
- `ci_mut.inp` contains completed state and transition electric dipole
  moments.
- `Sm12T.dat` and `Lambda.dat` are the PCM cavity-mode transformation and
  eigenvalue inputs used to build the normal-mode potential.

## Commands

For a compact, exhaustive list of CLI commands, modes, variants, and options,
see [OQSolv Command Glossary](command_glossary.md).

Build only the normal-mode potential:

```bash
oqs-pcm run my_config.toml --mode potential-modes
```

Run only the OQS-PCM solver:

```bash
oqs-pcm run my_config.toml --mode solve
```

Run both steps:

```bash
oqs-pcm run my_config.toml --mode all
```

Estimate memory and disk use before a large run:

```bash
oqs-pcm estimate-memory my_config.toml
```

For large PCM systems, run this before `--mode potential-modes` or `--mode all`.
OQSolv will also perform the same safety checks automatically before allocating
the dense normal-mode potential arrays or writing the large normal-mode
potential text file.

### Frequency-dependent stationary correction

The `extra_dispersion_no_matsubara` branch is a debug approximation to the
real stationary correction. For each geometry mode it uses
`C_i=(2*pi+Lambda_i)/(2*pi-Lambda_i)`, finds the roots of `epsilon(z)+C_i`,
and evaluates the geometry/material pole sum
`Delta_i_no_mats(omega)=-Im[sum_p sign(Re(p))*r_ip/(omega-p)]`.
This replaces the logarithmic `Delta_i` term in the real stationary
coefficient; it is not added on top of it. Poles on or numerically
indistinguishable from the negative imaginary axis are reported as unsupported
and stop the run. The existing imaginary-kernel contribution and dissipation
are unchanged; this branch does not remove Matsubara contributions from the
entire complex kernel.

The approximation enters `full`, `full_nodiss`, `full_nodisp_nodiss` and their
first-iteration variants. It does not redefine `K_d`: BO-sol, SS-pol, the
inertial reference and cavity work remain unchanged. `cutoff` and `fit_cutoff`
retain their existing optical-kernel treatment. Static-only calculations do
not prepare dielectric roots.

```toml
[zero_temperature]
enabled = true
# omega_max = 7.0       # Hartree; omitted means automatic bounds.
# cache_dir = "./poles" # Optional shared pole cache across solver runs.
grid_real = 72
grid_imag = 12
refinements = 3
max_refinements = 5
```

The fast dielectric response excludes Debye and infrared terms, as in the
existing dynamic PCM calculation. Preparation searches every geometry mode
and confirms symmetric pole pairs. Unresolved modes or unsupported
imaginary-axis poles stop the run with a diagnostic; no partial pole sum is
used.
The default cache is `output_dir/zero_temperature/`. Its keys include the
mode constant, dielectric parameters, numerical settings and implementation;
each run writes a separate mode manifest. A shared `cache_dir` therefore
does not reuse roots from a different dielectric or cavity mode by mistake.
Use `enabled = false` only when explicitly comparing against the formulation
without the additional contribution. Generated normal-mode or inertial
normal-mode potentials are required for the correction.

#### Preparation and reuse in the current command interface

Run the frequency-dependent variants with the normal solver command:

```bash
oqs-pcm run my_calculation.toml --mode solve --variants full_nodisp_nodiss full_nodiss full
```

OQSolv first validates and reuses compatible pole files in `cache_dir`, then
calculates missing entries. This happens automatically with the default
`enabled = true`; no separate preparation command is required. A failed or
incomplete mode stops the run before the electronic iteration starts.

For subsequent calculations, point to the existing root directory:

```toml
[zero_temperature]
cache_dir = "./shared_dielectric_roots"
```

Keep this setting in each TOML that should share the roots. Reuse requires
compatible `C_i`, dielectric parameters, response selection, numerical settings
and numerical implementation. Different RI sizes, diagonalization sizes or
numbers of corrected electronic states can reuse the same compatible roots.
The root directory does not replace the molecular potential, energies or
inertial-state inputs needed by the solver. It is also distinct from
`reuse_inertial_cache` and the inertial artifact directory.

Each root file stores validated pole/residue data and the search diagnostic.
Each preparation writes a new `modes_*.json` manifest mapping geometry modes,
their actual `Lambda_i` and `C_i`, and the files used. Existing compatible
entries need not be recalculated after changing electronic state spaces.

The current public CLI prepares roots as part of the solver. It does not yet
provide a root-only command for a user-specified `C` or a standalone preparation
of all cavity modes. Likewise, the rational-reconstruction PDFs used for
validation are not generated automatically by `run`; the existing developer
validation tools are described separately in
[Root search and validation](epsilon_roots_validation.md).

Render all integrated figures from a directory of figure-ready text files:

```bash
oqs-pcm figures all /path/to/figure_tables /path/to/output_figures
```

Generate the figure-ready text files from OQSolv solver outputs:

```bash
oqs-pcm postprocess my_config.toml
```

The `postprocess` command reads `newenergies.dat` and `newstates.dat` from the
solver output directories, applies the internally computed reference
polarization shift `ww`, applies the external `delta_scf` shift from the TOML
file, and writes the reduced text tables consumed by the figure commands.

The corresponding TOML section is:

```toml
[postprocess]
output_dir = "./figure_tables"
dipoles = "ci_mut.inp"
dipole_basis = "frozen" # use "inertial" for ci_mut_inertial.inp
delta_scf = -0.0063860537
# Optional: "hermitian" or "complex_symmetric".
# If omitted, OQSolv chooses the appropriate default for each solver branch.
# oscillator_strength_mode = "complex_symmetric"
```

`ww` is not a user option because it must remain coherent with the PCM kernel
and normal-mode potential used by the current run.

`delta_scf` follows the calculation convention:

```text
delta_scf = <Psi|H(0) + V/2|Psi>_solvent - <Psi|H(0)|Psi>_gas
```

It must be taken from the in-solvent and in-vacuo electronic-structure
calculations. OQSolv does not infer it from `newenergies.dat`.

Set `postprocess.dipole_basis = "inertial"` when an explicitly selected
`dipoles` file already contains the complete dipole tensor in the inertial
basis. OQSolv then uses it directly and does not apply the inertial-state
transformation again. Leave the default `"frozen"` when the dipoles are in the
original frozen-solvent basis. On the complete-input reuse route, omit the
postprocess `dipoles` override and set `paths.inertial_dipoles`; OQSolv selects
that inertial file automatically.

For direct inertial-input reuse, `ci_energy_inertial.inp` defines the inertial
ground state as zero. Transition energies and oscillator strengths are
unchanged by this choice, but absolute level energies require
`paths.inertial_energy_offset`, which is added together with `ww` and
`delta_scf`. The offset is obtained from the unshifted inertial
`newenergies.dat`; it must not be inferred from the shifted excitation file.

`oscillator_strength_mode` controls how oscillator strengths are evaluated from
the solved states. Leave it unset for normal use: OQSolv uses the
complex-symmetric expression for dissipative full OQS-PCM spectra and the
Hermitian expression for BO-sol, SS-pol, cutoff, and fit-cutoff spectra. Set it
explicitly only when comparing against legacy tables or testing a specific
postprocessing convention.

## Resource Safety

Large PCM jobs can require several dense arrays with shape roughly
`nsts x nsts x nts`, where `nsts` is the total number of electronic states and
`nts` is the number of PCM tesserae. They can also write multi-GB
`ci_pot_normal_mode.inp` files. Configure safety limits in TOML:

```toml
[safety]
max_memory_gb = 24.0
min_available_memory_gb = 4.0
memory_safety_factor = 2.5
min_free_disk_gb = 4.0
disk_safety_factor = 1.25
```

`max_memory_gb` is also installed as a process address-space limit on supported
systems. This is meant to fail the OQSolv process before the operating system
becomes unstable. `min_free_disk_gb` prevents large text-output stages from
starting if they are expected to leave too little free disk space.

Render one figure family only:

```bash
oqs-pcm figures levels /path/to/figure_tables /path/to/output_figures
```

## Output

All text outputs are written in atomic units unless the file format naturally
stores a dimensionless quantity.

The solver writes one directory per model variant inside `output_dir`.

Each result directory contains:

- `newenergies.dat`: solvated energies for the corrected states, in atomic
  units
- `newstates.dat`: expansion coefficients of the solvated states in the chosen
  reference basis. For complex-symmetric full OQS-PCM runs these are right
  eigenvectors with the standard numerical normalization used by the
  diagonalizer, not c-product-normalized states. OQSolv applies the needed
  c-product normalization internally when computing complex-symmetric
  oscillator strengths.

During long state-specific OQS runs, the same directory is updated after each
completed corrected state with monitoring files:

- `newenergies_partial.dat`: energies for the corrected states completed so far
- `newstates_partial.dat`: state coefficients for the corrected states
  completed so far
- `progress.json`: number of completed corrected states and the requested total

These files let you inspect a long calculation before it finishes. They are not
yet used for automatic restart; final `newenergies.dat` and `newstates.dat`
remain the canonical completed outputs.

The postprocessing command writes reduced table files such as:

- level/free-energy tables: `ensspol.txt`, `encorr1.txt`, `encorr2.txt`,
  `en.txt`, `enbo.txt`
- spectra tables: `sspol.txt`, `full.txt`, `bo.txt`, `cut.txt`, `fit.txt`
- GS solvation free energy tables: `GSsolfull.txt`, `GSsolcut.txt`,
  `GSsolfit.txt`, `GSsolbo.txt`

Interpretation of the table families:

- `en*.txt`: free energies in solution, one value per state, in atomic units
- `bo.txt`, `full.txt`, `sspol.txt`, `cut.txt`, `fit.txt`: ordered pairs
  containing excitation energy and oscillator strength for each state, in
  atomic units
- `GSsol*.txt`: two-column `GS solvation free energy` tables whose first column
  is the total number of states and whose second column is the ground-state
  solvation free energy, in atomic units

## Notes

- The current version is designed to be used in stages: build inputs, solve,
  postprocess, then render figures.
- The solver output tables are intentionally plain text so they can be inspected
  and archived easily.
- The developer manual gives the scientific and architectural rationale behind
  the implementation choices.
