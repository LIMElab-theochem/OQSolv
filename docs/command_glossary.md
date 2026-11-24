# OQSolv Command Glossary

All commands below use the installed entry point. From a source checkout,
replace `oqs-pcm` with `python -m oqs_pcm.cli`.

## General help

```bash
oqs-pcm --help
oqs-pcm run --help
oqs-pcm estimate-memory --help
oqs-pcm figures --help
oqs-pcm postprocess --help
oqs-pcm prep-gamess --help
oqs-pcm xdip --help
```

## `run`

```bash
oqs-pcm run CONFIG.toml
```

Run the configured workflow; the default mode is `all`.

```bash
oqs-pcm run CONFIG.toml --mode cavity-basis
```

Build `Lambda.dat` and `Sm12T.dat` from `mat_SD.inp` and `cavity.inp`.

```bash
oqs-pcm run CONFIG.toml --mode potential-modes
oqs-pcm run CONFIG.toml --mode normal-modes
```

Build the normal-mode potential; both mode names are accepted.

```bash
oqs-pcm run CONFIG.toml --mode inertial
```

Build/load the normal-mode potential and solve only the complete inertial reference problem.

```bash
oqs-pcm run CONFIG.toml --mode solve
```

Run the configured OQS-PCM solver variants. Basis and potential regeneration
still follow the execution switches in the TOML.

For intermediate reuse of an inertial state cache when transformed artifacts
were not written, keep `potential_basis = "normal_mode"` in the TOML and run:

```bash
oqs-pcm run CONFIG.toml --mode solve --solve-inertial-basis --reuse-inertial-cache --no-build-cavity-mode-basis --no-build-potential-modes
```

This requires both `inertial_diag<N>/newenergies.dat` and
`inertial_diag<N>/newstates.dat`; the frozen normal-mode potential is
transformed in memory.

```bash
oqs-pcm run CONFIG.toml --mode all
```

Build requested inputs and run the configured solver in one invocation.

### Solver variants

Append `--variants` to `run` to select one or more variants:

```bash
oqs-pcm run CONFIG.toml --mode solve --variants ss_pol full_nodisp_nodiss full_nodiss full first_full first_full_nodisp_nodiss first_full_nodiss bo cutoff fit_cutoff
```

Variants are: `ss_pol` (SS-pol), `full_nodisp_nodiss`, `full_nodiss`, `full`,
`first_full`, `first_full_nodisp_nodiss`, `first_full_nodiss`, `bo` (BO-sol),
`cutoff`, and `fit_cutoff`.

On branch `extra_dispersion_no_matsubara`, frequency-dependent variants use a
debug approximation to the real stationary correction, including variants
without dissipation and without dispersion. It replaces the logarithmic
correction. The imaginary-kernel contribution, `K_d`, BO-sol, SS-pol and cavity
work retain their existing definitions. Pole preparation/caching is
controlled in TOML; the execution command is unchanged.

### Dielectric-root preparation and reuse

```bash
oqs-pcm run CONFIG.toml --mode solve --variants full_nodisp_nodiss full_nodiss full
```

Validate/reuse compatible optical-response roots, calculate missing entries,
then solve the selected frequency-dependent variants. This is the default
when `[zero_temperature].enabled = true` (also the default when omitted).

Share a root preparation between calculations through the TOML:

```toml
[zero_temperature]
cache_dir = "./shared_dielectric_roots"
```

```bash
oqs-pcm run CONFIG.toml --mode solve --variants full --diagonalization-states 10 --resolution-of-identity-states 50 --corrected-states 10
```

Reuse compatible roots while changing electronic state spaces, provided the
configured input contains at least 50 states. Root reuse is independent of
inertial-cache reuse. BO-sol, SS-pol, cutoff-only and inertial-only runs do
not require this root preparation.

The public root-only commands and strict cache-only policy are still a
[design proposal](root_modes_design.md), not available CLI options. For
existing Python validation entry points, see the
[root-validation guide](epsilon_roots_validation.md).

### `run` overrides

```bash
oqs-pcm run CONFIG.toml --output-dir DIR --normal-mode-potential FILE --inertial-normal-mode-potential FILE --inertial-energy FILE --inertial-energy-offset FILE --inertial-dipoles FILE --sm12t FILE --lambda-file FILE --dipoles FILE
```

Override paths without editing the TOML.

For a complete inertial-input reuse run, provide the pre-transformed potential
and shifted energy paths; add the offset for absolute levels and the dipole
path for direct inertial-basis spectra:

```bash
oqs-pcm run CONFIG.toml --mode solve --potential-basis normal_mode_inertial --inertial-normal-mode-potential ci_pot_normal_mode_inertial.inp --inertial-energy ci_energy_inertial.inp --inertial-energy-offset ci_energy_inertial_offset.inp --inertial-dipoles ci_mut_inertial.inp --reuse-inertial-cache
```

The energy file is already in Hartree and includes the zeroed ground state; the
offset file is needed for absolute level energies.
The potential is not rotated again, and `newstates.dat` is not needed.  With
no explicit `--dipoles` override, postprocessing automatically uses
`--inertial-dipoles` when cache reuse is enabled.

```bash
oqs-pcm run CONFIG.toml --selected-states 1 5 --diagonalization-states 2 --resolution-of-identity-states 2 --corrected-states 2
```

Override selected one-based states and the three solver-space sizes.

```bash
oqs-pcm run CONFIG.toml --potential-basis frozen
oqs-pcm run CONFIG.toml --potential-basis normal_mode
oqs-pcm run CONFIG.toml --potential-basis normal_mode_inertial
```

Choose frozen, generated normal-mode, or already transformed inertial normal-mode potentials.
The frozen-coordinate route is a developer validation option. Frequency-dependent
calculations on that route require `[zero_temperature].enabled = false`, because
the additive correction uses geometry-mode channels.

Each execution switch accepts both forms, `--OPTION` and `--no-OPTION`:
`build-cavity-mode-basis`, `build-potential-modes`, `solve-inertial-basis`,
`reuse-inertial-cache`, `write-inertial-potentials`, and
`write-inertial-dipoles`.

## `estimate-memory`

```bash
oqs-pcm estimate-memory CONFIG.toml
```

Estimate dense-array memory and normal-mode text-output disk requirements without running.

## `postprocess`

```bash
oqs-pcm postprocess CONFIG.toml
```

Generate level, spectrum, and configured convergence tables from solver outputs.

```bash
oqs-pcm postprocess CONFIG.toml --output-dir DIR --solver-output-dir DIR --dipoles FILE --inertial-dipoles FILE --inertial-energy-offset FILE --dipole-basis frozen --delta-scf VALUE
```

Override output, solver, dipole, inertial-cache dipole, basis, and external
SCF-shift inputs.

```bash
oqs-pcm postprocess CONFIG.toml --dipole-basis inertial --selected-states 1 5
```

Use a complete inertial dipole tensor and restrict postprocessed dipoles to selected states.

```bash
oqs-pcm postprocess CONFIG.toml --skip-levels --skip-spectra
oqs-pcm postprocess CONFIG.toml --convergence-root 50 DIR50 --convergence-root 321 DIR321
```

Skip either table family and/or add total-state/output-root pairs for convergence tables.

## `figures`

```bash
oqs-pcm figures levels DATA_DIR FIGURE_DIR
oqs-pcm figures spectra DATA_DIR FIGURE_DIR
oqs-pcm figures cutoff DATA_DIR FIGURE_DIR
oqs-pcm figures convergence DATA_DIR FIGURE_DIR
oqs-pcm figures all DATA_DIR FIGURE_DIR --fontsize 12
```

Render one figure family or all families from postprocessed tables.

## `prep-gamess`

```bash
oqs-pcm prep-gamess GAMESS.log --ci-energy ci_energy.inp --ci-pot ci_pot.inp --reference-ci-mut ci_mut_reference.inp
```

Extract any requested CI energies, PCM potential block, and diagnostic GS--ES dipoles.

## `xdip` / `complete-dipoles`

```bash
oqs-pcm xdip --ao-dipoles AO.npy --mo-coefficients MO.npy --x-amplitudes X.npy --y-amplitudes Y.npy --n-occupied N --n-frozen-occupied N --nuclear-dipole MUX MUY MUZ --output ci_mut.inp
```

Construct a completed state/transition dipole file from NumPy ingredients.

```bash
oqs-pcm complete-dipoles --ao-dipoles AO.npy --mo-coefficients MO.npy --x-amplitudes X.npy --y-amplitudes Y.npy --n-occupied N --nuclear-dipole MUX MUY MUZ --output ci_mut.inp --reference-ci-mut ci_mut_reference.inp
```

Use the alias and optionally compare GS--ES transitions with a reference file.
