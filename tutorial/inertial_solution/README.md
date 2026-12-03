# Exercise 3: solve the inertial reference

Purpose: calculate the inertial energies and states for all 172 electronic states, including the ground state, without running SS-pol or BO-sol.

From this folder, with the OQSolv environment active:

```bash
oqs-pcm run tutorial.toml --mode inertial
```

The energies and states are written to `output/inertial_diag172/newenergies.dat` and `newstates.dat`. Ground-state-shifted energies and their offset are written under `output/inertial_artifacts/`.

To also export potentials or dipoles in the inertial basis, set `write_inertial_potentials = true` or `write_inertial_dipoles = true` in `tutorial.toml` before running.

Copy the results and matching inputs to the next exercise:

```bash
mkdir -p ../solve_variants/inputs/inertial_diag172
cp output/inertial_diag172/newenergies.dat output/inertial_diag172/newstates.dat ../solve_variants/inputs/inertial_diag172/
cp inputs/* ../solve_variants/inputs/
cd ../solve_variants
```
