# Exercise 4: solve in the inertial basis

First complete [the inertial exercise](../inertial_solution/README.md) and its
copy step. In a terminal with the OQSolv environment active:

```bash
cd "$HOME/OQSolv/tutorial/solve_variants"
test -s inputs/inertial_diag172/newenergies.dat && test -s inputs/inertial_diag172/newstates.dat && oqs-pcm run tutorial.toml --mode solve --variants bo ss_pol
```

The `test` checks prevent this tutorial command from silently calculating a
missing cache. OQSolv itself can calculate one when absent.

The input potentials and dipoles still use the frozen electronic basis.
`solve_inertial_basis = true` makes the solver use the inertial basis;
`reuse_inertial_cache = true` loads the previously computed energies and states
and transforms the input internally. `inertial_cache_dir = "inputs"` is the
parent of `inertial_diag172`, not that subdirectory itself. Geometry-mode input
alone does not mean inertial electronic input.

The calculation uses 172 states for the resolution of identity, 50 for
diagonalization, and reports ten corrected levels including the ground state.
Outputs are placed in `output/`.

After BO-sol and SS-pol, run the frequency-dependent approximations:

```bash
oqs-pcm run tutorial.toml --mode solve --variants full_nodisp_nodiss full_nodiss full
```

These select the nondispersive/nondissipative, nondissipative, and full variants,
respectively. Both commands use the same inertial reference. Repeating a variant
writes its results to the same output location.
