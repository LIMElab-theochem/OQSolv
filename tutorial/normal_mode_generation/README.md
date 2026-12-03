# Exercise 2: transform the potentials

Purpose: use the cavity basis from Exercise 1 to transform the potentials into
geometry modes. The electronic basis is still the frozen-solvent basis.

From this folder:

```bash
oqs-pcm run tutorial.toml --mode potential-modes
```

The transformed potential is written to `generated/ci_pot_normal_mode.inp`.
Copy the inputs and this result to Exercise 3:

```bash
mkdir -p ../inertial_solution/inputs
cp inputs/* ../inertial_solution/inputs/
cp generated/ci_pot_normal_mode.inp ../inertial_solution/inputs/
cd ../inertial_solution
```
