# Exercise 1: build the cavity basis

Purpose: generate `Lambda.dat` and `Sm12T.dat` from the cavity and BEM matrices.
The five source files for the complete tutorial are supplied in `inputs/`.

From this folder, with the OQSolv environment active:

```bash
oqs-pcm run tutorial.toml --mode cavity-basis
```

Results are written to `generated/`. Copy the source inputs and generated basis
to Exercise 2:

```bash
mkdir -p ../normal_mode_generation/inputs
cp inputs/* ../normal_mode_generation/inputs/
cp generated/Sm12T.dat generated/Lambda.dat ../normal_mode_generation/inputs/
cd ../normal_mode_generation
```
