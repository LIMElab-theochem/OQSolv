# OQSolv HCl tutorial

## Installation on the host

Run these commands in a Bash terminal on the Linux computer where you will run
the calculations. The examples assume the repository and supplied tutorial are
in `~/OQSolv`. If you placed them elsewhere, change that path consistently.

### 1. Install prerequisites

On Debian/Ubuntu, install the following packages (administrator access is
needed only for this step):

```bash
sudo apt update
sudo apt install python3 python3-venv python3-pip build-essential
python3 --version
```

Python **3.11 or newer** is required. If the default Python is older, install a
supported Python version before continuing and use that interpreter to create
the environment. For example, Python 3.12 may also require the distribution's
`python3.12-venv` package.

### 2. Locate OQSolv and the tutorial

If you already have the supplied OQSolv folder, use it:

```bash
cd "$HOME/OQSolv"
ls pyproject.toml tutorial/README.md
```

Git is unnecessary if you downloaded the repository archive or already have
the supplied folder. Only for a new Git clone, install Git and clone:

```bash
sudo apt install git
git clone https://github.com/LIMElab-theochem/OQSolv.git "$HOME/OQSolv"
```

Do not clone over an existing directory. The five essential source files are
included once, in `tutorial/cavity_basis/inputs/`. Later exercises use files
copied from the previous step. No separate data download or extraction is
needed.

### 3. Create and activate the environment

Create this environment on the host itself; do not copy a container's Python
environment. From the repository directory:

```bash
cd "$HOME/OQSolv"
python3 -m venv .venv-host
source .venv-host/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e .
```

The final command installs OQSolv and its Python dependencies and registers
`oqs-pcm`. Installation needs network access to download dependencies. Keep the
repository in place because this editable installation uses its source files.
Deleting `.venv-host` removes the environment, not the source or calculation
data; repeat this step to recreate it.

### 4. Verify installation

```bash
command -v python
command -v oqs-pcm
python -m pip check
python -c "import numpy, matplotlib, sympy, oqs_pcm; print('Imports OK')"
oqs-pcm --help
oqs-pcm run --help
```

Both executable paths should point inside `~/OQSolv/.venv-host/bin`.
`pip check` should report no broken requirements. These checks verify the
installation; they do not validate the scientific inputs or calculations.

### 5. Start the exercises

With the environment active, use the standard commands in each exercise README.
For example:

```bash
cd "$HOME/OQSolv/tutorial/cavity_basis"
oqs-pcm run tutorial.toml --mode cavity-basis
```

Run from the exercise directory so relative input paths resolve correctly.
The command syntax is unchanged by the virtual environment: no `PYTHONPATH`
setting or alternative Python invocation is needed.

### Returning in a new terminal

Installation is performed once. Activate the existing environment in each new
terminal before running any exercise:

```bash
source "$HOME/OQSolv/.venv-host/bin/activate"
cd "$HOME/OQSolv/tutorial/cavity_basis"
oqs-pcm run tutorial.toml --mode cavity-basis
```

Activation works from any directory. You can then run `oqs-pcm` anywhere with
the appropriate input path. Use `deactivate` when finished.

### Installation troubleshooting

- **`oqs-pcm: command not found`:** activate the environment using the absolute
  path above, then repeat `command -v oqs-pcm`. If it is still missing, run
  `python -m pip install -e "$HOME/OQSolv"` with the environment active.
- **`ensurepip` or `venv` unavailable:** install the virtual-environment package
  matching the Python interpreter you used.
- **`externally-managed-environment`:** activation did not succeed. Check
  `command -v python`; it must point inside `.venv-host/bin` before installing.
- **`Permission denied`:** the repository must be writable by your host user.
  Use a user-owned copy; do not install Python dependencies with `sudo pip`.
- **Missing input files:** later exercises receive data from earlier steps.
  Follow the copy commands at the end of the preceding exercise.

For more installation details, see [the Linux guide](../docs/installation_linux.md).

## Exercises

Follow these exercises in order. Each has one runnable `tutorial.toml` and a
README explaining its inputs and outputs. The copy commands between exercises
keep the geometry basis, potentials, and inertial cache consistent.

1. [Cavity basis](cavity_basis/README.md): generate the transformation and eigenvalues.
2. [Potential transformation](normal_mode_generation/README.md): transform the frozen electronic potentials into geometry modes.
3. [Inertial solution](inertial_solution/README.md): calculate the inertial energies and states, with optional potential/dipole exports.
4. [Solver variants](solve_variants/README.md): reuse that inertial reference for BO-sol, SS-pol, and frequency-dependent calculations.

Start with Exercise 1: the subsequent input folders are populated by the copy
commands, rather than distributed as duplicate data.
`input_checksums.json` records SHA-256 checksums of the distributed inputs.
Calculation outputs and local provenance files are not tracked by Git.

See [validation results](VALIDATION.md) for the calculations checked and their scope.
