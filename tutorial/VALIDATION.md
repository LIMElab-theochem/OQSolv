# Tutorial validation

On 2026-12-03, the four-step sequence was run from a fresh directory using
only the five distributed source inputs and clean OQSolv master source at
`c428ad2fc55040ce5a39a0a8959e6365dfc47ad9`. Each step's inputs and outputs were
copied to the next step as described in the exercise READMEs.

| Exercise | Result |
| --- | --- |
| Cavity basis | Passed; generated Lambda and Sm12T |
| Potential transformation | Passed; generated the geometry-mode potential |
| Inertial reference | Passed; generated 172 energies and a 172 × 172 state matrix |
| Solver variants | BO-sol and SS-pol passed, with 172 RI states, 50 diagonalization states, and ten corrected levels |

Validation used the repository's Python environment with `python -m oqs_pcm.cli`
and the clean source directory on PYTHONPATH. This invokes the same CLI as the
installed `oqs-pcm` command shown throughout the tutorial. Host installation
itself was not repeated by this validation.

A previous inertial-only check using the corrected archived geometry-mode
inputs found a maximum energy difference of 1.14e-13 Hartree from the archived
inertial reference, an orthonormality residual of 3.89e-15, and exact recovery of
the stored energies by adding the exported offset to the shifted energies.
The downstream BO-sol/SS-pol run left the copied inertial cache unchanged.

Optional inertial potential/dipole exports and frequency-dependent variants
were not rerun in these tutorial checks. No generated outputs, precomputed
transformation matrices, or inertial caches are distributed in Git.
