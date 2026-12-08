# Certified arithmetic

Reusable precision-control policy. FLINT
owns all ball arithmetic; consumers own their formulas, inputs, physical
tolerances and uncertainty. `ball` preserves exact represented numbers.
`adaptive_enclosure` returns working bits followed by finite balls meeting
the explicit accuracy budget, or raises on exhaustion. Exact zeros are
accepted; intervals merely containing zero do not qualify by relative
accuracy. Use in a dedicated serial process; the FLINT context is global.

Install the reviewed Python-FLINT wheel in the existing environment,
then install this package from the reviewed Fluxcommon checkout with
`python -m pip install --no-deps --no-build-isolation packages/certified-arithmetic`
using the repository build requirements. No registry publication or
distribution-license change is part of this internal integration.


## Verification

Run generic package tests here. Consumer-specific integration, performance profiles,
and deployment qualification belong in the consuming project. Keep the caller's
explicit precision budget and select starting precision by workload.

The reviewed Python-FLINT 0.9.0 implementation
(572c8a213a88c0f92feb1bdb938ce4622f4517fa, src/flint/types/arb.pyx)
sets binary64 inputs through arf_set_d with zero radius and integer
inputs via arb_set_fmpz. Use those native exact conversions directly
for finite built-in floats and integers. Retain rational conversion
for other supported types, including exact decimal strings, and reject
nonfinite floats as before. Tests verify exact rational equality at
working precisions from 2 to 256 bits, including subnormals and large
integers.
