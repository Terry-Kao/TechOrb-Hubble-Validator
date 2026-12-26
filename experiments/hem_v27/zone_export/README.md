# Paired zone export experiment

Synthetic fixtures only. No solver, build integration, reference data,
qualification inputs, real observations or scientific verdicts.

Run `python -I -B verify.py` with Python 3 and a C11 compiler named cc.
The test compiles in a temporary directory, exercises both grid directions,
rejects invalid inputs before writing rows, checks a failed stream on Linux,
compares input bytes and checks two serializations against an independent
six-row expectation.

The interface accepts three caller-owned const table views. The caller
must guarantee accurate buffer extents, stable and disjoint input storage,
trusted zone labels and a fresh, non-aliased output stream. The two
fixed ratios are labels for this synthetic configuration. They do not
verify model parameters. Only the middle table's redshift column is used.
The exporter preserves native order and raw dimensionless z and xe,
with separate strides and column offsets. It uses a dot decimal locale.
On any error, including close failure, discard the entire output.

This fixture cannot detect a mislabeled buffer carrying a plausible grid,
prove that real solver state is unchanged, or admit an extraction route.
No simple-clumping evaluation, interpolation, extrapolation, filtering,
averaging or change to historical outputs is included.
