# Dataset splits

This directory contains FJSP instance files only. It contains no model
parameters, training configuration, checkpoints, logs, or evaluation results.

- `validation/1005/`: 100 instances from the designated 1005 validation split.
- `test/public/`: 169 public benchmark instances from six groups: 18 Barnes,
  21 Dauzère-Pérès, 10 Brandimarte, and 40 instances from each of the
  Hurink `edata`, `rdata`, and `vdata` groups.

Training data is intentionally not included.

The clean vector environment requires equal job, machine, and operation counts
inside one batch. Group files by parsed shape before batching, or evaluate them
one at a time.
