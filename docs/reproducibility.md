# What reproduces, and what doesn't

Rerunning this project will not always hand you numbers identical to the last
digit, and it is worth knowing in advance which differences mean something.

## The short version

| Thing | Reproduces exactly? |
|---|---|
| Datasets (`.npz`) rebuilt from the same inputs | Yes, apart from metadata fields added later |
| Random Forest, SVM | Yes, on any node |
| Logistic regression, usually | Yes |
| Logistic regression on the E. coli gene table, CTZ, random split | **No: it depends on the CPU the job lands on** |

## The one that doesn't

Rebuilding the E. coli gene table after the cohort refactor, the committed
baselines came back identical for every drug, split, model and fold except one
cell: logistic regression on CTZ with the random split. Four runs on four
Explorer nodes gave three different answers.

It is not the code, the data or the container:

- **Not the data.** Random Forest and SVM reproduce bit-for-bit, including in
  the very run where logistic regression moves. Neither could do that if a
  feature or a label had shifted.
- **Not the code.** The pre-refactor `baselines.py`, checked out of git and run
  against the rebuilt dataset, gives the new numbers too.
- **Not the container.** The pre-rebuild image is still on scratch and carries
  the same scikit-learn 1.9.1 and scipy 1.17.1; it gives a third answer again.
- **Deterministic within one job.** Running it three times back to back on one
  node gives the same answer every time.

What is left is the hardware. Different nodes use different BLAS kernels, which
add floating-point numbers in a different order, and `lbfgs` walks a slightly
different path from there. Random Forest and SVM are exact given their seed, so
they do not care. Logistic regression on this particular problem does, because
the gene table is wide, binary and close to separable: the optimum sits at the
bottom of a very flat valley, and a nudge of 1e-16 slides the solution along it.

The size of it: AUROC moves by about 0.001, and one fold's MCC by 0.014
(0.650 vs 0.664). It changes no conclusion in this project. It is recorded here
so that nobody later mistakes it for a bug, or for evidence that a dataset
changed when it did not.

## If you need the exact numbers back

Pin the node (`sbatch --nodelist=...`). Nothing else in this project needs it.
