Mouse dataset layout
====================

Concept: ONE training cohort + MULTIPLE external test cohorts.
Same methods/code; swap expression files per split.

raw/
  train/          Primary training data (GSE99791)
  test_1/         External validation 1 (GSE93819)
  test_2/         External validation 2 (GSE65764)
  test_3/         Reserved

Each split folder contains:
  expression_matrix.txt.gz  — FPKM/TPM expression (required)
  dataset_info.txt          — GSE ID, sample count, notes
  metadata.csv              — sample annotations (optional)

processed/
  train/          mouse_X.npy, top_genes.npy, preprocessor.pkl
  test_1/         (run preprocessing when raw data is ready)
  test_2/
  test_3/

output/
  MouseHealthModel.pth, mouse_results.json

Run:  python step3_mouse_healthmodel.py   (uses raw/train by default)
