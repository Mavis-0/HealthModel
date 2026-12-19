HealthModel — data layout
=========================

Layout used by the three feature-selection scripts (McTwo, RIFS, TriVote) and the HealthModel pipeline.
The same code runs on human or mouse data, depending on the folder.

datasets/
├── human/                  Human transcriptome (GTEx + TCGA + POG570)
│   ├── raw/                Downloaded expression + phenotype
│   ├── processed/          step1_preprocess.py output
│   └── model_output/       step2_train.py output (HealthModel, DQSurv)
│
├── mouse/                  Mouse transcriptome
│   ├── raw/
│   │   ├── train/          ONE training cohort (GSE99791)
│   │   ├── test_1/         External test cohort 1 (GSE93819)
│   │   ├── test_2/         External test cohort 2 (GSE65764)
│   │   └── test_3/         Reserved
│   ├── processed/          Same train/test_1/2/3 structure after preprocessing
│   ├── output/             step3 models + results
│   └── metadata/           Notes and README
│
├── benchmark/
│   ├── human/              Human .mat / GSEA sets for compare_all.py
│   └── mouse/              Future mouse sets for the 3 methods
│
└── tcga/survival/          TCGA survival labels (used by human pipeline)

Run order
---------
  python step1_preprocess.py      # human
  python step2_train.py           # human
  python step3_mouse_healthmodel.py
  python compare_all.py           # benchmark/human (3 methods)

Each raw/{split}/ folder should contain:
  expression_matrix.txt.gz   canonical expression file
  dataset_info.txt           GSE ID and description
  metadata.csv               (optional) sample annotations
