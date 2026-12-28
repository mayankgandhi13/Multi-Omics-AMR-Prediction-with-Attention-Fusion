# AMR Genome Benchmark

**Lineage-aware ML, attention fusion and a rule-based catalogue yardstick for predicting antibiotic resistance from bacterial genomes.**

> **Status: complete.** Both cohorts are built, scored, explained with SHAP, and measured against a rule-based catalogue lookup. *E. coli* (~1,900 isolates) has two genomic layers; *P. aeruginosa* (414 isolates) has all three and the full seven-variant ablation. Every number below is measured. Three claims this README once made were later checked properly: two did not survive and one did, in a different place than expected. The withdrawals are kept in view rather than edited out, because they are the result. See the [Scoreboard](#scoreboard), [What changed when it was checked](#what-changed-when-it-was-checked) and the [Roadmap](#roadmap).

Can you read antibiotic resistance straight off a bacterium's DNA? This project builds the models that try, and then checks them against the thing they are supposed to replace: a lookup in the known-resistance-gene catalogue. Two genomic layers (SNPs and pangenome gene content) are fused with a per-prediction attention layer, and a second cohort in a second species adds the third layer, gene expression, for the full three-way fusion.

**Three headline findings, none of them "the model wins".**

1. **The catalogue is hard to beat, and on *P. aeruginosa* it simply wins.** A plain lookup in the resistance gene database beats every model on gentamicin in *E. coli* (MCC 0.94 vs 0.77) and on three of the four *P. aeruginosa* drugs. No training, no folds, minutes of compute. Details in [Results](#results-the-rule-based-yardstick-amrfinderplus) and [Results](#results-the-catalogue-on-p-aeruginosa).
2. **Fusion earns its keep exactly once in eight drug/cohort pairs, and it is where the theory said it would.** A lineage-clustered bootstrap, paired against the best single layer, clears only **ceftazidime in *E. coli***: genes+SNPs beats genes alone by +0.102 MCC [+0.044, +0.159], ahead in 100% of 2,000 resamples. That is the one drug here where neither layer is strong on its own (genes 0.526, SNPs 0.405, fused 0.628), which is the case fusion was built for. Every other gap in both cohorts straddles zero, meropenem's included. Details in [Results](#results-attention-fusion-ablation-and-shap-in-e-coli-phase-4) and [Results](#results-three-layers-in-p-aeruginosa).
3. **The fused model's one apparent advantage was an artefact.** It looked better than a Random Forest at the dangerous error (VME). Held to the same false-alarm rate, the forest wins on three of four drugs; the edge was where the decision threshold sat. Details in [Results](#results-attention-fusion-ablation-and-shap-in-e-coli-phase-4).

The pattern across both cohorts is the same: these models are worth their complexity only where resistance is **quantitative or combinatorial**, and a yes/no lookup cannot count. That is a narrow slice of the problem.

## Scoreboard

Best model against the catalogue, every drug in both cohorts, MCC on the lineage-aware split (the honest one). The model column is whichever approach scored best, named.

| Cohort | Drug | Best model | Catalogue | Winner |
|---|---|---|---|---|
| *E. coli* | CIP | **0.88** (fusion) | 0.66 | Model |
| *E. coli* | CTX | 0.88 (RF, genes+SNPs) | 0.86 | Tie |
| *E. coli* | CTZ | 0.72 (RF, genes+SNPs) | 0.72 | Tie |
| *E. coli* | GEN | 0.77 (RF, genes+SNPs) | **0.94** | Catalogue |
| *P. aeruginosa* | CIP | 0.575 (RF, expression) | **0.642** | Catalogue |
| *P. aeruginosa* | CTZ | 0.410 (RF, expression) | **0.432** | Catalogue |
| *P. aeruginosa* | TOB | **0.800** (RF, genes) | 0.570 | Model |
| *P. aeruginosa* | MEM | 0.425 (fusion, SNPs+expr)† | **0.659** | Catalogue |

† Not distinguishable from expression alone (0.391); see the [bootstrap](#does-fusion-earn-its-keep).

**Two wins, two ties, four losses.** The two wins are the two drugs where resistance is not a single acquired gene: ciprofloxacin needs target mutations to *stack up*, and tobramycin in *P. aeruginosa* often runs through efflux upregulation that leaves no catalogue-visible gene (the rule misses 53% of resistant isolates there). Everywhere resistance is one gene you either have or don't, the lookup is as good or better, and it takes minutes rather than GPU-hours.

That is the project's actual answer to its own research question, and it is worth more than a win would have been: it says *where* to spend the complexity, not that complexity always pays.

**A word on precision before anyone reads a third decimal place.** Lineage clustering means the effective sample size is far below the row count: 1,898 *E. coli* isolates are only 219 independent families, and 414 *P. aeruginosa* isolates are 102. Bootstrapped intervals are correspondingly wide (*E. coli* CIP on genes: 0.400 [0.208, 0.647]). Differences below roughly 0.1 MCC are generally not resolvable here, and the "ties" above are ties for that reason.

## What changed when it was checked

Three claims in this repository were strong enough to be worth testing properly. Each test could have gone either way, and the cost of each is one script in `src/`.

| Claim as first written | How it was checked | Outcome |
|---|---|---|
| "Fusion's real edge over a Random Forest is VME, the dangerous error." | Hold both models to the same false-alarm rate before comparing ([`src/operating_points.py`](src/operating_points.py)) | **Withdrawn.** The forest wins on 3 of 4 drugs once matched. The edge was the decision threshold. |
| "Fusion earns its keep on meropenem, beating every single layer." | Paired, lineage-clustered bootstrap ([`src/bootstrap.py`](src/bootstrap.py)) | **Withdrawn.** +0.037 MCC [-0.046, +0.117]. Ahead in 83% of resamples is suggestive, not significant. |
| "Fusing layers helps where no single layer holds the answer." | The same bootstrap, run on both cohorts | **Upheld, elsewhere.** Ceftazidime in *E. coli*: +0.102 [+0.044, +0.159], 100% of resamples. The project had been pointing at the wrong drug. |

A fourth check belongs here even though no claim was published from it: the rule-based baseline's first run on *P. aeruginosa* scored meropenem at MCC 0.168 because `nalC_G71E`, a polymorphism carried by **94%** of the cohort, was being counted as resistance. A prevalence table caught it before any number left the machine. The corrected rule scores 0.659. See [What the prevalence check caught](#what-the-prevalence-check-caught).

## How it fits together

![The pipeline, from raw reads to scored models](docs/pipeline.png)

Step by step, with the command and the real runtime for each: [docs/pipeline.md](docs/pipeline.md).

## The project in plain English

Bacteria that shrug off antibiotics are one of medicine's biggest headaches. Today, labs find out whether a drug will work by growing the bacteria with the drug and waiting, often for days. This project asks whether we can read the answer straight from the bacterium's DNA (and RNA) instead.

Think of each isolate as a suspect, and resistance as the crime. We have three kinds of evidence:

| Evidence | Detective analogy | What it catches |
|---|---|---|
| **WGS** (SNPs) | Fingerprints | Tiny spelling changes in drug targets, e.g. *gyrA* mutations behind ciprofloxacin resistance |
| **Pangenome** (gene presence/absence) | The suspect's toolbox | Whole resistance genes picked up from other bacteria, e.g. ESBL genes on plasmids |
| **Transcriptomics** (gene expression) | Phone records: who's active right now | Genes switched up under stress, e.g. efflux pumps working overtime |

A model that sees one kind of evidence can miss crimes the others would catch. The **attention fusion** model is a lead detective who decides, case by case, which evidence to trust most. No single public cohort has all three kinds of evidence for one species, so the detective works two cases: fingerprints and toolbox in *E. coli*, and all three, phone records included, in *P. aeruginosa*.

And the phone records turn out to matter. In *P. aeruginosa* the one drug where fusion beats every single layer is meropenem, where the culprit never shows up in the toolbox at all: the bacterium simply stops making the door the drug comes in through. (Though the catalogue reads that same shut door straight off the genome, and does it better. The detective was right about the mechanism and still lost the case.)

And there is already a detective on the force: the **resistance gene catalogue**, which recognises known culprits on sight. Any new method has to be measured against that one, not against nothing, so this project builds it too and reports where it wins.

## Background

This project builds on:

> Ren et al. (2022). *Prediction of Antimicrobial Resistance Based on Whole-Genome Sequencing and Machine Learning.* Bioinformatics. [doi:10.1093/bioinformatics/btab681](https://doi.org/10.1093/bioinformatics/btab681) · [Original code](https://github.com/YunxiaoRen/ML-iAMR)

The original study trained Logistic Regression, SVM, Random Forest, and CNN models on *E. coli* SNP data to predict resistance to four antibiotics, and used **FCGR (Frequency Chaos Game Representation)** to turn SNP profiles into 2D images for a CNN. Its models did well within the training data but dropped on an independent dataset, a generalization gap attributed to population structure, plasmid diversity, and novel resistance mechanisms.

This project first replicates the WGS-only baseline, then asks whether adding more biological layers closes that gap.

## Research questions

1. **Does adding gene content to sequence help?** Does fusing pangenome gene presence/absence with SNPs, under a per-prediction attention layer, beat SNPs alone once lineage families are kept out of the test fold?
2. **Does any of it beat the catalogue?** A trained model is only worth its complexity if it outperforms looking the resistance genes up in a reference database. Every model here is scored against that yardstick.
3. **Do the models learn mechanism or ancestry?** SHAP is used to ask whether a model is reading the resistance gene or just recognising the clonal family it travels in.

The third omics layer, gene expression, lives in *P. aeruginosa* rather than *E. coli* ([docs/transcriptomics_cohort.md](docs/transcriptomics_cohort.md)): no public cohort pairs all three layers in one species. So the three-way fusion and the full seven-variant ablation are answered on that cohort, as a parallel study with its own drugs and its own reference genome, rather than as extra rows under the *E. coli* results.

## Target Antibiotics

Each drug tests a different resistance mechanism. The two cohorts were tested against different panels, which is a fact about the studies rather than a choice made here.

**E. coli** (Giessen, Moradigaravand):

| Antibiotic | Class | Primary resistance mechanism |
|---|---|---|
| Ciprofloxacin (CIP) | Fluoroquinolone | Target mutation (*gyrA* / *parC* SNPs) |
| Cefotaxime (CTX) | 3rd-gen cephalosporin | ESBL enzymatic inactivation |
| Ceftazidime (CTZ) | 3rd-gen cephalosporin | ESBL + AmpC beta-lactamases |
| Gentamicin (GEN) | Aminoglycoside | Aminoglycoside-modifying enzymes |

**P. aeruginosa** (Khaledi). Ciprofloxacin and ceftazidime carry over; the other two are different drugs against a different bug:

| Antibiotic | Class | Primary resistance mechanism |
|---|---|---|
| Ciprofloxacin (CIP) | Fluoroquinolone | Target mutation (*gyrA* / *parC* SNPs) |
| Ceftazidime (CTZ) | 3rd-gen cephalosporin | Derepressed AmpC |
| Tobramycin (TOB) | Aminoglycoside | Aminoglycoside-modifying enzymes, often integron-borne |
| Meropenem (MEM) | Carbapenem | **Regulatory**: *oprD* porin loss plus efflux upregulation |

That last row is the reason the expression layer matters: it is the one mechanism in the table that leaves no trace in gene content.

## Approach

### The layers

| Layer | What it captures | Representation | In the fused model? |
|---|---|---|---|
| **WGS** | SNPs, resistance gene sequences, sequence composition | SNP table; 64×64 FCGR image for the CNN | Yes |
| **Pangenome** | Presence/absence of core and accessory genes, including plasmid-borne resistance genes | Binary vector (~5,000 genes) | Yes |
| **Transcriptomics** | Gene expression under antibiotic stress, such as efflux pump upregulation | Normalized expression, in-fold ANOVA shortlist | Yes, in the *P. aeruginosa* cohort |

### Model architecture

Two branches on *E. coli*, three on *P. aeruginosa*, same network:

```
   SNPs          Pangenome genes        Expression
     │                  │                   │          (P. aeruginosa only)
 MLP branch         MLP branch          MLP branch
     │                  │                   │
     └────────── Attention fusion ──────────┘
                        │
                 Classifier head
                        │
          Resistance probability (0–1)
```

The attention fusion layer learns a weight for each branch **per prediction**: target-mutation resistance should lean on SNPs, acquired-gene resistance on the pangenome, regulatory resistance on expression. The code takes an arbitrary set of sources, so the third branch needed no new architecture, only a cohort that has all three ([`src/ablation.py`](src/ablation.py) enumerates every non-empty subset).

A word of caution on the attention weights. They are readable, but they are not an explanation: a weight says how loudly a branch spoke, not whether it was right. On these data they also swing by up to ±0.17 between folds. Treat them as a hint, and see [Results](#results-attention-fusion-ablation-and-shap-in-e-coli-phase-4).

### Explainability

Interventional TreeSHAP ([`src/explain.py`](src/explain.py)) gives global feature importance and per-sample attribution. The question it answers here is blunt: **did the model learn the mechanism, or the family tree?** For ciprofloxacin in *E. coli* it recovers *gyrA* D87N, *gyrA* S83L and *parC* S80I, the textbook quinolone mutations. For the other three drugs the SNP-only models lean on those same mutations, which have nothing to do with cephalosporins or gentamicin, so there the model is reading lineage.

A yes/no table and an expression table need different questions asked of them, so `explain.py` branches: gene and SNP tables are binarised, shortlisted by chi-squared, and read as "which way does carrying it push?"; expression is z-scored, shortlisted by ANOVA F, and read as "does turning it up push towards resistant?". That second reading is what recovers *oprD* and *ampC* in *P. aeruginosa*. Numbers in [Results](#results-attention-fusion-ablation-and-shap-in-e-coli-phase-4) and [Results](#results-three-layers-in-p-aeruginosa).

### Ablation study

Every non-empty subset of the available sources, on identical folds ([`src/ablation.py`](src/ablation.py)).

- *E. coli*, two layers, **three variants**: SNPs only (closest to the original paper), genes only, genes + SNPs.
- *P. aeruginosa*, three layers, **all seven variants**: each layer alone, each pair, and all three together.

Seven variants x 4 drugs x 2 splits x 5 folds is 280 fitted models, which is the only honest way to ask whether a layer pulls its weight: a layer that helps has to beat the same network without it, on the same folds.

## Design decisions (and why)

- **Lineage-aware splits.** *E. coli* comes in clonal families that share both SNPs and resistance. If siblings land on both sides of a train/test split, a model can score well by recognising the family rather than the biology. Every experiment runs twice: a `random` split (comparable to the paper) and a `lineage` split where families (isolates within 2% SNP distance) never cross folds. The gap between the two is the generalization gap.
- **The test fold stays sealed.** CNNs pick their best epoch on a validation slice carved from the training data, never on the test fold.
- **Class weights instead of SMOTE.** Rare resistant isolates are up-weighted during training rather than synthesised; fake genomes from SMOTE don't make biological sense.
- **Clinical error rates.** Alongside AUROC, AUPRC, MCC and F1, every model reports VME (resistant called susceptible, the dangerous mistake) and ME (susceptible called resistant).
- **FCGR caveat.** As in Ren et al., FCGR is drawn from each isolate's concatenated SNP alleles. Neighbouring letters can be far apart in the real genome, so the image is a fingerprint of the SNP profile rather than real k-mers.

## Quickstart

### On Explorer (Northeastern HPC)

```bash
git clone https://github.com/mayankgandhi13/Multi-Omics-AMR-Prediction-with-Attention-Fusion.git
cd Multi-Omics-AMR-Prediction-with-Attention-Fusion

# run all of Phase 1: env check -> download -> prepare -> baselines + CNNs (GPU) -> summary
bash slurm/run_all.sh
squeue -u $USER

# Phase 4 on the Phase 2 tables: attention fusion (GPU) -> SHAP -> ablation (GPU) -> summary
bash slurm/run_phase34.sh

# The second cohort, in a second species. Same scripts, one environment variable:
COHORT=khaledi bash slurm/run_assembly.sh        # 414 genomes: trim, assemble, QC
COHORT=khaledi bash slurm/run_annotation.sh      # Bakta -> Panaroo -> Snippy vs PA14
COHORT=khaledi sbatch slurm/baselines.sbatch     # 4 drugs x 2 splits
COHORT=khaledi sbatch slurm/ablation.sbatch      # all 7 subsets of genes/SNPs/expression
COHORT=khaledi sbatch slurm/explain.sbatch       # SHAP on each layer
```

`COHORT` picks the organism, the reference genome, the drug list and the data directory; everything downstream reads those from [`src/data.py::COHORTS`](src/data.py) and [`slurm/common.sh`](slurm/common.sh) rather than hardcoding them.

On Explorer every job runs inside one [Apptainer](https://apptainer.org) container image ([`container/amr.def`](container/amr.def)): Python, PyTorch with CUDA 12.6 and scikit-learn packed into a single file. The cluster's shared disks crawl through the thousands of small files in a conda env (an install ran out of its hour), but load one big file quickly. The first run builds the image (~6 min); later runs just check it. The image and data sit on `/scratch/$USER` (paths in [`slurm/common.sh`](slurm/common.sh)); if a `/scratch` purge wipes them, the next `run_all.sh` rebuilds both. Partition names (`short`, `gpu`) are in each `.sbatch` header; check `sinfo -s` if yours differ.

### On a laptop

```bash
conda env create -f environment.yml && conda activate amr
bash scripts/get_data.sh
python -m src.prepare                                     # ~20 s
python -m src.baselines --antibiotic CIP --split lineage --top 1000   # ~20 s
python -m src.train_cnn --antibiotic CIP --split lineage --input fcgr
python -m src.summarize
pytest -q                                                 # unit tests, no data needed
```

**Running on a laptop CPU.** Almost all the wall time is inside scikit-learn's
compiled solvers, not Python: on the Giessen data a single linear-SVM or
logistic-regression fit over the full one-hot matrix (~244k columns) takes
~40 s, and a full sweep is 30 such fits per antibiotic. The fix is the `--top K`
flag, which selects the K features most linked to resistance *inside each
training fold* before fitting: it turns a 15-minute run into ~20 s **and scores
as well or better** (see the `onehot+top1000` rows in `results/summary.csv`).
Prefer `--top 1000` on a laptop; drop it only for a full-feature run on
Explorer. The CNNs and fusion model want a GPU — run those on Explorer.

SHAP and the ablation study run on the Phase 2 datasets once they are built
(`src.prepare_pangenome` / `src.prepare_snps` on Explorer):

```bash
python -m src.explain  --dataset pangenome --shortlist 1000 --plot   # per-drug SHAP
python -m src.ablation --antibiotic CIP --split lineage              # genes / snps / fused
```

## How the code flows

```
scripts/get_data.sh   download the Giessen SNP matrix (809 isolates)
        │
src/prepare.py        CSV -> data/processed/dataset.npz (SNPs, labels, families, FCGR)
        │
        ├── src/baselines.py   LR / SVM / RF  x  label / one-hot   x  random / lineage
        └── src/train_cnn.py   1D CNN (SNPs) / 2D CNN (FCGR)       x  random / lineage
        │
src/summarize.py      results/summary.csv: mean ± std per antibiotic x split x model
```

## Repository Structure

```
├── config.yaml          # every knob: antibiotics, folds, seed, FCGR k, CNN settings
├── environment.yml      # laptop env (conda)
├── container/amr.def    # Explorer env (Apptainer image recipe)
├── scripts/
│   └── get_data.sh      # data download
├── src/
│   ├── data.py          # loading and caching
│   ├── encoding.py      # label, one-hot, FCGR
│   ├── splits.py        # SNP distances, lineage families, CV folds
│   ├── metrics.py       # AUROC, AUPRC, MCC, F1, VME, ME
│   ├── models.py        # 1D CNN (paper replication), 2D FCGR CNN (WGS branch), AttentionFusion
│   ├── prepare.py       # Phase 1 step 1: Giessen SNPs → dataset.npz
│   ├── baselines.py     # LR / SVM / RF on any dataset (--top K for in-fold selection)
│   ├── train_cnn.py     # 1D / 2D CNNs
│   ├── summarize.py     # gather every *_metrics.csv → results/summary.csv
│   ├── assembly_qc.py   # Phase 2: keep only whole, clean E. coli assemblies
│   ├── prepare_pangenome.py  # Phase 2: Panaroo output → gene presence/absence table
│   ├── prepare_snps.py  # Phase 2: Snippy calls → SNP table (and combined genes+SNPs)
│   ├── prepare_rna.py   # Phase 3: GEO expression matrix → expression table, families borrowed from the genomes
│   ├── rule_based.py    # the yardstick: AMRFinderPlus hits → one resistance call per drug
│   ├── top_features.py  # which genes/SNPs a Random Forest leans on, per drug
│   ├── fusion.py        # Phase 4: attention fusion of genes + SNPs
│   ├── explain.py       # SHAP: signed per-prediction feature credit, global + per-sample
│   ├── operating_points.py   # compare two models at the same false-alarm rate, not the same threshold
│   ├── bootstrap.py     # lineage-clustered confidence intervals, and paired tests between variants
│   └── ablation.py      # every non-empty subset of the omics sources, same folds
├── tests/               # pytest unit tests (encoding, splits, metrics, models, ablation, cohorts, explain, rule_based)
├── slurm/               # Explorer job scripts (setup, prepare, baselines, cnn, fusion, explain, ablation, summary, run_all, run_phase34)
├── data/                # raw and processed data (not tracked)
└── results/             # per-fold metrics, predictions, summary.csv
```

## Tech Stack

Everything below is actually imported, pinned or invoked somewhere in this repo. Versions are the ones the container pins ([`container/amr.def`](container/amr.def), [`slurm/bio_images.sbatch`](slurm/bio_images.sbatch)).

### Modelling and analysis

| Area | Tools | Where |
|---|---|---|
| Languages | Python 3.11, Bash | throughout |
| Deep learning | PyTorch 2.7.1 (CUDA 12.6) | [`src/models.py`](src/models.py), [`src/train_cnn.py`](src/train_cnn.py), [`src/fusion.py`](src/fusion.py) |
| Classical ML | scikit-learn (LR, linear SVM, Random Forest, in-fold chi-squared / ANOVA selection) | [`src/baselines.py`](src/baselines.py) |
| Explainability | SHAP (interventional TreeSHAP), matplotlib | [`src/explain.py`](src/explain.py) |
| Error analysis | VME / ME at matched operating points | [`src/operating_points.py`](src/operating_points.py) |
| Uncertainty | Lineage-clustered bootstrap, paired comparisons | [`src/bootstrap.py`](src/bootstrap.py) |
| Arrays and tables | NumPy, pandas, SciPy, openpyxl, PyYAML | throughout |
| Testing | pytest | [`tests/`](tests) |

### Genomics (one BioContainers image per tool)

| Tool | Version | Job |
|---|---|---|
| fastp | 1.4.0 | read trimming and QC |
| Shovill | 1.4.2 | de novo assembly |
| Bakta | 1.12.2 | annotation |
| Panaroo | 1.8.0 | pangenome, gene presence/absence |
| Snippy | 4.6.0 | SNP calling vs a reference (K-12 MG1655 / PA14) |
| AMRFinderPlus | 4.2.7 (db 2026-10-29.1) | the rule-based yardstick |

### Compute

| Area | Tools |
|---|---|
| Cluster | SLURM on Northeastern Explorer; array jobs for per-isolate steps |
| Containers | Apptainer, one `.sif` for the Python/PyTorch stack plus one per genomics tool |
| Laptop env | conda ([`environment.yml`](environment.yml)) |
| Data fetch | `curl`, NCBI E-utilities (`efetch`) for reference genomes |

**Not used here**, despite being the usual suspects for a project like this: no Salmon, Bowtie2, featureCounts or DESeq2 (the expression layer starts from a published GEO matrix, so there is no read-level RNA processing); no Optuna (hyperparameters are fixed in [`config.yaml`](config.yaml)); no Snakemake or Nextflow (orchestration is plain SLURM scripts).

## Data Sources

- **[Giessen dataset](https://github.com/YunxiaoRen/ML-iAMR)** (Ren et al. 2022): 809 *E. coli* isolates, SNP matrix + R/S labels for CIP, CTX, CTZ, GEN. Used for Phase 1.
- **[Moradigaravand et al. 2018](https://doi.org/10.1371/journal.pcbi.1006258)**: ~1,900 *E. coli* isolates with public reads and R/S labels. Assembled here for Phase 2's gene and SNP layers.
- **[Khaledi et al. 2020](https://doi.org/10.15252/emmm.201910264)**: 414 *P. aeruginosa* isolates with expression ([GEO GSE123544](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE123544)), reads ([SRA PRJNA526797](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA526797)) and S/R labels for CIP, CTZ, TOB and MEM. The only cohort here with all three layers.

## Results: attention fusion, ablation and SHAP in *E. coli* (Phase 4)

All on the Moradigaravand cohort (~1,900 isolates), the same folds as the Phase 2 baselines, mean over 5 folds. Every number below is in [`results/summary.csv`](results/summary.csv), [`results/fusion/`](results/fusion), [`results/ablation/`](results/ablation) and `results/*_shap.csv`. The lineage split is the honest one: families never straddle train and test.

**Fusion vs the best plain model.** The fusion network ties a Random Forest on genes + top-1,000 SNPs, but doesn't beat it. Where it earns its keep is VME, the "smoke alarm silent during a fire" error:

| Lineage split | Fusion AUROC | RF (genes + SNPs, top 1000) AUROC | Fusion VME | RF VME |
|---|---|---|---|---|
| CIP | 0.966 | 0.963 | **0.10** | 0.17 |
| CTX | 0.959 | 0.967 | 0.13 | 0.13 |
| CTZ | 0.927 | 0.940 | **0.15** | 0.27 |
| GEN | 0.929 | 0.957 | **0.15** | 0.19 |

The price is more false alarms (ME): fusion 0.03 / 0.04 / 0.12 / 0.12 vs RF 0.02 / 0.02 / 0.04 / 0.04 for CIP / CTX / CTZ / GEN. In other words, fusion leans towards calling "resistant" when unsure.

**And that turns out to be the whole story.** Both models above are read at a threshold of 0.5, which is not a fair comparison: a model that leans towards shouting "resistant" wins VME and loses ME for free, without being any better. Holding both to the *same* false-alarm budget and only then comparing VME ([`src/operating_points.py`](src/operating_points.py), full table in [`results/operating_points_lineage.csv`](results/operating_points_lineage.csv)):

| VME at matched ME | ME ≤ 0.02 | ME ≤ 0.05 | ME ≤ 0.10 |
|---|---|---|---|
| CIP | 0.121 / 0.125 | **0.067** / 0.095 | 0.057 / 0.057 |
| CTX | 0.217 / **0.154** | 0.121 / **0.096** | 0.085 / **0.072** |
| CTZ | 0.476 / **0.366** | 0.340 / **0.275** | 0.215 / **0.178** |
| GEN | 0.405 / **0.357** | 0.247 / **0.141** | 0.156 / **0.102** |

*(fusion / Random Forest; bold is the winner)*

**The VME edge was the threshold, not the model.** Once both are held to the same false-alarm rate, the Random Forest is better on cefotaxime, ceftazidime and gentamicin at every budget. Only ciprofloxacin shows a genuine fusion advantage, and even that vanishes by ME ≤ 0.10. The claim this README used to make, that fusion earns its complexity through VME, does not survive the check.

**Whose evidence does the lead detective trust?** Mean attention weight on genes vs SNPs (lineage split): CIP 0.73 / 0.27, CTX 0.79 / 0.21, CTZ 0.69 / 0.31, GEN 0.85 / 0.15. Genes win everywhere, GEN most of all (one acquired gene, *aac(3)-IId*, does most of the work). The weights swing between folds (up to ±0.17 for CIP), so read them as a hint, not a verdict: an attention weight says how loud each witness is, not how right.

**Ablation: does each layer pull its weight?** The same network fed one source or both (lineage AUROC):

| | Genes only | SNPs only | Genes + SNPs |
|---|---|---|---|
| CIP | 0.857 | 0.957 | 0.962 |
| CTX | 0.942 | 0.849 | 0.948 |
| CTZ | 0.914 | 0.840 | 0.937 |
| GEN | 0.934 | 0.790 | 0.933 |

SNPs carry ciprofloxacin (a target-mutation drug); genes carry the three acquired-gene drugs. Fusing both clearly helps only for CTZ. Two runs of the identical model differ by up to ~0.01 AUROC (~0.1 MCC), so smaller gaps are noise.

**And that CTZ gap is the one real fusion win in this project.** A lineage-clustered bootstrap, paired against the best single layer (`python -m src.bootstrap --cohort moradigaravand --split lineage`, 2,000 draws, table in [`results/bootstrap_moradigaravand_lineage_mcc.csv`](results/bootstrap_moradigaravand_lineage_mcc.csv)):

| Drug | Best fused vs best single | Gap (MCC) | 95% CI | Ahead in | Verdict |
|---|---|---|---|---|---|
| CIP | `genes+snps` vs `snps` | +0.046 | [-0.024, +0.170] | 86% | Inside the noise |
| CTX | `genes+snps` vs `genes` | -0.045 | [-0.124, +0.092] | 28% | Inside the noise |
| **CTZ** | `genes+snps` vs `genes` | **+0.102** | **[+0.044, +0.159]** | **100%** | **Real** |
| GEN | `genes+snps` vs `genes` | +0.032 | [-0.021, +0.058] | 87% | Inside the noise |

Ceftazidime is the drug where neither layer is strong alone: genes 0.526 [0.450, 0.603], SNPs 0.405 [0.291, 0.525], fused 0.628 [0.551, 0.699]. That is precisely the case the fusion model was built for, and it is the only one of eight drug/cohort pairs where it delivers. Note also how wide the single-layer intervals are even at ~1,900 isolates: CIP on genes spans 0.208 to 0.647.

**SHAP: did the models learn biology?** Mostly, yes (Random Forest, top 1,000 features, interventional TreeSHAP):
- CIP: *gyrA* D87N, *gyrA* S83L, *parC* S80I, the textbook quinolone mutations
- CTX / CTZ: *blaCTX-M-15*, *mobQ*, *wbuC*
- GEN: *aac(3)-IId* (plus *aac(3)-IIe/IIg* in the combined table)
- SNP-only models for CTX/CTZ/GEN lean on *gyrA*/*parC* too. Those mutations don't touch cephalosporins or gentamicin; they most likely ride along in the same multidrug-resistant lineages, so the model is reading the family, not the mechanism.
- Phase 1 (Giessen SNPs): the top features are anonymous positions more common in susceptible isolates, which look like lineage markers. That fits Phase 1's big drop on the lineage split.

## Results: three layers in *P. aeruginosa*

The 414 *P. aeruginosa* isolates from Khaledi et al. are the only cohort here with all three layers, so this is where the three-way fusion gets tested. Different species, different drugs: ciprofloxacin and ceftazidime carry over, tobramycin and meropenem replace cefotaxime and gentamicin. Genomes went through the same Phase 2 pipeline as the *E. coli* ones (fastp, Shovill, Bakta, Panaroo, Snippy vs PA14), and all 414 assemblies passed QC.

| Layer | Features | Built by |
|---|---|---|
| Genes | 8,363 variable gene families (4,197 distinct presence/absence patterns) | Panaroo |
| SNPs | 231,448 positions variable in at least 1% of isolates, vs PA14 | Snippy |
| Expression | 5,228 loci | GEO GSE123544, via [`src/prepare_rna.py`](src/prepare_rna.py) |

Lineage families come from the assemblies, so the lineage split is real here rather than borrowed: 102 families, the largest holding 87 isolates (21% of the cohort). Labels are unbalanced in both directions depending on the drug: CIP 199 R / 159 S, CTZ 165 / 169, TOB 130 / 276, MEM 244 / 110, with the rest untested.

### Which layer carries which drug

Best of LR / SVM / RF by MCC, 5 folds, AUROC / MCC:

| Lineage split | Genes | SNPs | Combined | **Expression** |
|---|---|---|---|---|
| CIP | 0.855 / 0.515 | 0.770 / 0.395 | 0.785 / 0.401 | **0.833 / 0.575** |
| CTZ | 0.679 / 0.342 | 0.648 / 0.269 | 0.645 / 0.257 | **0.766 / 0.410** |
| TOB | **0.947 / 0.800** | 0.757 / 0.444 | 0.834 / 0.491 | 0.889 / 0.636 |
| MEM | 0.652 / 0.125 | 0.517 / 0.045 | 0.516 / 0.040 | **0.866 / 0.540** |

Three things stand out.

**Expression is the strongest single layer on three of four drugs**, and on meropenem it is not close: the genome is barely better than guessing (MCC 0.125 on genes, 0.045 on SNPs) while expression reaches 0.540.

**Expression barely drops under a lineage split.** On a random split it scores 0.636 / 0.478 / 0.831 / 0.575 MCC; under the honest split, 0.575 / 0.410 / 0.636 / 0.540. Tobramycin loses a fifth of its MCC, but meropenem actually scores *higher*. So the expression signal is not simply clonal structure in disguise, which was the obvious worry and is the thing that broke the SNP models.

**Combining genes and SNPs makes things worse on every drug**, the opposite of the *E. coli* result. The reason is arithmetic: 231,448 SNP columns against 4,197 gene patterns, so in-fold selection fills the shortlist with SNPs and the gene signal is swamped.

### Does fusion earn its keep?

All seven subsets through the same attention network, identical folds, lineage split (AUROC / MCC):

| | genes | snps | rna | genes+snps | genes+rna | snps+rna | all three |
|---|---|---|---|---|---|---|---|
| CIP | 0.794 / 0.467 | 0.849 / **0.535** | 0.833 / 0.428 | 0.809 / 0.497 | 0.859 / 0.529 | 0.837 / 0.491 | 0.831 / 0.501 |
| CTZ | 0.600 / 0.236 | 0.660 / 0.187 | 0.739 / **0.372** | 0.615 / 0.231 | 0.764 / 0.368 | 0.751 / 0.357 | 0.719 / 0.323 |
| TOB | 0.897 / **0.753** | 0.708 / 0.333 | 0.820 / 0.594 | 0.899 / 0.740 | 0.897 / 0.715 | 0.815 / 0.514 | 0.888 / 0.710 |
| MEM | 0.604 / 0.137 | 0.572 / 0.080 | 0.795 / 0.391 | 0.605 / 0.098 | 0.776 / 0.405 | 0.795 / **0.425** | 0.770 / 0.376 |

**Fusion leads its own best single layer on one drug out of four here, and not by enough to call it.** (The one place a fused model does clear the bar is ceftazidime in *E. coli*; see [that section](#results-attention-fusion-ablation-and-shap-in-e-coli-phase-4).) Meropenem: `snps+rna` reaches MCC 0.425 against 0.391 for expression alone. On the other three a single layer is as good or better, and all three layers together is never the winner, which suggests the SNP branch mostly adds noise once expression is in the room.

Two things keep that lead from being a result.

**It does not survive a bootstrap.** Resampling lineage families (`python -m src.bootstrap --cohort khaledi --split lineage`, 2,000 draws, full table in [`results/bootstrap_khaledi_lineage_mcc.csv`](results/bootstrap_khaledi_lineage_mcc.csv)) puts the paired gap at **+0.037 [-0.046, +0.117]**, ahead in 83% of resamples. Suggestive, not significant. The same test on the other three drugs returns gaps of -0.012, +0.013 and -0.012, all straddling zero:

| Drug | Best fused vs best single | Gap | 95% CI | Verdict |
|---|---|---|---|---|
| CIP | `genes+rna` vs `snps` | -0.012 | [-0.119, +0.082] | Inside the noise |
| CTZ | `genes+rna` vs `rna` | +0.013 | [-0.118, +0.095] | Inside the noise |
| TOB | `genes+snps` vs `genes` | -0.012 | [-0.045, +0.020] | Inside the noise |
| MEM | `snps+rna` vs `rna` | **+0.037** | [-0.046, +0.117] | Inside the noise |

**And it is a lead among models anyway.** [The catalogue below](#results-the-catalogue-on-p-aeruginosa) scores 0.659 on meropenem, well clear of every model here.

What the bootstrap does *not* wash out is which layer carries which drug. Expression on meropenem is 0.385 [0.248, 0.486] against the gene table's 0.176 [-0.034, 0.278]; the gene table on tobramycin is 0.769 [0.571, 0.850] against SNPs at 0.377 [0.026, 0.620]. Those gaps are real. The choice of layer matters; the fusing of layers does not.

Clinical error rates for the winning variant on each drug (VME / ME): CIP `snps` 0.26 / 0.23, CTZ `rna` 0.32 / 0.33, TOB `genes` 0.25 / 0.05, MEM `snps+rna` 0.24 / 0.34. These are far worse than the *E. coli* numbers, on a cohort a fifth the size with harder drugs; nothing here is close to usable, and that is the honest read.

That one win is the interesting one, because it is the drug where no single layer holds the answer. It is also the only drug here whose usual mechanism is regulatory rather than acquired, which is exactly the case the third layer was added for.

**Attention weights** (three-layer model, lineage split) track where the signal actually is:

| Drug | genes | snps | rna |
|---|---|---|---|
| CIP | 0.320 | 0.157 | **0.524** |
| CTZ | 0.273 | 0.112 | **0.615** |
| TOB | **0.460** | 0.123 | 0.417 |
| MEM | 0.216 | 0.237 | **0.547** |

Expression takes the largest share on the three drugs where it scores best, and tobramycin, the one drug the gene table wins outright, is the one where genes lead. The weights agree with the ablation, which is reassuring but not independent evidence: as in the *E. coli* section, a weight says how loudly a branch spoke, not whether it was right.

### SHAP: the meropenem result holds up

Random Forest, top 1,000 features, interventional TreeSHAP. For expression the shortlist is ANOVA F and the direction is the correlation between a locus's level and its SHAP value, so "resistant" below means *turning this gene up argues for resistance*.

**Meropenem, expression** (`results/rna_top1000_shap.csv`):

| Rank | Locus | Direction | Mean level in R | in S |
|---|---|---|---|---|
| 2 | ***oprD*** | higher → susceptible | −0.25 | **+0.64** |
| 3 | ***mexB*** | higher → resistant | +0.30 | −0.50 |
| 6 | ***oprM*** | higher → resistant | +0.28 | −0.50 |

Resistant isolates have *oprD* turned down and the MexAB-OprM efflux pump turned up. Porin loss plus efflux is the textbook carbapenem-resistance mechanism in *P. aeruginosa*, and it explains the ablation result exactly: there is no acquired gene to find, so the gene table has nothing to offer, and the answer only exists in the expression layer.

**Ceftazidime, expression** is cleaner still: ***ampC*** is rank 1 with an effect of 0.93, roughly five times the next feature. Derepressed AmpC is the expected ceftazidime mechanism.

The other two layers recover their own textbook answers, which is the sanity check that matters:

- **SNPs → ciprofloxacin:** *gyrA* Thr83Ile (rank 1, present in 93% of resistant and 16% of susceptible isolates), *parC* Ser87Leu (rank 2, 70% vs 3%).
- **Genes → tobramycin:** the *aadB / ant2Ia / aadA* aminoglycoside-modifying enzyme cluster (rank 1, 82% vs 3%), with *intI1*, a class 1 integron, at rank 4. An acquired enzyme on a mobile element, which is exactly why the gene table wins this drug.

**Two things in these lists not to over-read.** The *mer* operon (PA14_154xx, mercury resistance) runs through the ciprofloxacin and tobramycin rankings on both expression and SNPs: that is a mobile element travelling alongside resistance, not a mechanism. And *parC* Ser87Leu ranks first for tobramycin, which it has no business doing, as does *gyrA* Thr83Ile for meropenem. Both are co-selection in multidrug-resistant lineages, the same lineage-reading artefact flagged in the *E. coli* results. The ciprofloxacin and meropenem *gene* lists are mostly anonymous `group_####` families, the signature of lineage markers rather than biology, and those are the two drugs the gene layer handles worst.


## Results: the rule-based yardstick (AMRFinderPlus)

Before believing any model, check it against the book. [AMRFinderPlus](https://github.com/ncbi/amr) 4.2.7 (database 2026-10-29.1) read all 1,933 assemblies and listed the known resistance genes and point mutations it recognised; [`src/rule_based.py`](src/rule_based.py) then applies one blunt rule per drug: *carries a determinant known to hit this drug -> resistant*. No training, no folds.

| Drug | Called R / truly R | MCC | VME | ME | Best ML model (lineage MCC) |
|---|---|---|---|---|---|
| CIP | 721 / 423 | 0.66 | **0.02** | 0.21 | 0.88 (fusion) |
| CTX | 440 / 379 | 0.86 | 0.05 | 0.05 | 0.88 (RF, genes + SNPs) |
| CTZ | 375 / 260 | 0.72 | 0.08 | 0.09 | 0.72 (RF, genes + SNPs) |
| GEN | 268 / 282 | **0.94** | 0.08 | **0.01** | 0.77 (RF, genes + SNPs) |

**The book wins gentamicin outright** (MCC 0.94 vs 0.77): resistance there is essentially one acquired enzyme family, *aac(3)*, and a catalogue lookup finds it with 8 false calls in 1,898 isolates. The ML models were solving an easier problem badly. **The cephalosporins are a tie.** **Ciprofloxacin is the one clear ML win** (0.66 vs 0.88), and the per-gene breakdown in `results/rule_based/CIP_predictions.csv` shows why: the rule convicts on *any* quinolone hit, so a lone *gyrA* S83L (530 calls, 119 of them susceptible) or the borderline *parE* I529L (273 calls, 78 susceptible) is enough. Resistance actually needs mutations to stack up, and that is exactly the kind of counting a model can learn and a yes/no lookup cannot.

Two caveats worth stating plainly. The rule is scored on every labelled isolate at once, while the ML numbers are averages over held-out lineage folds, so the rule gets no error bars (it also never saw the labels, so it cannot overfit them). And the mapping from gene to drug is a judgement call: intrinsic *blaEC* (in 100% of these isolates), efflux pumps and virulence hits are ignored, or every isolate would be called cephalosporin-resistant. Those choices are in `DETERMINANTS` and `IGNORED_CLASSES` in [`src/rule_based.py`](src/rule_based.py), with tests in [`tests/test_rule_based.py`](tests/test_rule_based.py).

## Results: the catalogue on *P. aeruginosa*

The same AMRFinderPlus rule, run on the 414 *P. aeruginosa* assemblies with `--organism Pseudomonas_aeruginosa`, which also switches on that species' point-mutation catalogue. Scored on the same isolates and labels as the models.

| Drug | Called R / truly R | MCC | VME | ME | Best model (lineage MCC) |
|---|---|---|---|---|---|
| CIP | 249 / 199 | **0.642** | 0.04 | 0.37 | 0.575 (`rna`) |
| CTZ | 225 / 165 | **0.432** | 0.12 | 0.47 | 0.410 (`rna`) |
| TOB | 66 / 130 | 0.570 | **0.53** | 0.02 | **0.800** (RF on genes) |
| MEM | 220 / 244 | **0.659** | 0.16 | 0.15 | 0.425 (fusion, `snps+rna`) |

**The catalogue wins three of four.** Meropenem is the sharpest case: the three-layer fusion's one victory over the single layers, 0.425, is well behind a lookup at 0.659. SHAP found the mechanism correctly, and the catalogue found the same mechanism better. A truncated *oprD* is in the book, and a frameshift is trivial to read off an assembly; the model had to infer the same thing from downstream expression.

**Tobramycin is the models' drug**, 0.800 against 0.570, and the failure mode says why: the rule has **VME 0.53**, missing more than half the resistant isolates. Tobramycin resistance in *P. aeruginosa* often runs through MexXY efflux upregulation, which leaves no catalogue-visible gene, so the lookup convicts only the isolates carrying an acquired modifying enzyme. Those it gets nearly perfectly (ME 0.02). The gene table learns the rest.

### What the prevalence check caught

Running this honestly took one correction, and it is worth recording because the first answer looked like a result.

*P. aeruginosa* carries far more resistance genes from birth than *E. coli* does. Beyond the intrinsic genes (*blaPDC*, *blaOXA-50*, *fosA*, *catB7*, *aph(3')-IIb*, plus the Mex efflux pumps), two point mutations flooded the rule:

| Determinant | In this cohort | Call |
|---|---|---|
| `nalC_G71E` | **94%** | Natural polymorphism, not resistance |
| `nalC_S209R` | 67% | Natural polymorphism, not resistance |
| `oprD_V359L` | 39% | Missense; leaves the porin working |

Counted, they convict almost everyone: ceftazidime ME 0.97, meropenem ME 0.95, meropenem MCC 0.168. So *oprD* now counts only when **truncated or frameshifted** — it is the door the carbapenem enters through, and resistance means the door is shut, not that it is a slightly different door.

Both calls were made from biology and from a prevalence table, **without looking at a phenotype label**. `python -m src.rule_based --cohort khaledi --naive` turns them off and reproduces the flooded numbers, so the curation is priced rather than asserted. The table is in [`results/rule_based/khaledi_prevalence.csv`](results/rule_based/khaledi_prevalence.csv) and the rules are in [`src/rule_based.py`](src/rule_based.py) with tests in [`tests/test_rule_based.py`](tests/test_rule_based.py).


## What this does not show

Worth stating in one place, so nobody has to find it in the fine print.

- **The three-layer result rests on 414 isolates, and fewer per drug.** Tobramycin has 130 resistant isolates and meropenem 110 susceptible ones. Confidence intervals are now reported ([`src/bootstrap.py`](src/bootstrap.py)) and they are wide: single-variant intervals span 0.2 to 0.3 MCC, so most of the differences between variants in those tables are not resolvable at this sample size. Read the layer-level findings, not the decimal places.
- **Even at ~1,900 isolates the intervals are wide.** The *E. coli* bootstrap puts CIP on the gene table at 0.400 [0.208, 0.647]. Lineage clustering is why: 1,898 isolates are only 219 independent families, so the effective sample size is far smaller than the row count suggests. Most single-drug comparisons in this project cannot resolve differences below about 0.1 MCC.
- **In *E. coli*, two layers, not three.** That fused model sees SNPs and gene content, both derived from the same assemblies. They are two views of one genome rather than two independent omics, which is part of why fusing them helps so little.
- **The rule-based numbers rest on two judgement calls.** Excluding the common *nalC* substitutions and requiring *oprD* to be truncated are defensible and were made label-blind, but a different microbiologist might draw the lines elsewhere, and meropenem in particular moves a long way (MCC 0.168 to 0.659) depending on where they go. `--naive` shows the other end.
- **The expression data was not generated under the antibiotics in question.** Khaledi et al. profiled isolates in standard growth conditions, so "efflux pump turned up" is a property of the strain, not a measured response to the drug.
- **The fusion model has not earned its complexity, and this has now been checked properly.** It ties a Random Forest on AUROC, loses on false alarms, and its apparent VME edge was a decision-threshold effect: at a matched false-alarm rate the forest wins on three of four drugs. A simpler model, trained in seconds rather than on a GPU, is the better choice on this data.
- **Run-to-run noise is ~0.01 AUROC and ~0.1 MCC.** Any gap smaller than that in the tables above is not a result.
- **The rule-based yardstick has no error bars.** It is scored once on every labelled isolate, while the model numbers are averages over held-out lineage folds. The comparison is indicative, not a paired test.
- **Two cohorts, both European and both convenience samples.** Nothing here speaks to how these models behave on isolates from elsewhere, and population structure is exactly the thing that broke generalization in the original paper.
- **No clinical claim of any kind.** The VME and ME columns are there because they are the right way to read a resistance classifier, not because anything here is fit for diagnostic use.

## Roadmap

**Phase 1 — WGS baseline (done, results in `results/`)**
- [x] Environment setup (conda on laptop, Apptainer container + SLURM scripts on Explorer)
- [x] Data download and caching
- [x] Lineage-aware cross-validation splits
- [x] Encodings: label, one-hot, FCGR (SNP profile → 64×64 image)
- [x] LR / SVM / RF baselines
- [x] CNNs: 1D replication of the paper + 2D FCGR CNN
- [x] Phase 1 results in `results/` (`baselines`, `cnn`, `summary.csv`); the random-vs-lineage gap in `summary.csv` is the generalization gap Ren et al. reported

**Phase 2 — pangenome & reference SNPs (done, results in `results/`)**
- [x] Assembly QC, Bakta annotation, Panaroo pangenome → gene presence/absence table
- [x] SNP calling vs K-12 MG1655 (Snippy) on the same isolates
- [x] Baselines on pangenome / SNPs / combined, with in-fold chi-squared feature selection
- [x] Top-feature sanity check per drug (`src/top_features.py`)

**Phase 3–4 — fusion & interpretation (done, both cohorts)**
- [x] Attention fusion network (`src/fusion.py`, `src/models.py::AttentionFusion`)
- [x] SHAP analysis (`src/explain.py`) — global + per-sample feature attribution, to check whether top features match known AMR genes/SNPs
- [x] Ablation driver (`src/ablation.py`) — every non-empty subset of the omics sources (3 variants in *E. coli*, all 7 in *P. aeruginosa*)
- [x] Fusion / SHAP / ablation run on Explorer (`bash slurm/run_phase34.sh`); numbers in [Results](#results-attention-fusion-ablation-and-shap-in-e-coli-phase-4)
- [x] Rule-based baseline (AMRFinderPlus) — [results above](#results-the-rule-based-yardstick-amrfinderplus); it beats the models on GEN, ties on CTX/CTZ, loses on CIP
- [x] Transcriptomics cohort found and expression layer built — [docs/transcriptomics_cohort.md](docs/transcriptomics_cohort.md).
  Khaledi et al. 2020's 414 *P. aeruginosa* isolates: expression (GEO GSE123544), genomes
  (SRA PRJNA526797), S/R labels for CIP, CTZ, TOB and MEM. A different species, so a parallel
  study rather than extra rows; no *E. coli* cohort pairs all three.
  `scripts/get_pseudomonas_data.sh` + `src/prepare_rna.py` build it; expression alone gives
  AUROC 0.947 (TOB), 0.893 (CIP), 0.889 (MEM), 0.797 (CTZ) on a random split.
  Run it on Explorer with `slurm/rna.sbatch` then `slurm/rna_baselines.sbatch`.
- [x] Assemble those 414 genomes through the Phase 2 pipeline — 414/414 passed QC (median 6.76 Mb, 90 contigs, N50 449 kb);
  Bakta annotation, Panaroo pangenome (21,360 gene families) and Snippy vs PA14 all complete, giving real
  lineage families (102 of them) and the gene and SNP layers
- [x] Baselines on all four *P. aeruginosa* layers, both splits — [results above](#results-three-layers-in-p-aeruginosa)
- [x] Full seven-variant ablation with attention weights — [results above](#results-three-layers-in-p-aeruginosa)
- [x] SHAP on all four *P. aeruginosa* layers — recovers *oprD* / *mexB* / *oprM* for meropenem and *ampC* for ceftazidime

**Phase 5 — checking the claims (done)**
- [x] Rule-based yardstick (AMRFinderPlus) on the *P. aeruginosa* assemblies — [results above](#results-the-catalogue-on-p-aeruginosa); it beats the models on CIP, CTZ and MEM, and loses only on TOB
- [x] Matched operating points — the VME edge did not survive it ([`src/operating_points.py`](src/operating_points.py)); only ciprofloxacin shows a real fusion advantage
- [x] Prevalence check on every rule-based determinant, so a gene in 94% of isolates cannot quietly become a prediction

**Still open, and deliberately so**
- [x] Confidence intervals on **both** cohorts ([`src/bootstrap.py`](src/bootstrap.py)) — lineage-clustered, paired against the best single layer. Every *P. aeruginosa* gap straddles zero, meropenem's included. In *E. coli*, ceftazidime clears the bar at +0.102 [+0.044, +0.159], the one real fusion win in the project.

**Still open**
- [ ] **No external validation cohort.** Both cohorts are European convenience samples. Population structure is exactly what broke generalization in Ren et al., so this is the gap that most limits what any of this means elsewhere. It needs a third cohort and a rerun of the whole pipeline, so it is a new phase rather than a loose end.

**Considered and rejected**
- ~~Delete `src/fusion.py` as redundant~~ — the ablation's `genes+snps` variant covers the same ground, but `fusion.py` produced the committed numbers in [`results/fusion/`](results/fusion) that this README quotes, and it is wired into `slurm/fusion.sbatch`, `run_phase34.sh` and the pipeline diagram. Deleting it would make published results unreproducible to save a file.

## Author

**Mayank Gandhi**
[LinkedIn](https://www.linkedin.com/in/mayankgandhi0713) · [GitHub](https://github.com/mayankgandhi13)
