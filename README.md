# AMR Genome Benchmark

**Lineage-aware ML, attention fusion and a rule-based catalogue yardstick for predicting antibiotic resistance from bacterial genomes.**

> **Status:** the *E. coli* genome layers are built and scored, and every model has been checked against a rule-based baseline (results in [`results/`](results)). The expression layer exists for a second cohort, in a different species. See the [Roadmap](#roadmap) for what is run versus pending.

Can you read antibiotic resistance straight off a bacterium's DNA? This project builds the models that try, and then checks them against the thing they are supposed to replace: a lookup in the known-resistance-gene catalogue. Two genomic layers (SNPs and pangenome gene content) are fused with a per-prediction attention layer; a third layer, gene expression, is built for a separate *P. aeruginosa* cohort.

**The headline finding is not that the model wins.** On gentamicin the catalogue beats every model outright (MCC 0.94 vs 0.77). On the cephalosporins it is a tie. Ciprofloxacin is the one clear machine-learning win, and there is a mechanistic reason why. Details in [Results](#results-the-rule-based-yardstick-amrfinderplus).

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

A model that sees one kind of evidence can miss crimes the others would catch. The **attention fusion** model is a lead detective who decides, case by case, which evidence to trust most. Today that detective works from the first two kinds of evidence; the phone records are in a different case file (a *P. aeruginosa* cohort), for want of a single set of isolates with all three.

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

The third omics layer, gene expression, is built and scored on its own ([docs/transcriptomics_cohort.md](docs/transcriptomics_cohort.md)), but in *P. aeruginosa* rather than *E. coli*: no public cohort pairs all three layers in one species. It is a parallel study, not a third branch of the fused model, and the seven-variant ablation stays out of reach until that changes.

## Target Antibiotics

The four antibiotics were chosen because each one tests a different resistance mechanism.

| Antibiotic | Class | Primary resistance mechanism |
|---|---|---|
| Ciprofloxacin (CIP) | Fluoroquinolone | Target mutation (*gyrA* / *parC* SNPs) |
| Cefotaxime (CTX) | 3rd-gen cephalosporin | ESBL enzymatic inactivation |
| Ceftazidime (CTZ) | 3rd-gen cephalosporin | ESBL + AmpC beta-lactamases |
| Gentamicin (GEN) | Aminoglycoside | Aminoglycoside-modifying enzymes |

## Approach

### The layers

| Layer | What it captures | Representation | In the fused model? |
|---|---|---|---|
| **WGS** | SNPs, resistance gene sequences, sequence composition | SNP table; 64×64 FCGR image for the CNN | Yes |
| **Pangenome** | Presence/absence of core and accessory genes, including plasmid-borne resistance genes | Binary vector (~5,000 genes) | Yes |
| **Transcriptomics** | Gene expression under antibiotic stress, such as efflux pump upregulation | Normalized expression, in-fold ANOVA shortlist | Not yet, and in a different species |

### Model architecture

What runs today, on *E. coli*:

```
       SNPs                 Pangenome genes
         │                        │
     MLP branch              MLP branch
         │                        │
         └──── Attention fusion ──┘
                     │
              Classifier head
                     │
       Resistance probability (0–1)
```

The attention fusion layer learns a weight for each branch **per prediction**: target-mutation resistance should lean on SNPs, acquired-gene resistance on the pangenome. A third MLP branch slots in unchanged the day an *E. coli* cohort with expression data exists; the code already takes an arbitrary set of sources ([`src/ablation.py`](src/ablation.py) enumerates every non-empty subset).

A word of caution on the attention weights. They are readable, but they are not an explanation: a weight says how loudly a branch spoke, not whether it was right. On these data they also swing by up to ±0.17 between folds. Treat them as a hint, and see [Results](#results-attention-fusion-ablation-and-shap-phase-4).

### Explainability

Interventional TreeSHAP ([`src/explain.py`](src/explain.py)) gives global feature importance and per-sample attribution. The question it answers here is blunt: **did the model learn the mechanism, or the family tree?** For ciprofloxacin it recovers *gyrA* D87N, *gyrA* S83L and *parC* S80I, the textbook quinolone mutations. For the other three drugs the SNP-only models lean on those same mutations, which have nothing to do with cephalosporins or gentamicin, so there the model is reading lineage. Numbers in [Results](#results-attention-fusion-ablation-and-shap-phase-4).

### Ablation study

Every non-empty subset of the available sources, on identical folds ([`src/ablation.py`](src/ablation.py)). With two layers that is three variants, all run:

1. SNPs only (closest to the original paper)
2. Pangenome genes only
3. Genes + SNPs (the fused model)

A third layer would take this to the full seven. The driver already enumerates subsets generically, so nothing but the data is missing.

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
```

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
│   ├── top_features.py  # which genes/SNPs a Random Forest leans on, per drug
│   ├── fusion.py        # Phase 4: attention fusion of genes + SNPs
│   ├── explain.py       # SHAP: signed per-prediction feature credit, global + per-sample
│   └── ablation.py      # every non-empty subset of the omics sources, same folds
├── tests/               # pytest unit tests (encoding, splits, metrics, models, ablation)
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
- **[BV-BRC (PATRIC)](https://www.bv-brc.org)**: *E. coli* genomes with laboratory-measured AMR phenotypes
- **[NCBI GEO / SRA](https://www.ncbi.nlm.nih.gov/geo)**: RNA-seq data

## Results: attention fusion, ablation and SHAP (Phase 4)

All on the Moradigaravand cohort (~1,900 isolates), the same folds as the Phase 2 baselines, mean over 5 folds. Every number below is in [`results/summary.csv`](results/summary.csv), [`results/fusion/`](results/fusion), [`results/ablation/`](results/ablation) and `results/*_shap.csv`. The lineage split is the honest one: families never straddle train and test.

**Fusion vs the best plain model.** The fusion network ties a Random Forest on genes + top-1,000 SNPs, but doesn't beat it. Where it earns its keep is VME, the "smoke alarm silent during a fire" error:

| Lineage split | Fusion AUROC | RF (genes + SNPs, top 1000) AUROC | Fusion VME | RF VME |
|---|---|---|---|---|
| CIP | 0.966 | 0.963 | **0.10** | 0.17 |
| CTX | 0.959 | 0.967 | 0.13 | 0.13 |
| CTZ | 0.927 | 0.940 | **0.15** | 0.27 |
| GEN | 0.929 | 0.957 | **0.15** | 0.19 |

The price is more false alarms (ME): fusion 0.03 / 0.04 / 0.12 / 0.12 vs RF 0.02 / 0.02 / 0.04 / 0.04 for CIP / CTX / CTZ / GEN. In other words, fusion leans towards calling "resistant" when unsure.

**Whose evidence does the lead detective trust?** Mean attention weight on genes vs SNPs (lineage split): CIP 0.73 / 0.27, CTX 0.79 / 0.21, CTZ 0.69 / 0.31, GEN 0.85 / 0.15. Genes win everywhere, GEN most of all (one acquired gene, *aac(3)-IId*, does most of the work). The weights swing between folds (up to ±0.17 for CIP), so read them as a hint, not a verdict: an attention weight says how loud each witness is, not how right.

**Ablation: does each layer pull its weight?** The same network fed one source or both (lineage AUROC):

| | Genes only | SNPs only | Genes + SNPs |
|---|---|---|---|
| CIP | 0.857 | 0.957 | 0.962 |
| CTX | 0.942 | 0.849 | 0.948 |
| CTZ | 0.914 | 0.840 | 0.937 |
| GEN | 0.934 | 0.790 | 0.933 |

SNPs carry ciprofloxacin (a target-mutation drug); genes carry the three acquired-gene drugs. Fusing both clearly helps only for CTZ. Two runs of the identical model differ by up to ~0.01 AUROC (~0.1 MCC), so smaller gaps are noise.

**SHAP: did the models learn biology?** Mostly, yes (Random Forest, top 1,000 features, interventional TreeSHAP):
- CIP: *gyrA* D87N, *gyrA* S83L, *parC* S80I, the textbook quinolone mutations
- CTX / CTZ: *blaCTX-M-15*, *mobQ*, *wbuC*
- GEN: *aac(3)-IId* (plus *aac(3)-IIe/IIg* in the combined table)
- SNP-only models for CTX/CTZ/GEN lean on *gyrA*/*parC* too. Those mutations don't touch cephalosporins or gentamicin; they most likely ride along in the same multidrug-resistant lineages, so the model is reading the family, not the mechanism.
- Phase 1 (Giessen SNPs): the top features are anonymous positions more common in susceptible isolates, which look like lineage markers. That fits Phase 1's big drop on the lineage split.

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

## What this does not show

Worth stating in one place, so nobody has to find it in the fine print.

- **Two layers, not three.** The fused model sees SNPs and gene content, both derived from the same assemblies. They are two views of one genome rather than two independent omics, which is part of why fusing them helps so little.
- **The fusion model has not earned its complexity.** It ties a Random Forest on AUROC and loses on false alarms. Its one real edge is VME, and some of that may be a decision-threshold effect rather than a better model: a classifier that leans towards "resistant" when unsure buys VME with ME. Matching operating points before claiming the win is the next thing to do.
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

**Phase 3–4 — fusion & interpretation (genome layers done; transcriptomics pending)**
- [x] Attention fusion network (`src/fusion.py`, `src/models.py::AttentionFusion`)
- [x] SHAP analysis (`src/explain.py`) — global + per-sample feature attribution, to check whether top features match known AMR genes/SNPs
- [x] Ablation driver (`src/ablation.py`) — every non-empty subset of the omics sources (3 variants today, 7 once transcriptomics exists)
- [x] Fusion / SHAP / ablation run on Explorer (`bash slurm/run_phase34.sh`); numbers in [Results](#results-attention-fusion-ablation-and-shap-phase-4)
- [x] Rule-based baseline (AMRFinderPlus) — [results above](#results-the-rule-based-yardstick-amrfinderplus); it beats the models on GEN, ties on CTX/CTZ, loses on CIP
- [x] Transcriptomics cohort found and expression layer built — [docs/transcriptomics_cohort.md](docs/transcriptomics_cohort.md).
  Khaledi et al. 2020's 414 *P. aeruginosa* isolates: expression (GEO GSE123544), genomes
  (SRA PRJNA526797), S/R labels for four drugs, two of them ours (CIP, CTZ). A different
  species, so a parallel study rather than extra rows; no *E. coli* cohort pairs all three.
  `scripts/get_pseudomonas_data.sh` + `src/prepare_rna.py` build it; expression alone gives
  AUROC 0.95 (TOB), 0.89 (CIP), 0.89 (MEM), 0.80 (CTZ) on a random split.
  Run it on Explorer with `slurm/rna.sbatch` then `slurm/rna_baselines.sbatch`.
- [ ] Assemble those 414 genomes (Phase 2 pipeline) for lineage families and the gene/SNP layers
- [ ] Full seven-variant ablation once all three layers exist

## Author

**Mayank Gandhi**
[LinkedIn](https://www.linkedin.com/in/mayankgandhi0713) · [GitHub](https://github.com/mayankgandhi13)
