# The pipeline, step by step

![The whole pipeline](pipeline.png)

The figure is drawn by [`make_pipeline.py`](make_pipeline.py); edit the cards there and re-render with:

```bash
python docs/make_pipeline.py      # writes pipeline.svg, and pipeline.png if rsvg-convert is installed
```

Everything below runs on Northeastern's Explorer cluster through SLURM, inside one Apptainer image for the Python stack plus one BioContainers image per bioinformatics tool. Data lives on `/scratch`, which is roomy and fast but gets purged, so every step is restartable and re-fetches what it needs. Times are what these runs actually took, not estimates.

---

## Phase 1 — a published SNP matrix (done)

The warm-up: reproduce Ren et al. 2022 on 809 *E. coli* isolates, and find out how much of their accuracy is really family resemblance.

| Step | Command | What happens | Time |
|---|---|---|---|
| Fetch | `bash scripts/get_data.sh` | 809 isolates x ~61k SNP positions, R/S labels for CIP, CTX, CTZ, GEN | seconds |
| Prepare | `python -m src.prepare` | Caches `dataset.npz`; groups isolates into clonal families by SNP distance | ~1 min |
| Baselines | `sbatch slurm/baselines.sbatch` | LR, SVM, RF on label and one-hot encodings, 5 folds, 4 drugs, 2 splits | minutes |
| CNNs | `sbatch slurm/cnn.sbatch` | The paper's 1D CNN and a 2D CNN on FCGR images, on a GPU | ~40 min |

Whole phase: `bash slurm/run_all.sh`, about 44 minutes end to end.

**What it showed.** Random split AUROC 0.78–0.95, lineage split 0.67–0.83. The gap is the generalisation gap: a model that looks strong on a shuffled split is partly recognising families. CNNs never beat the Random Forest.

---

## Phase 2 — build the evidence from raw reads (done)

1,936 *E. coli* isolates from Moradigaravand et al. 2018, this time starting from sequencing reads, so the gene content is ours to compute rather than take on trust.

| Step | Command | What happens | Time |
|---|---|---|---|
| Tool images | `sbatch slurm/bio_images.sbatch` | Pulls fastp, Shovill, Bakta, Panaroo, Snippy, AMRFinderPlus; fetches the reference genome | ~10 min |
| Assemble | `bash slurm/run_assembly.sh` | Per isolate: download reads from ENA, trim with fastp, assemble with Shovill. One array task each, 40 at a time | 7–20 min per isolate |
| QC | `sbatch slurm/qc.sbatch` | Keeps assemblies that look like a whole, clean genome (length, contig count, N50). 1,921 of 1,936 passed | ~5 min |
| Annotate | `bash slurm/run_annotation.sh` | Bakta names the genes in each genome, 4,400–5,100 per isolate | 13–71 min per isolate |
| Pangenome | `sbatch slurm/pangenome.sbatch` | Panaroo builds the gene presence/absence table: 32,939 families across 1,923 genomes | hours |
| SNPs | `bash slurm/run_snps.sh` | Snippy calls variants against K-12 MG1655 | hours |
| Datasets | `src.prepare_pangenome`, `src.prepare_snps` | `pangenome.npz` (7,700 gene patterns), `snps.npz` (322k positions), `combined.npz` | ~10 min |
| Baselines | `sbatch --export=ALL,DATASET=pangenome,TOP=1000 slurm/baselines.sbatch` | Same three models on each table | minutes |

**What it showed.** Lineage-split AUROC with in-fold feature selection: genes carry CTX, CTZ and GEN (0.91–0.96); SNPs carry CIP (0.98). Gluing the tables together without weighting lets the 322k SNPs drown the 7,700 genes, which is the argument for attention fusion.

---

## Phase 3 — the expression layer (expression done, genomes running)

No public *E. coli* cohort has genomes, RNA-seq and phenotypes together, so this layer uses Khaledi et al.'s 414 *P. aeruginosa* isolates. A different species, so it is a parallel study rather than extra rows. See [transcriptomics_cohort.md](transcriptomics_cohort.md).

| Step | Command | What happens | Time |
|---|---|---|---|
| Fetch + build | `sbatch slurm/rna.sbatch` | Downloads the GEO expression matrix and the CLSI labels, turns counts into log2 CPM, drops loci that barely move: 414 x 5,228 | ~1 min |
| Baselines | `sbatch slurm/rna_baselines.sbatch` | LR, SVM, RF on expression alone, 4 drugs | ~30 s per drug |
| Genomes | `COHORT=khaledi bash slurm/run_assembly.sh` | The same assembly pipeline, with PA14 as reference and a 6.3 Mb genome size | ~3 h for 414 |

**What it showed so far.** Expression alone reaches AUROC 0.95 (tobramycin), 0.89 (ciprofloxacin), 0.89 (meropenem), 0.80 (ceftazidime) on a random split. Lineage families need the genomes, which is why they are being assembled now.

---

## Phase 4 — models, fusion and interpretation (done for the genome layers)

| Step | Command | What happens | Time |
|---|---|---|---|
| Fusion | `sbatch slurm/fusion.sbatch` | One encoder per data source and an attention layer that learns, per isolate, how much to trust each | ~1 min per task |
| SHAP | `sbatch slurm/explain.sbatch` | Interventional TreeSHAP: which features drive predictions, and which way | ~10 min per dataset |
| Ablation | `sbatch slurm/ablation.sbatch` | The same network on every subset of sources: 3 variants now, 7 once expression joins | ~2 min per task |
| Rule-based | `sbatch slurm/amrfinder.sbatch`, then `sbatch slurm/rule_based.sbatch` | AMRFinderPlus looks up known resistance genes and mutations: no training at all | ~40 min |
| Summary | `sbatch slurm/summarize.sbatch` | Gathers every `*_metrics.csv` into `results/summary.csv` | seconds |

Phases 3–4 in one go: `bash slurm/run_phase34.sh` (fusion, then SHAP, then ablation, then the summary; a small launcher job works around the cluster's limit of 8 queued GPU tasks).

**What it showed.** Fusion ties the best Random Forest on AUROC but misses fewer resistant isolates. The rule-based yardstick beats every model on gentamicin, ties on the cephalosporins, and loses badly on ciprofloxacin, where resistance needs several mutations to stack up and a yes/no lookup cannot count. Both results are in the [README](../README.md#results-attention-fusion-ablation-and-shap-phase-4).

---

## Two rules everything obeys

**Lineage-aware splits.** Clonal families never straddle train and test. Every experiment also runs on a plain random split, and the gap between the two is reported rather than hidden: it is the difference between a model that learned biology and one that learned to recognise relatives.

**Clinical error rates.** Alongside AUROC, AUPRC, MCC and F1, every model reports VME (truly resistant, called susceptible: the dangerous mistake) and ME (truly susceptible, called resistant: the costly one). A model can win on AUROC and still be the wrong one to deploy.
