# Is there a cohort for the transcriptomics layer?

Checked 2026-12-17. Short answer: **yes, but not in *E. coli***.

The third omics layer needs isolates with all three of genome, RNA-seq and a measured resistance phenotype, for the same bacterium. One public cohort has all three and is ready to use; nothing comparable exists for *E. coli*.

## The cohort that works: Khaledi et al. 2020 (*P. aeruginosa*)

[Khaledi et al., *EMBO Molecular Medicine* 12:e10264](https://doi.org/10.15252/emmm.201910264) sequenced the genomes **and** transcriptomes of 414 clinical *Pseudomonas aeruginosa* isolates and measured MICs by agar dilution (CLSI). Everything needed is public and, unusually, already processed:

| Layer | Where | What you get |
|---|---|---|
| Expression | GEO [GSE123544](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE123544) | `GSE123544_ProcessedDataMatrix_clinical_isolates.xlsx` (14 MB): one row per locus, one column per isolate, 414 isolates. No read processing needed. |
| Genomes | SRA [PRJNA526797](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA526797) | DNA reads; assembly and SNP calling would reuse the Phase 2 pipeline as is. |
| Phenotypes | [hzi-bifo/Fighting_PA_AMR_paper](https://github.com/hzi-bifo/Fighting_PA_AMR_paper) → `resistance_table/pheno_table_CLSI.txt` | 414 isolates x 4 drugs, already binarised S vs R (and variants for how to treat "intermediate"). |

The three sources key on the same isolate names (`CH2500`, `CF592_Iso2`, ...), so joining them is a merge, not a detective job.

Labelled isolates per drug (S vs R, counted from the table itself): ciprofloxacin 358 (199 R / 159 S), ceftazidime 334 (165 R / 169 S), tobramycin 406 (130 R / 276 S), meropenem 354 (244 R / 110 S). Isolates called "intermediate" are left out, as elsewhere in this project.

**Two of those drugs are ours.** Ciprofloxacin and ceftazidime appear in both cohorts, so the Phase 1/2 story about target mutations versus acquired genes can be asked again in a second species, with expression added.

## What it costs, and what it cannot do

- **It is a different organism.** Gene families and SNP positions do not line up with the *E. coli* tables, so this is a parallel study on the same code, not extra rows for the existing one. `src/ablation.py` already expands to the full seven variants once an `"rna"` source exists, so the code change is small; the data preparation is the work.
- **Cheap first step:** expression + phenotype only. Download, join, run the existing baselines. Hours, no cluster time beyond a normal job.
- **Full three-layer version:** assemble 414 genomes, annotate, run Panaroo and Snippy. That is the Phase 2 pipeline again at a fifth of the scale, so roughly a day of cluster time.

## Why not *E. coli*

- No public *E. coli* cohort pairs clinical isolates' genomes with RNA-seq **and** susceptibility results. The large *E. coli* resources (the Liverpool 762-isolate set, the 11,087-isolate GEAR-base collection, the Moradigaravand cohort used here) are genome plus phenotype only.
- The closest *E. coli* match is [Suzuki et al. 2014](https://doi.org/10.1038/ncomms6792) (GEO [GSE59408](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE59408), genomes in DDBJ `PRJDB2980`): 44 strains evolved in the laboratory under 11 antibiotics, with expression profiles and MICs. It is the right species with the wrong design: microarrays rather than RNA-seq, 44 laboratory strains rather than clinical isolates, and far too few to split by lineage.

## Recommendation

Do the cheap step first: build an expression-only dataset for the *P. aeruginosa* cohort and run the existing baselines on ciprofloxacin and ceftazidime. If expression carries real signal there, add the genome layers and run the full seven-variant ablation the README promises. If it does not, that is worth reporting too, and it cost a day.
