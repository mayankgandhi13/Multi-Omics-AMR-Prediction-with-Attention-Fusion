"""
The rule-based baseline's reading of AMRFinderPlus reports: does the right
determinant convict the right drug, do the hits that prove nothing (intrinsic
AmpC, efflux pumps, virulence genes) stay out, and does a missing report stay
missing rather than quietly becoming "susceptible"?

The rows below are real AMRFinderPlus output shapes from this cohort.
"""
import pandas as pd

from src.rule_based import (DETERMINANTS, INTRINSIC, determinant_names, labels_of,
                            prevalence, read_hits)

COLUMNS = ["Name", "Element symbol", "Type", "Subtype", "Class", "Subclass"]

CTX_M = ["iso1", "blaCTX-M-15", "AMR", "AMR", "BETA-LACTAM", "CEPHALOSPORIN"]
GYRA = ["iso1", "gyrA_S83L", "AMR", "POINT", "QUINOLONE", "QUINOLONE"]
AAC3 = ["iso1", "aac(3)-IId", "AMR", "AMR", "AMINOGLYCOSIDE", "GENTAMICIN"]
STRA = ["iso1", "aph(3'')-Ib", "AMR", "AMR", "AMINOGLYCOSIDE", "STREPTOMYCIN"]
AAC6_CR = ["iso1", "aac(6')-Ib-cr5", "AMR", "AMR", "AMINOGLYCOSIDE/QUINOLONE",
           "AMIKACIN/KANAMYCIN/QUINOLONE/TOBRAMYCIN"]
AMPC = ["iso1", "blaEC-5", "AMR", "AMR", "BETA-LACTAM", "CEPHALOSPORIN"]
EFFLUX = ["iso1", "acrF", "AMR", "AMR", "EFFLUX", "EFFLUX"]
VIRULENCE = ["iso1", "eilA", "VIRULENCE", "VIRULENCE", "NA", "NA"]


def _table(rows):
    table = pd.DataFrame(rows, columns=COLUMNS)
    table.columns = [c.lower() for c in table.columns]
    return table


def test_acquired_determinants_convict_their_own_drug():
    words = labels_of(_table([CTX_M, GYRA, AAC3]))
    assert words & DETERMINANTS["CTX"] and words & DETERMINANTS["CTZ"]
    assert words & DETERMINANTS["CIP"] and words & DETERMINANTS["GEN"]


def test_streptomycin_gene_does_not_convict_gentamicin():
    # aph(3'')-Ib hits streptomycin and leaves gentamicin alone; calling it
    # gentamicin resistance would be the classic overcall.
    assert not labels_of(_table([STRA])) & DETERMINANTS["GEN"]


def test_slash_lists_are_split_into_separate_drug_words():
    # aac(6')-Ib-cr is both an aminoglycoside enzyme and a quinolone one.
    words = labels_of(_table([AAC6_CR]))
    assert words & DETERMINANTS["CIP"]
    assert not words & DETERMINANTS["GEN"]      # amikacin/kanamycin/tobramycin, not gentamicin


def test_intrinsic_ampc_efflux_and_virulence_prove_nothing():
    # Every E. coli in the cohort carries blaEC and efflux pumps, so counting
    # them would call every isolate resistant.
    assert labels_of(_table([AMPC, EFFLUX, VIRULENCE])) == set()


def test_empty_report_means_no_determinants():
    assert labels_of(_table([])) == set()


def test_missing_file_is_reported_not_treated_as_susceptible(tmp_path):
    _table([AAC3]).to_csv(tmp_path / "iso1.tsv", sep="\t", index=False)
    hits, missing = read_hits(tmp_path, ["iso1", "iso2"])
    assert list(hits) == ["iso1"] and missing == ["iso2"]
    assert labels_of(hits["iso1"]) & DETERMINANTS["GEN"]


def test_determinant_names_lists_only_the_guilty_genes(tmp_path):
    _table([AAC3, CTX_M, AMPC]).to_csv(tmp_path / "iso1.tsv", sep="\t", index=False)
    hits, _ = read_hits(tmp_path, ["iso1"])
    assert determinant_names(hits["iso1"], DETERMINANTS["GEN"]) == "aac(3)-IId"
    assert determinant_names(hits["iso1"], DETERMINANTS["CTX"]) == "blaCTX-M-15"


# --- the second cohort -------------------------------------------------------
# P. aeruginosa is born with far more resistance genes than E. coli, so the rule
# needs its own list of what to ignore. Counting those would call the whole
# cohort resistant, which is the failure these tests are here to catch.

PDC = ["iso1", "blaPDC-3", "AMR", "AMR", "BETA-LACTAM", "CEPHALOSPORIN"]
OXA50 = ["iso1", "blaOXA-50", "AMR", "AMR", "BETA-LACTAM", "BETA-LACTAM"]
APH3IIB = ["iso1", "aph(3')-IIb", "AMR", "AMR", "AMINOGLYCOSIDE", "KANAMYCIN"]
AADB = ["iso1", "aadB", "AMR", "AMR", "AMINOGLYCOSIDE",
        "GENTAMICIN/KANAMYCIN/TOBRAMYCIN"]
VIM = ["iso1", "blaVIM-2", "AMR", "AMR", "BETA-LACTAM", "CARBAPENEM"]

PA = INTRINSIC["khaledi"]


def test_pseudomonas_birthright_genes_are_not_evidence():
    # Every P. aeruginosa carries these. A rule that counts blaPDC calls all 414
    # isolates ceftazidime-resistant and scores worse than a coin.
    assert labels_of(_table([PDC, OXA50, APH3IIB]), PA) == set()


def test_an_acquired_enzyme_still_counts_in_pseudomonas():
    # aadB is picked up, not inherited, and it does hit tobramycin.
    assert labels_of(_table([AADB]), PA) & DETERMINANTS["TOB"]


def test_a_carbapenemase_convicts_for_meropenem():
    assert labels_of(_table([VIM]), PA) & DETERMINANTS["MEM"]


def test_kanamycin_only_genes_do_not_convict_for_tobramycin():
    # The same trap as strA/gentamicin in E. coli: right class, wrong drug.
    assert not labels_of(_table([APH3IIB]), PA) & DETERMINANTS["TOB"]


def test_the_ecoli_list_would_miss_the_pseudomonas_ones():
    # Guard against someone quietly reusing one cohort's list for the other.
    assert labels_of(_table([PDC]), INTRINSIC["moradigaravand"]) != set()
    assert labels_of(_table([PDC]), PA) == set()


def test_prevalence_flags_a_gene_everyone_has(tmp_path):
    for i in range(4):
        _table([PDC, AADB] if i == 0 else [PDC]).to_csv(
            tmp_path / f"iso{i}.tsv", sep="\t", index=False)
    hits, _ = read_hits(tmp_path, [f"iso{i}" for i in range(4)])
    table = prevalence(hits, PA).set_index("determinant")
    assert table.loc["blaPDC-3", "fraction"] == 1.0
    assert table.loc["blaPDC-3", "counted"] == "no"     # ignored, as it should be
    assert table.loc["aadB", "counted"] == "yes"


# --- the judgement calls about point mutations -------------------------------

NALC = ["iso1", "nalC_G71E", "AMR", "POINT", "BETA-LACTAM", "CARBAPENEM"]
OPRD_MISSENSE = ["iso1", "oprD_V359L", "AMR", "POINT", "BETA-LACTAM", "CARBAPENEM"]
OPRD_STOP = ["iso1", "oprD_W277Ter", "AMR", "POINT", "BETA-LACTAM", "CARBAPENEM"]
OPRD_FRAMESHIFT = ["iso1", "oprD_G58AfsTer36", "AMR", "POINT_DISRUPT", "BETA-LACTAM",
                   "CARBAPENEM"]


def test_a_polymorphism_in_most_isolates_is_not_a_determinant():
    # nalC_G71E sits in 94% of this cohort. Counting it calls nearly everyone
    # carbapenem resistant, which is how it was caught.
    assert labels_of(_table([NALC]), PA) == set()


def test_a_shut_door_counts_but_a_slightly_different_door_does_not():
    # oprD is the porin meropenem enters through. A stop codon or a frameshift
    # shuts it; one swapped amino acid usually leaves it working.
    assert labels_of(_table([OPRD_STOP]), PA) & DETERMINANTS["MEM"]
    assert labels_of(_table([OPRD_FRAMESHIFT]), PA) & DETERMINANTS["MEM"]
    assert not labels_of(_table([OPRD_MISSENSE]), PA) & DETERMINANTS["MEM"]


def test_naive_mode_counts_everything_so_the_curation_can_be_priced():
    for row in (NALC, OPRD_MISSENSE):
        assert labels_of(_table([row]), PA, curated=False) & DETERMINANTS["MEM"]


def test_curation_leaves_acquired_genes_alone():
    # The judgement calls are about point mutations in the bug's own genes.
    # A carbapenemase it picked up from somewhere else still convicts.
    assert labels_of(_table([VIM]), PA) & DETERMINANTS["MEM"]
    assert labels_of(_table([AADB]), PA) & DETERMINANTS["TOB"]
