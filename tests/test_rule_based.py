"""
The rule-based baseline's reading of AMRFinderPlus reports: does the right
determinant convict the right drug, and does a missing report stay missing
rather than quietly becoming "susceptible"?
"""
import pandas as pd

from src.rule_based import DETERMINANTS, determinant_names, labels_of, read_hits

COLUMNS = ["Name", "Element symbol", "Class", "Subclass"]


def _report(rows):
    return pd.DataFrame(rows, columns=COLUMNS)


def _write(folder, isolate, rows):
    path = folder / f"{isolate}.tsv"
    _report(rows).to_csv(path, sep="\t", index=False)
    return path


def test_labels_prefers_the_narrower_subclass():
    table = _report([["iso1", "blaCTX-M-15", "BETA-LACTAM", "CEPHALOSPORIN"],
                     ["iso1", "qnrS1", "QUINOLONE", ""]])
    table.columns = [c.lower() for c in table.columns]
    # Subclass when it is filled in, Class when it is blank.
    assert labels_of(table) == {"CEPHALOSPORIN", "QUINOLONE"}


def test_each_drug_convicts_only_its_own_determinants():
    cephalosporin, quinolone = {"CEPHALOSPORIN"}, {"QUINOLONE"}
    assert cephalosporin & DETERMINANTS["CTX"] and cephalosporin & DETERMINANTS["CTZ"]
    assert not cephalosporin & DETERMINANTS["CIP"] and not cephalosporin & DETERMINANTS["GEN"]
    assert quinolone & DETERMINANTS["CIP"] and not quinolone & DETERMINANTS["GEN"]


def test_streptomycin_gene_does_not_convict_gentamicin():
    # aph(3'')-Ib hits streptomycin; calling it gentamicin resistance would be
    # the classic overcall this mapping exists to avoid.
    table = _report([["iso1", "aph(3'')-Ib", "AMINOGLYCOSIDE", "STREPTOMYCIN"]])
    table.columns = [c.lower() for c in table.columns]
    assert not labels_of(table) & DETERMINANTS["GEN"]


def test_empty_report_means_no_determinants():
    table = _report([])
    table.columns = [c.lower() for c in table.columns]
    assert labels_of(table) == set()


def test_missing_file_is_reported_not_treated_as_susceptible(tmp_path):
    _write(tmp_path, "iso1", [["iso1", "aac(3)-IId", "AMINOGLYCOSIDE", "GENTAMICIN"]])
    hits, missing = read_hits(tmp_path, ["iso1", "iso2"])
    assert list(hits) == ["iso1"] and missing == ["iso2"]
    assert labels_of(hits["iso1"]) & DETERMINANTS["GEN"]


def test_determinant_names_lists_only_the_guilty_genes(tmp_path):
    _write(tmp_path, "iso1", [["iso1", "aac(3)-IId", "AMINOGLYCOSIDE", "GENTAMICIN"],
                              ["iso1", "blaCTX-M-15", "BETA-LACTAM", "CEPHALOSPORIN"]])
    hits, _ = read_hits(tmp_path, ["iso1"])
    assert determinant_names(hits["iso1"], DETERMINANTS["GEN"]) == "aac(3)-IId"
    assert determinant_names(hits["iso1"], DETERMINANTS["CTX"]) == "blaCTX-M-15"
