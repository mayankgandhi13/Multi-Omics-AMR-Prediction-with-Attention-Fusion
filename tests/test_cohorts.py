"""
Each cohort writes "resistant" down differently, and reading it wrong is the
quietest bug in the project: no crash, just a dataset where nobody was ever
tested. These tests put a tiny table of each style on disk and check the
numbers that come back out.
"""
import numpy as np
import pandas as pd
import pytest

from src.data import COHORTS, load_phenotypes


def write(tmp_path, cohort, name, frame, sep=","):
    folder = tmp_path / cohort
    (folder / name).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / name, sep=sep)
    return {"data_dir": tmp_path}


def test_letters_become_numbers(tmp_path):
    """R and S become 1 and 0; "I" (intermediate) and blanks are not used."""
    table = pd.DataFrame({"CTZ": ["S", "R", "I"], "CTX": ["R", "", "S"],
                          "GEN": ["S", "S", "R"], "CIP": ["R", "S", "S"]},
                         index=pd.Index(["ERR1", "ERR2", "ERR3"], name="Lane.accession"))
    cfg = write(tmp_path, "moradigaravand", "metadata.csv", table)
    out = load_phenotypes(cfg, "moradigaravand")

    assert list(out.columns) == ["CIP", "CTX", "CTZ", "GEN"]
    assert out["CIP"].tolist() == [1.0, 0.0, 0.0]
    assert np.isnan(out["CTZ"]["ERR3"])          # intermediate
    assert np.isnan(out["CTX"]["ERR2"])          # blank


def test_numbers_pass_through(tmp_path):
    """The P. aeruginosa table is already 0/1, under its own column names."""
    cols = COHORTS["khaledi"]["drugs"]
    table = pd.DataFrame({cols["CIP"]: [1, 0], cols["CTZ"]: [0, 1],
                          cols["TOB"]: [1, 1], cols["MEM"]: [0, 0]},
                         index=pd.Index(["CH2500", "ZG12"], name="isolate"))
    cfg = write(tmp_path, "khaledi", "raw/phenotypes.txt", table, sep="\t")
    out = load_phenotypes(cfg, "khaledi")

    assert list(out.columns) == ["CIP", "CTZ", "TOB", "MEM"]
    assert out["CIP"].tolist() == [1.0, 0.0]
    assert out["MEM"].tolist() == [0.0, 0.0]


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_letters_survive_a_string_dtype(tmp_path, cohort):
    """
    No cohort may come back all-NaN for a table that plainly says "resistant".
    That is how the pandas 3 string-dtype regression got through: a dtype sniff
    sent R and S down the numeric path, and the only symptom was a dataset in
    which nobody had ever been tested.
    """
    spec = COHORTS[cohort]
    name, index_col = spec["phenotypes"]
    sep = "\t" if name.endswith(".txt") else ","
    value = "R" if spec["verdict"] == "letters" else 1
    table = pd.DataFrame({c: [value] for c in spec["drugs"].values()},
                         index=pd.Index(["x"], name=index_col or "isolate"))
    cfg = write(tmp_path, cohort, name, table, sep=sep)
    out = load_phenotypes(cfg, cohort)

    assert out.notna().all().all(), f"{cohort}: phenotypes came back empty"
    assert (out == 1.0).all().all()
