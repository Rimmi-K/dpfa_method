"""
utils.io_utils — input data loading utilities.

Provides load_model_any() for reading a metabolic
model regardless of file format, and organize_case_outputs() for tidying a tissue's
output_dir after a run. Used by analysis.run_analysis().
"""

import os
import shutil
import pandas as pd
import cobra
from typing import Optional, Set, Iterable


def load_model_any(model_path: str) -> cobra.Model:
    """
    Load a cobra Model from a JSON or SBML/XML file, dispatching on extension.
    Used wherever control_model/experimental_model paths are consumed, so both
    formats work interchangeably (e.g. Human-GEM.xml alongside RIPTiDe JSON exports).
    """
    if model_path.lower().endswith((".xml", ".sbml")):
        return cobra.io.read_sbml_model(model_path)
    if model_path.lower().endswith(".json"):
        return cobra.io.load_json_model(model_path)
    raise ValueError(f"Unrecognized model file extension: {model_path}")


def organize_case_outputs(output_dir: str, keep_filenames: Iterable[str]) -> None:
    """
    Move every top-level file in a tissue's output_dir (the "case" folder) into
    output_dir/supplementary/, except the files named in keep_filenames -- the
    case's canonical outputs (currently rdpfa_summary_<tissue>.csv,
    mcdpfa_filtered_<tissue>.csv) -- and the plots/ and
    supplementary/ subdirectories themselves, which are left alone. Called once at
    the end of analysis.run_analysis(), after every module has written its files
    into output_dir, so a case folder ends up as: plots/, supplementary/, and the
    kept files.
    """
    keep_filenames = set(keep_filenames)
    supplementary_dir = os.path.join(output_dir, "supplementary")
    os.makedirs(supplementary_dir, exist_ok=True)

    for name in os.listdir(output_dir):
        if name in ("plots", "supplementary") or name in keep_filenames:
            continue
        src = os.path.join(output_dir, name)
        if os.path.isfile(src):
            shutil.move(src, os.path.join(supplementary_dir, name))
