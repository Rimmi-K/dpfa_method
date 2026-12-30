"""Export a standalone, interactive report for one DPFA contrast."""

import argparse
from importlib.resources import files
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from .mcdpfa.specificity import informative_reaction_ids
from .rdpfa import plots as rdpfa_plots
from .utils.flux_utils import DRF_CATEGORY_COLORS, DRF_YDEV_COLORS
from .utils.turnover import DEFAULT_SCC_EFFECT
from .working_values import TAU_F, T_Y


def _report_data(pathways, drf, pairs, membership, contrast, defaults, min_linking_pathways):
    scores = pathways.set_index("Pathways", verify_integrity=True).sort_values(
        "Y_dev", ascending=False, kind="stable"
    )
    if not np.isfinite(scores["Y_dev"]).all():
        raise ValueError("Y_dev must be finite for each ranked pathway")
    if not drf["reaction_id"].is_unique:
        raise ValueError("DRF must have one row per reaction")
    medians = drf["C_tilde"].dropna().unique()
    if len(medians) > 1 or not np.isfinite(medians).all():
        raise ValueError("Expected one finite C_r background per contrast")
    exploded = rdpfa_plots._explode_pathways(drf)
    exploded = exploded[exploded["Pathways"].isin(scores.index)]
    reaction_columns = {
        "reaction_id": "id",
        "DRF_category": "category",
        "u_r": "contribution",
        "flux_control": "control",
        "flux_experimental": "experimental",
        "C_adj": "adjusted",
    }
    reactions = {
        path: (
            group[list(reaction_columns)]
            .rename(columns=reaction_columns)
            .replace([np.inf, -np.inf], np.nan)
            .astype(object)
            .where(lambda frame: frame.notna(), None)
            .to_dict("records")
        )
        for path, group in exploded.groupby("Pathways")
    }
    totals = exploded.groupby("Pathways")["u_r"].sum().reindex(scores.index, fill_value=0)
    if not np.allclose(totals, scores.Y_dev, atol=1e-10, rtol=0):
        raise ValueError("DRF contributions do not reproduce the pathway Y_dev. Use matching full tables.")
    colors = getattr(rdpfa_plots, "DRF_PROFILE_COLORS", {**DRF_YDEV_COLORS, **DRF_CATEGORY_COLORS})
    palette = {**colors, "Inactive": "#f2f2f2"}
    unknown = set(exploded["DRF_category"]) - palette.keys()
    if unknown:
        raise ValueError(f"Unknown DRF categories: {unknown}")
    informative = informative_reaction_ids(drf)
    drf_categories = drf.set_index("reaction_id")["DRF_category"].dropna().to_dict()
    names = scores.index
    support = {}
    if membership is not None:
        for mid, path, ids in membership[["metabolite_id", "Pathway Group", "Reactions"]].itertuples(
            index=False, name=None
        ):
            if isinstance(ids, str):
                support.setdefault((mid, path), set()).update(ids.split(";"))

    pairs = pairs.loc[
        pairs["Pathway Group"].isin(names) & pairs.pair_class.eq("graded") & ~pairs.metabolite_switch
    ]
    pair_columns = [
        "metabolite_id",
        "Metabolites",
        "Pathway Group",
        "Metabolic Pathways",
        "SCC_adj",
        "f_glob",
        "T_experimental",
        "T_control",
        "Reactions",
    ]
    pairs = pairs[pair_columns].replace([np.inf, -np.inf], np.nan)
    pairs = pairs.loc[pairs.SCC_adj.notna()]
    records = []
    for mid, name, path, original, scc, fglob, exp, ctrl, ids in pairs.itertuples(index=False, name=None):
        turnover_reactions = set(ids.split(";")) - {""} if isinstance(ids, str) else set()
        rxns = support.get((mid, path), turnover_reactions)
        by_drf = {}
        for reaction in sorted(turnover_reactions):
            by_drf.setdefault(drf_categories.get(reaction, "Unclassified"), []).append(reaction)
        records.append(
            dict(
                id=mid,
                name=name,
                path=path,
                original=original,
                scc=scc,
                fglob=None if pd.isna(fglob) else fglob,
                exp=None if pd.isna(exp) else exp,
                ctrl=None if pd.isna(ctrl) else ctrl,
                support=sorted(rxns & informative),
                turnover_drfs=by_drf,
            )
        )
    return dict(
        contrast=contrast,
        palette=palette,
        median_cr=float(medians[0]) if len(medians) else None,
        defaults=defaults,
        min_linking_pathways=min_linking_pathways,
        pathways=[
            dict(
                name=path,
                ydev=float(row.Y_dev),
                flux=float(row.flux_difference) if np.isfinite(row.flux_difference) else None,
                reactions=reactions.get(path, []),
            )
            for path, row in scores.iterrows()
        ],
        pairs=records,
        membership=[
            dict(id=mid, path=path, support=sorted(ids & informative))
            for (mid, path), ids in support.items()
            if ids & informative
        ],
    )


def export_dpfa_html_report(
    pathways: pd.DataFrame,
    drf: pd.DataFrame,
    mc_pairs: pd.DataFrame,
    output="report.html",
    *,
    contrast="DPFA",
    membership=None,
    ydev_threshold=T_Y,
    scc_threshold=DEFAULT_SCC_EFFECT,
    f_glob_min=TAU_F,
    min_linking_pathways=2,
) -> Path:
    """Write one contrast with all data and a local Plotly.js fallback embedded.

    Pass the full r-DPFA pathway summary, its reaction DRF table and the full
    mc-DPFA pair export. Structural membership, when supplied, takes precedence
    over the contributing reaction IDs in the quantitative export.
    """
    try:
        from plotly.offline import get_plotlyjs, get_plotlyjs_version
    except ImportError as error:
        raise RuntimeError("Install Plotly to export the HTML report.") from error
    defaults = {"y": ydev_threshold, "scc": scc_threshold, "fglob": f_glob_min or 0}
    payload = _report_data(
        pathways, drf, mc_pairs, membership, contrast, defaults, max(2, min_linking_pathways)
    )
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    resources = files(__package__)
    template = resources.joinpath("html_report_template.html").read_text(encoding="utf-8")
    bundle = re.sub(r"</script", r"<\\/script", get_plotlyjs(), flags=re.IGNORECASE)
    replacements = {
        "DATA": data,
        "PLOTLY": bundle,
        "VERSION": get_plotlyjs_version(),
        "APP": resources.joinpath("html_report_app.js").read_text(encoding="utf-8"),
    }
    html = re.sub(r"@@(DATA|PLOTLY|VERSION|APP)@@", lambda match: replacements[match[1]], template)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(html)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def export_case(case, output=None, contrast=None):
    """Build the report from the saved numerical tables without solving models."""
    case = Path(case)

    def read(name):
        return pd.read_csv(case / "supplementary" / f"{name}.csv", float_precision="round_trip")

    return export_dpfa_html_report(
        read("pathways"),
        read("drf"),
        read("turnover"),
        output or case / "report.html",
        contrast=contrast or case.name.replace("_vs_", " vs. "),
        membership=read("membership"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="Contrast folder with supplementary/")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--contrast", help="Display name for the contrast")
    args = parser.parse_args()
    print(export_case(args.case, args.output, args.contrast))


if __name__ == "__main__":
    main()
