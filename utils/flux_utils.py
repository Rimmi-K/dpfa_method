"""Flux solving, flux ratios and the production Adaptive DRF classifier.

Activity is determined at epsilon=1e-6 before continuous changes. Reactions inactive
in both states have the separate Inactive state and contribute nothing to pathway
scores. The signed Canberra change C_r uses flux magnitudes; the signed median
background uses every Continuous reaction before Unchanged is assigned. Individual
flux tolerances yield conditional numerical intervals for Unchanged and Expected.
They are diagnostics, not statistical confidence intervals. The reported C_r,
C_adj and Y_P^dev contributions remain scalar. Informative classes are Reversed,
Counter, Major and Minor; On, Off, Expected and Unchanged are non-informative.
At exactly zero background, positive deviations are Major and negative
deviations are Minor, after applying Unchanged and Expected.
The former Fixed classifier is historical only (Git history and archived outputs).
"""

import os
import logging
import warnings
from typing import Tuple
import pandas as pd
import cobra
from cobra.flux_analysis import pfba
from cobra.util.solver import linear_reaction_coefficients
import numpy as np

from .io_utils import load_model_any


FLUX_ON = 1000
FLUX_OFF = 2000
FLUX_REVERSED = 3000

DRF_CONTINUOUS_INFORMATIVE_CLASSES = ('Counter', 'Major', 'Minor')
DRF_INFORMATIVE_CLASSES = ('Reversed',) + DRF_CONTINUOUS_INFORMATIVE_CLASSES
DRF_CONTINUOUS_INFORMATIVE_CATEGORIES = tuple(
    f'{cls} {direction}' for cls in DRF_CONTINUOUS_INFORMATIVE_CLASSES for direction in ('Increased', 'Decreased'))
DRF_INFORMATIVE_CATEGORIES = ('Reversed',) + DRF_CONTINUOUS_INFORMATIVE_CATEGORIES
DRF_ON_OFF_CATEGORIES = ('On', 'Off')
DRF_NONSIGNIFICANT_CHANGE_CATEGORIES = ('Expected Increased', 'Expected Decreased')
DRF_NON_INFORMATIVE_CATEGORIES = DRF_ON_OFF_CATEGORIES + DRF_NONSIGNIFICANT_CHANGE_CATEGORIES + ('Unchanged',)
# Aliases for the existing callers (see module docstring).
DRF_SIGNIFICANT_CATEGORIES = DRF_INFORMATIVE_CATEGORIES
DRF_NO_SIGNAL_CATEGORIES = DRF_NON_INFORMATIVE_CATEGORIES + ('Inactive',)
DRF_CATEGORIES = DRF_INFORMATIVE_CATEGORIES + DRF_NO_SIGNAL_CATEGORIES

# Plot colours in stacking order.
# Colour logic (2026-10-08): Increased = reds, Decreased = blues; Major dark, Minor light;
# Counter Increased = orange, Counter Decreased = spruce green; Expected = grey.
DRF_CATEGORY_COLORS = {
    'Major Increased': '#8b1a1a',     # dark red
    'Minor Increased': '#f2a0a0',     # light red
    'Counter Increased': '#f08c00',   # orange -- rises against a falling background
    'Expected Increased': '#8f8f8f',  # grey
    'Major Decreased': '#1f3b8c',     # dark blue
    'Minor Decreased': '#9cc3f0',     # light blue
    'Counter Decreased': '#00897b',   # spruce green -- falls against a rising background
    'Expected Decreased': '#c2c2c2',  # light grey
    'Reversed': '#d8b4e2',            # light purple
    'Off': 'black',
    'On': 'limegreen',
    'Unchanged': '#e6e6e6',
}
# Per-page Y_dev chart, in stacking / legend order: Reversed carries no direction,
# Counter, Major and Minor are split by direction (rdpfa.pathway_ydev.pathway_class_segments
# with split_direction=True).
DRF_YDEV_COLORS = {
    'Reversed': '#9b6bb3',
    'Counter Increased': DRF_CATEGORY_COLORS['Counter Increased'],
    'Counter Decreased': DRF_CATEGORY_COLORS['Counter Decreased'],
    'Major Increased': DRF_CATEGORY_COLORS['Major Increased'],
    'Major Decreased': DRF_CATEGORY_COLORS['Major Decreased'],
    'Minor Increased': DRF_CATEGORY_COLORS['Minor Increased'],
    'Minor Decreased': DRF_CATEGORY_COLORS['Minor Decreased'],
}
# One colour per class (no direction): segments that were not split by direction.
DRF_CLASS_COLORS = {'Reversed': DRF_YDEV_COLORS['Reversed'], 'Counter': '#6b6b3a',
                    'Major': '#4a4a4a', 'Minor': '#b0b0b0'}

EPSILON_DEFAULT = 1e-6
# Minimise total flux at the optimum to reduce solution variability.
FLUX_METHOD_DEFAULT = "pfba"
FLUX_METHODS = ("pfba", "fba")


def is_drf_informative(category) -> bool:
    """True for Reversed and Counter/Major/Minor Increased/Decreased; False for everything
    else (On, Off, Expected, Unchanged, Inactive, or any other/missing value)."""
    return category in DRF_INFORMATIVE_CATEGORIES


def is_drf_significant(category) -> bool:
    """Alias of is_drf_informative() for the existing callers."""
    return is_drf_informative(category)


def solve_fluxes(model, method: str = FLUX_METHOD_DEFAULT) -> pd.Series:
    """
    Reaction id -> flux for `model`: "pfba" (default; cobra.flux_analysis.pfba at the full
    optimum) or "fba" (model.optimize(), the pre-2026-09-29 behaviour). See FLUX_METHOD_DEFAULT.
    """
    if method == "pfba":
        # GLPK presolve on for the pFBA solve: without it GLPK's simplex can stall indefinitely on
        # the second (min total flux) LP of highly constrained models -- seen 2026-09-29 on
        # data/Ecoli_Gerosa2015/CS_GSMs_13C_exchange/mcs_Acetate (plain FBA solves in ms, pFBA never
        # returns; with presolve it solves in ms, same total flux as pFBA at 0.9999 of the optimum).
        previous = model.solver.configuration.presolve
        model.solver.configuration.presolve = True
        try:
            return pfba(model, fraction_of_optimum=1.0).fluxes
        finally:
            model.solver.configuration.presolve = previous
    if method == "fba":
        return model.optimize().fluxes
    raise ValueError(f"unknown flux method {method!r}; expected one of {FLUX_METHODS}")


def process_models(control_model_path: str, experimental_model_path: str, tissue: str, output_dir: str,
                   flux_method: str = FLUX_METHOD_DEFAULT):
    """
    Load models, solve them with solve_fluxes(flux_method) (pFBA by default), save fluxes.
    Returns paths to saved CSV files with fluxes.
    """
    os.makedirs(output_dir, exist_ok=True)
    control_model = load_model_any(control_model_path)
    experimental_model = load_model_any(experimental_model_path)

    if tissue.lower() == 'liver':
        for m in [control_model, experimental_model]:
            try:
                m.reactions.get_by_id("EX_lac_L[e]").upper_bound = 0
            except Exception:
                pass

    control_flux = solve_fluxes(control_model, flux_method).reset_index()
    experimental_flux = solve_fluxes(experimental_model, flux_method).reset_index()
    control_flux.columns = ['reaction_id', 'flux']
    experimental_flux.columns = ['reaction_id', 'flux']
    control_flux['flux'] = control_flux['flux'].where(abs(control_flux['flux']) >= EPSILON_DEFAULT, 0)
    experimental_flux['flux'] = experimental_flux['flux'].where(abs(experimental_flux['flux']) >= EPSILON_DEFAULT, 0)

    control_path = os.path.join(output_dir, f'control_model_{tissue}.csv')
    experimental_path = os.path.join(output_dir, f'experimental_model_{tissue}.csv')
    control_flux.to_csv(control_path, index=False)
    experimental_flux.to_csv(experimental_path, index=False)
    logging.info(f"Fluxes ({flux_method}) saved to {control_path} and {experimental_path}")
    return control_path, experimental_path

def ratio_fluxes(flux_control_path: str, flux_experimental_path: str,
                 output_path: str) -> pd.DataFrame:
    """
    Save both flux columns and calculate ratio
    """
    flux_control = pd.read_csv(flux_control_path)
    flux_experimental = pd.read_csv(flux_experimental_path)

    merged = pd.merge(flux_control, flux_experimental, on='reaction_id',
                     how='outer', suffixes=('_control', '_experimental'))

    merged['flux_control'] = merged['flux_control'].fillna(0)
    merged['flux_experimental'] = merged['flux_experimental'].fillna(0)

    ratios = []
    for _, row in merged.iterrows():
        x, y = row['flux_control'], row['flux_experimental']

        if x == 0 and y != 0:
            ratios.append(FLUX_ON)
        elif x != 0 and y == 0:
            ratios.append(FLUX_OFF)
        elif x != 0 and y != 0 and ((x < 0 < y) or (y < 0 < x)):
            # Sign carries the direction of flux_experimental.
            ratios.append(FLUX_REVERSED if y > 0 else -FLUX_REVERSED)
        elif x != 0 and y != 0:
            val = y / x
            ratios.append(val if abs(val) >= 1e-5 else 0)
        else:
            ratios.append(0)

    merged['flux_ratio'] = ratios
    # Every reaction of either model is kept, also one inactive in both conditions: create_DRF
    # calls it Unchanged. Until 2026-10-23 those were dropped here, so a pathway's DRF counts did
    # not add up to its reaction count (results/main_tinit, Gluconate, Pentose and glucuronate).

    merged.to_csv(output_path, index=False)
    logging.info(f"Flux data saved to {output_path}")

    return merged

def detect_biomass_reaction_id(model_path: str) -> str:
    """
    Auto-detect a model's FBA objective (biomass) reaction id from its objective
    coefficients, so it doesn't need to be hardcoded per tissue in the YAML config
    (analysis.py reports the biomass log2FC as a pathway-significance diagnostic).
    """
    model = load_model_any(model_path)
    coeffs = linear_reaction_coefficients(model)
    if not coeffs:
        raise ValueError(f"No objective reaction found in model: {model_path}")
    return next(iter(coeffs)).id

def classify(df: pd.DataFrame, theta, column: str) -> pd.Series:
    """Increased/Decreased/Unchanged for rows with status "Active" using df[column]
    vs +/-theta (a scalar or a per-row Series); other rows keep their status. Used
    by rdpfa.pathway_significance's pathway-level D_p, not by create_DRF."""
    category = df["status"].copy()
    active = df["status"] == "Active"
    value = df[column]

    category[active & (value > theta)] = "Increased"
    category[active & (value < -theta)] = "Decreased"
    category[active & (value >= -theta) & (value <= theta)] = "Unchanged"

    return category

def differential_types(df: pd.DataFrame, epsilon: float = EPSILON_DEFAULT) -> pd.DataFrame:
    """
    Structural differential type per reaction: Off / On / Reversed / Inactive
    (both sides < epsilon) / Continuous (both active, same sign), plus
    reversal_direction ("positive_to_negative" / "negative_to_positive" for
    Reversed, "" otherwise). |flux| >= epsilon counts as active.
    """
    ctrl = df["flux_control"].astype(float)
    exp = df["flux_experimental"].astype(float)
    ctrl_on = ctrl.abs() >= epsilon
    exp_on = exp.abs() >= epsilon
    both = ctrl_on & exp_on
    reversed_ = both & (np.sign(ctrl) != np.sign(exp))

    dtype = pd.Series("Inactive", index=df.index)
    dtype[ctrl_on & ~exp_on] = "Off"
    dtype[~ctrl_on & exp_on] = "On"
    dtype[reversed_] = "Reversed"
    dtype[both & ~reversed_] = "Continuous"

    direction = pd.Series("", index=df.index)
    direction[reversed_ & (ctrl > 0)] = "positive_to_negative"
    direction[reversed_ & (ctrl < 0)] = "negative_to_positive"
    return pd.DataFrame({"differential_type": dtype, "reversal_direction": direction})

def _signed_canberra(ctrl_abs: pd.Series, exp_abs: pd.Series) -> pd.Series:
    return (exp_abs - ctrl_abs) / (exp_abs + ctrl_abs)

def signed_background(c_r: pd.Series, differential_type: pd.Series, epsilon: float = EPSILON_DEFAULT):
    """
    Return the signed median C~ and mask of all Continuous reactions, before
    Unchanged is assigned. The epsilon argument is retained for callers.
    """
    changed = differential_type == "Continuous"
    in_median = c_r[changed]
    assert (differential_type[changed] == "Continuous").all(), "only continuous reactions may enter C~"
    assert in_median.notna().all(), "all continuous reactions must have C_r"
    assert not differential_type[changed].isin(["On", "Off", "Reversed", "Inactive"]).any()
    c_tilde = float(in_median.median()) if changed.any() else float("nan")
    return c_tilde, changed


def canberra_adjusted(c_r, c_tilde: float):
    """C_adj = (rho_r - rho~) / (rho_r + rho~) with rho = (1 + C) / (1 - C): the signed Canberra of a
    reaction after its flux ratio is divided by the background ratio (step 4 of the module docstring)."""
    return (c_r - c_tilde) / (1.0 - c_r * c_tilde)


def adjusted_bounds(c_minus, c_plus, median_minus: float, median_plus: float):
    """Conservative conditional numerical bounds from manuscript Eq. adaptive-cadj."""
    lower = canberra_adjusted(c_minus, median_plus)
    upper = canberra_adjusted(c_plus, median_minus)
    return lower, upper


def classify_canberra_magnitude(
    df: pd.DataFrame,
    epsilon: float = EPSILON_DEFAULT,
    *,
    background: tuple[float, float, float] | None = None,
) -> Tuple[pd.DataFrame, float]:
    """
    Adaptive production DRF classification from raw signed flux columns.
    Scalar C_r and C_adj are reported with conditional numerical endpoints;
    the endpoints affect labels only. Inactive is an exclusion state, not a
    DRF outcome. Return (table, signed background). By default the background
    and its bounds are estimated from Continuous reactions. An external
    background can supply the centre, lower bound and upper bound.
    """
    out = df.copy()
    types = differential_types(out, epsilon)
    dtype = types["differential_type"]
    continuous = dtype == "Continuous"

    ctrl_abs = out.loc[continuous, "flux_control"].astype(float).abs()
    exp_abs = out.loc[continuous, "flux_experimental"].astype(float).abs()
    c_r = pd.Series(np.nan, index=out.index)
    c_r[continuous] = _signed_canberra(ctrl_abs, exp_abs)

    tolerance = pd.Series(np.nan, index=out.index)
    c_minus = pd.Series(np.nan, index=out.index)
    c_plus = pd.Series(np.nan, index=out.index)
    tolerance[continuous] = 2 * epsilon / (ctrl_abs + exp_abs)
    c_minus[continuous] = c_r[continuous] - tolerance[continuous]
    c_plus[continuous] = c_r[continuous] + tolerance[continuous]
    if background is None:
        # The same complete Continuous set defines all three medians, before Unchanged.
        c_tilde, _ = signed_background(c_r, dtype, epsilon)
        median_minus = float(c_minus[continuous].median()) if continuous.any() else float('nan')
        median_plus = float(c_plus[continuous].median()) if continuous.any() else float('nan')
    else:
        c_tilde, median_minus, median_plus = background
        if not (-1 <= median_minus <= c_tilde <= median_plus <= 1 and abs(c_tilde) < 1):
            raise ValueError('Expected ordered Canberra background bounds and a centre in (-1, 1)')
    # Permit only floating-point roundoff when an endpoint touches zero.
    zero_roundoff = 4 * np.finfo(float).eps
    unchanged = continuous & (c_minus <= zero_roundoff) & (c_plus >= -zero_roundoff)
    changed = continuous & ~unchanged

    c_adj = pd.Series(np.nan, index=out.index)
    drf_class = dtype.replace({"Continuous": "Unchanged"})
    category = drf_class.copy()
    adj_minus = pd.Series(np.nan, index=out.index)
    adj_plus = pd.Series(np.nan, index=out.index)
    if continuous.any():
        c_adj[continuous] = canberra_adjusted(c_r[continuous], c_tilde)
        adj_minus[continuous], adj_plus[continuous] = adjusted_bounds(
            c_minus[continuous], c_plus[continuous], median_minus, median_plus)
    if changed.any():
        c, a = c_r[changed], c_adj[changed]
        expected = (adj_minus[changed] <= zero_roundoff) & (adj_plus[changed] >= -zero_roundoff)
        if c_tilde == 0:
            deviation_class = np.where(a > 0, "Major", "Minor")
        else:
            sign_bg = np.sign(c_tilde)
            deviation_class = np.where(np.sign(c) != sign_bg, "Counter",
                                       np.where(np.sign(a) == sign_bg, "Major", "Minor"))
        level = np.where(expected, "Expected", deviation_class)
        direction = np.where(c > 0, "Increased", "Decreased")
        drf_class[changed] = level
        category[changed] = pd.Series(level, index=c.index) + " " + pd.Series(direction, index=c.index)

    u_r = pd.Series(0.0, index=out.index)
    informative = drf_class.isin(DRF_CONTINUOUS_INFORMATIVE_CLASSES)
    u_r[informative] = c_adj[informative].abs()
    u_r[drf_class == "Reversed"] = 1.0
    assert (u_r[drf_class.isin(["Unchanged", "Expected", "On", "Off"])] == 0).all(), \
        "Unchanged, Expected, On and Off must not contribute"
    assert (u_r[drf_class == "Reversed"] == 1).all(), "a Reversed reaction contributes exactly 1"
    assert ((adj_minus[informative] > zero_roundoff) | (adj_plus[informative] < -zero_roundoff)).all(), \
        "an informative continuous reaction lies outside the adaptive Expected interval"

    negligible = bool(continuous.any() and median_minus <= 0 <= median_plus)
    if negligible and c_tilde != 0:
        warnings.warn(
            f"DRF background is numerically compatible with zero: "
            f"[{median_minus:.6g}, {median_plus:.6g}] (C~ = {c_tilde:.6g}). "
            "The Counter / Major / Minor direction labels may be unstable; "
            "u_r and Y_dev are computed as usual.",
            stacklevel=2,
        )

    out["reversal_direction"] = types["reversal_direction"]
    out["C_r"] = c_r
    out["C_r_tolerance"] = tolerance
    out["C_r_minus"] = c_minus
    out["C_r_plus"] = c_plus
    out["C_tilde"] = c_tilde
    out["C_tilde_minus"] = median_minus
    out["C_tilde_plus"] = median_plus
    out["C_adj"] = c_adj
    out["C_adj_minus"] = adj_minus
    out["C_adj_plus"] = adj_plus
    out["u_r"] = u_r
    out["DRF_class"] = drf_class
    out["DRF_category"] = category
    out["background_negligible"] = negligible
    out.attrs.update({"C_tilde": c_tilde, "C_tilde_minus": median_minus,
                      "C_tilde_plus": median_plus, "background_negligible": negligible})
    return out, c_tilde


def create_DRF(df: pd.DataFrame, threshold: float = 0.30,
               epsilon: float = EPSILON_DEFAULT) -> pd.DataFrame:
    """
    Adaptive DRF outcomes plus the separate Inactive exclusion state.
    `threshold` is accepted for call-site compatibility but unused.
    """
    out, c_tilde = classify_canberra_magnitude(df, epsilon)
    logging.info(f"DRF: C~ = signed median of C_r over all continuous reactions = {c_tilde:.6g}"
                 + (" (numerically compatible with zero)" if out.attrs["background_negligible"] else ""))
    return out
