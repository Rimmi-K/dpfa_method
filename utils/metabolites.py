"""Currency metabolites used by specificity weighting."""

# Base BiGG ids (no compartment suffix), lowercase -- high-connectivity "currency" metabolites.
DEFAULT_CURRENCY_METABOLITES = frozenset({
    "atp", "adp", "amp",
    "gtp", "gdp", "gmp",
    "utp", "udp", "ump",
    "ctp", "cdp", "cmp",
    "nad", "nadh", "nadp", "nadph",
    "fad", "fadh2",
    "coa", "accoa",
    "pi", "ppi",
    "h2o", "h", "o2", "co2", "nh4",
    "q8", "q8h2",
    "na1", "k", "so4", "fe2", "fe3",
    "thf",
})


def base_metabolite_id(met) -> str:
    """Strip the trailing _<compartment> suffix from met.id, mirroring
    mcdpfa.core._extract_compartment's compartment-detection logic in reverse."""
    met_id = met.id
    comp = getattr(met, "compartment", None)
    if comp and met_id.endswith(f"_{comp}"):
        return met_id[: -(len(str(comp)) + 1)]
    parts = met_id.rsplit("_", 1)
    if len(parts) == 2 and parts[1]:
        return parts[0]
    return met_id
