"""
Working values of the DPFA thresholds, in one place.

working values, to be fixed by sweep: none of these numbers is final. Every module
takes its default from here (a config file may still override ydev_threshold and
mc_dpfa_f_glob_min per run); change them here, not at the call sites.
"""

# working values, to be fixed by sweep
T_Y = 1.0        # r-DPFA: a pathway is significant when Y_P^dev >= T_Y (rdpfa.pathway_ydev)
TAU_F = 0.077    # mc-DPFA: a pair is a candidate when f_glob >= TAU_F (mcdpfa.core)
N_MAX = 10       # at most this many pathways per page of the throughput charts (dpfa_throughput)
N_SMALL_DRF = 3  # r-DPFA charts: a significant pathway with at most this many informative (DRF) reactions
                 # goes to the second page; neither page has a limit on the number of pathways
T_L = None       # r-DPFA: threshold on |Lambda_P| (rdpfa.pathway_throughput); to be fixed by sweep -- none yet,
                 # so every ranked pathway is paged by |Lambda_P| without a cut-off
