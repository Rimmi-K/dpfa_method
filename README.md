# Differential Pathway Flux Analysis

DPFA compares paired metabolic flux distributions. r-DPFA ranks pathways by changes relative to the network background. mc-DPFA identifies Candidate metabolites and the Linking subset supported by distinct informative reaction sets in multiple passing pathway groups.

## Install

Use Python 3.10 or later. From this repository run

    python -m pip install -e '.[test]'
    python -m pytest -q
    dpfa --help

## Run a contrast

Edit input_parameters.yaml with paths to your base model, control and experimental models, and pathway annotation directory. Paths are relative to the working directory. Supply nodes.csv and edges.csv for the curated pathway graph.

    dpfa input_parameters.yaml

The example writes results/example/report.html and supplementary CSV tables. Use --verbose for progress. In the interactive report, “Require thresholds in multiple pathways” is enabled by default.

To build a graph, configure subsystem_matrix_build.model_path, output_dir and br08901_path with your own KEGG BRITE hierarchy. Optional KEGG enrichment also uses xref_db_path and reaction_txt_path. Run

    python -m dpfa.subsystem_matrix input_parameters.yaml

The builder refreshes generated tables and creates missing curated files. Use --force only to replace existing curated tables.

The two tINIT configurations use the directory layout of [dpfa_benchmark](https://github.com/Rimmi-K/dpfa_benchmark). Run them from that repository with the study inputs available. Models, literature and third-party databases are supplied separately.
