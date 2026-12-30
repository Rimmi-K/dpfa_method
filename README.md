# Differential Pathway Flux Analysis (DPFA)

DPFA compares two metabolic conditions. It ranks pathways by flux changes relative to the network background and identifies Candidate metabolites, including those that link pathways.

## Quick start

Use Python 3.10 or later.

```bash
git clone https://github.com/Rimmi-K/dpfa_method.git
cd dpfa_method
python -m pip install -e .
dpfa --help
```

Set the paths in [input_parameters.yaml](input_parameters.yaml) to your base, control and experimental models and a pathway graph directory containing `nodes.csv` and `edges.csv`. Paths are relative to the directory where you run DPFA.

```bash
dpfa input_parameters.yaml
```

With the example settings, open `results/example/report.html` to explore the results. Supplementary CSV tables are saved alongside the report.

For tests, install with `python -m pip install -e '.[test]'` and run `python -m pytest -q`. Two tests require the study graph.

[Benchmark study](https://github.com/Rimmi-K/dpfa_benchmark) · [MIT license](LICENSE)
