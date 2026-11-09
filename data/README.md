# Demo data

`penguins.csv` is the Palmer Penguins dataset, downloaded unmodified from the
upstream `inst/extdata/penguins.csv` file and committed so the demo and the
tests can run offline.

- Source: https://github.com/allisonhorst/palmerpenguins
- Citation: Gorman KB, Williams TD, Fraser WR (2014). Ecological sexual
  dimorphism and environmental variability within a community of Antarctic
  penguins (genus *Pygoscelis*). PLoS ONE 9(3): e90081.
  https://doi.org/10.1371/journal.pone.0090081
- License: CC0 1.0 (public domain dedication), as stated by the upstream
  project.

344 rows, 8 columns. It is real field data; it is not synthetic and it has not
been cleaned or altered for the demo. The two rows with missing measurements
and the eleven missing sex values are left exactly as published.

Regenerate the reports in `docs/` with:

```bash
python examples/penguins_demo.py
```
