# WASP-12 b transit timing with TESS

This project measures the transit times of the exoplanet WASP-12 b in public TESS light curves and compares them with the published ephemeris.

[![CI](https://github.com/marcelorodriguesdev/exoplanet-transit-timing/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/marcelorodriguesdev/exoplanet-transit-timing/actions/workflows/ci.yml)
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/marcelorodriguesdev/exoplanet-transit-timing/HEAD)
[Project site](https://marcelorodriguesdev.github.io/exoplanet-transit-timing/)

![O−C diagram: TESS transits of WASP-12 b arrive progressively earlier than a constant-period prediction](results/oc_diagram.png)

## Result

The pipeline fitted 119 transits in six TESS sectors (20, 43, 44, 45, 71 and 72). The typical timing error is 42 seconds, which agrees with the scatter of the measured times (see the [Methods page](https://marcelorodriguesdev.github.io/exoplanet-transit-timing/methods.html)).

The TESS transit times analysed here do not support, on their own, a detection of orbital decay: the quadratic term has a significance of 1.5 sigma and Delta BIC (line minus parabola) is -2.5. The criteria are a negative period derivative, at least 3 sigma, and Delta BIC of at least 10.

The same times agree with the decaying ephemeris published by Leonardi et al. 2024, with no parameter fitted here: the mean residual is -0.07 ± 0.06 (measurement) ± 0.12 (ephemeris) min, and chi-square is 140 for 119 transits. Without the published decay term, chi-square is 2839.

From TESS alone, the period derivative is -20.2 ± 13.5 ms per year. All five published values checked here lie within 1 sigma of it. No transit is more than 10 minutes from the prediction.

This is not a discovery. The orbital decay of WASP-12 b is already published (Leonardi et al., 2024; Turner et al., 2021; Wong et al., 2022; Yee et al., 2020). NASA's Exoplanet Watch project uses the same kind of measurement.

## Run it from scratch

You need Python 3.12. The pinned `numpy` version does not support 3.11.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the full analysis. It downloads about 11 MB from MAST and then fits every transit. The fits took about 5 minutes on an 8-core Apple silicon laptop; the MAST search can add a few minutes.

```bash
python -m src.run_all
```

Run the checks. The tests do not use the network.

```bash
python -m pytest
ruff check --config config/ruff.toml .
ruff format --check --config config/ruff.toml .
```

Build the site. This needs [Quarto](https://quarto.org) 1.11 or later.

```bash
quarto preview site
```

Every constant is in `config/analysis.json`. Every target value is in `config/target.json`, with its source and access date. `results/run_metadata.json` records the configuration, seeds, data checksums and package versions of the stored run.

`ci.yml` runs the tests and ruff on every pull request and on every push to `main`.

## Repository layout

| Path | Content |
|---|---|
| `config/` | Target, analysis constants, published decay rates, ruff rules |
| `src/` | Pipeline functions |
| `notebooks/analysis.ipynb` | Short tour of the stored results |
| `site/` | Quarto site |
| `results/` | Transit times, fits, figure and update reports |
| `references/` | Access log and reference list |
| `data/manifest.json` | Processed sectors, file names and checksums |
| `data/raw/` | Downloaded light curves, not in Git |
| `tests/` | Tests, including recovery of injected transit times |

## Automatic updates

The workflow `.github/workflows/update.yml` looks for new SPOC sectors and for a new default ephemeris. It runs on day 1 of each month at 06:00 UTC, and you can also start it by hand. It does nothing while an earlier update pull request is still open.

- The job `analyze` measures new sectors, writes `results/diff_YYYY-MM-DD.md` and opens a pull request. It publishes nothing. It assigns the pull request to the repository owner and requests a review, so GitHub notifies the owner.
- The job `publish` waits for approval, checks that the pull request is merged, and then publishes the site from `main`.

The first job uses short MCMC chains (`TRANSIT_MCMC_PROFILE=ci`), which are too short to pass the convergence check. The report counts the transits affected. Before you merge, check out the branch, run `python -m src.run_all`, and commit the new results.

GitHub disables the schedule of a public repository after 60 days without activity. If that happens, enable the workflow again in the Actions tab.

### Manual setup

Do these steps once on GitHub:

1. **Settings > Environments > production > Required reviewers:** add the repository owner. Without this rule, both workflows publish without waiting for anyone.
2. **Settings > Branches:** add a rule on `main` that requires 1 approved pull request before merge.
3. **Settings > Notifications:** choose to receive workflow emails only on failure, if you prefer.
4. **Settings > Actions > General:** select "Allow GitHub Actions to create and approve pull requests". Without it, `analyze` cannot open the pull request.
5. **First publication:** run `quarto publish gh-pages site` once on your computer. The [Quarto action](https://github.com/quarto-dev/quarto-actions/tree/main/publish) requires this to create the `gh-pages` branch.

`publish.yml` starts on every push to `main`, runs the checks, and then waits for approval in the same `production` environment. Nothing is published until the reviewer approves. The approval depends on step 1, so do that step before the first push to `main`.

A merged update starts `publish.yml` too, so two approvals wait: that one and `publish`. Approve one and reject the other. Both publish the same `main`.

## Sources

- Light curves: TESS mission, SPOC pipeline, from MAST.
- Ephemeris, transit duration, coordinates and TIC ID: NASA Exoplanet Archive, table `ps`.
- Decay term of the reference ephemeris: Leonardi et al. (2024), Eq. 4.

The full list in APA 7 format is in [references/references.md](references/references.md). Every access is in [references/access_log.csv](references/access_log.csv).

## Limitations

- The TESS data used here cover about four years. That is too short to detect the decay without published times.
- The published ephemeris already includes some TESS transits, so the comparison is not fully independent.
- Occultations and radial velocities are not analysed, so this work cannot separate decay from other causes of a period change.
- Correlated noise inside a transit window is not modelled. The average residuals of the sectors scatter more than their errors predict.
- Limb darkening is fitted from the data. The published tables at VizieR were not available on December 27, 2026 (HTTP 404).

## How to cite

Use the metadata in [CITATION.cff](CITATION.cff). Please also cite Leonardi et al. (2024) and include the TESS and NASA Exoplanet Archive acknowledgements from the "Data and citation" page of the site.

## License

The code has the [MIT license](LICENSE). The TESS data keep the policy of the mission and of MAST. `site/apa.csl` is a modified copy of the APA style from the Citation Style Language project, under CC BY-SA 3.0.
