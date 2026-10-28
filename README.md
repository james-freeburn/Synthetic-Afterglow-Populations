# Synthetic Afterglow Populations

Scripts for generating synthetic long and short gamma-ray burst (GRB)
populations, simulating optical afterglow and kilonova observations, and
estimating detection metrics for survey and gamma-ray instruments.

The population generator samples burst properties, prompt emission and
afterglow parameters. The survey simulator uses those parameters and survey
pointings to produce simulated observations. The metrics script summarizes
detections, fading behavior and estimated rates.

## Repository contents

| Path | Purpose |
| --- | --- |
| `GenerateGRBs.py` | Generate a GRB population and prompt-emission observables. |
| `SimulateAfterglows.py` | Simulate optical observations using survey pointings and Redback models. |
| `RunMetrics.py` | Calculate detection metrics and rates from simulated observations. |
| `GenerateAfterglows.py` | Generate radio light curves for an existing population. |
| `data/` | Default population and afterglow parameters, kilonova parameters, and extinction measurements. |

## Requirements

Use Python 3 and an environment with the following dependencies:

- Population generation: NumPy, SciPy, pandas, Astropy, PyYAML and a Parquet
  engine such as PyArrow.
- Survey simulation: the above plus Matplotlib, PyArrow, Redback, dustmaps,
  tqdm and extinction. Argus simulations also require sncosmo.
- Radio light curves: VegasAfterglow, NumPy, pandas, Astropy, extinction and a
  Parquet engine.
- Metrics: NumPy, SciPy, pandas, Astropy and a Parquet engine.

The repository does not currently provide a dependency manifest or pinned
versions. Survey simulation requires a Redback installation that supports the
models and interfaces used by the scripts, including `vegas_tophat` when using
the default jet model.

Survey simulations additionally require:

1. A Parquet pointing database for each survey, including an `expMJD` column
   and the fields expected by Redback's `SimulateOpticalTransient`. Pointing
   databases are not tracked in this repository. By default the script looks
   for `pointing_dbs/<survey>_pointings_db.parquet` relative to the script;
   alternatively, pass paths with `--pointing_dbs`.
2. The Schlegel, Finkbeiner and Davis (SFD) dust maps installed and configured
   for `dustmaps`. See the [dustmaps documentation](https://dustmaps.readthedocs.io/)
   for configuration and downloading the SFD maps.
3. For Argus, `data/argus_g_wav.parquet` and `data/argus_r_wav.parquet`,
   each with `wavelength_nm` and `throughput` columns. These files are not
   tracked in the repository.

## Generate a population

Run commands from the repository root. For example:

```bash
python GenerateGRBs.py --population both --nevents 100 --seed 12345 --output GRB_population
```

This writes `GRB_population.parquet`. `--output` is a filename **without** the
extension; the script appends `.parquet`. With `--population both`, `--nevents`
is the number generated **per population**, so the example creates 100 short
and 100 long GRBs. The default population is `long`, the default count is
10,000, and the default seed is 12345. Use `--clobber` to overwrite an existing
output.

The output includes `grb_index`, population type, redshift, viewing geometry,
prompt-emission observables in the 10–1000, 15–150 and 50–300 keV bands, and
sampled afterglow parameters. It can be passed directly to the survey or radio
simulation scripts.

### Customize parameters

The generator loads the following defaults from `data/`:

| Option | Default | Description |
| --- | --- | --- |
| `--lgrb-pop-params` | `lgrb_pop_params_default.yaml` | Long-GRB population model. |
| `--sgrb-pop-params` | `sgrb_pop_params_default.yaml` | Short-GRB population model. |
| `--lgrb-params` | `lgrb_params_default.csv` | Long-GRB afterglow parameter samples. |
| `--sgrb-params` | `sgrb_params_default.yaml` | Short-GRB afterglow parameter distributions. |
| `--kilonova-params` | `kilonova_params_default.yaml` | Kilonova parameter distributions. |

Population model files accept YAML or JSON. Afterglow parameters accept a CSV
of posterior samples or a YAML/JSON distribution specification. Distribution
specifications support `uniform`, `fixed`, `normal`, `lognorm` and
`lognorm_fit`; see the supplied YAML files for examples and units. The long-GRB
CSV samples are drawn with replacement. Despite the command-line help saying
that `--lgrb-params` is required, the bundled CSV is used when it is omitted.

**Kilonova parameter caveat:** the generator currently writes sampled short-GRB
kilonova parameters without a `kn_` prefix, while long-GRB rows receive
`kn_`-prefixed NaN columns. The survey simulator reads the unprefixed parameter
names. Check the resulting columns and model inputs before interpreting
combined-population or kilonova results.

## Simulate survey observations

For example, after providing an LSST pointing database and the SFD dust maps:

```bash
python SimulateAfterglows.py \
  --model afterglow_models_sed \
  --surveys lsst \
  --model_parameters GRB_population.parquet \
  --pointing_dbs /path/to/lsst_pointings_db.parquet \
  --seed 12345
```

Supported survey names are `lsst`, `ztf`, `ls4` and `argus`. For multiple
surveys, provide names and pointing database paths in matching order. Their
pointing databases must have overlapping observation times. Supported models
are `afterglow_models_sed`, `mosfit_kilonova` and
`afterglow_kilonova_sed` (the default).

The example writes prepared parameters to
`lsst_simulations/afterglow_models_sed_parameters.parquet` and, if events are
detected, observations to
`lsst_simulations/afterglow_models_sed_all_simulated_observations.parquet`.
Events without detections are not written to the observations file. The script
assigns event times and sky positions if they are absent from the population;
the default coordinate bounds are RA 0–360 degrees and Dec -20–90 degrees.
Useful options include `--coord_range`, `--endtransienttime` (days),
`--stacking_interval` (days), `--jettype`, `--plot` and `--clobber`.

Without `--clobber`, the simulator reuses prepared parameters and attempts to
resume existing observations. The current resume path has limitations; use a
fresh output directory or `--clobber` for a clean rerun. `--save_json` and
`--reverse_shock` are parsed by the command line but are not currently passed
to the simulation.

## Generate radio light curves

```bash
python GenerateAfterglows.py \
  --grbpopulation GRB_population.parquet \
  --radio_lcs \
  --name example
```

This writes `GRB_afterglows_example_radiolcs.parquet` for events exceeding the
script's 0.006 mJy peak-flux threshold. The grid spans 0.1–1,000 days and
0.7–2 GHz. The input is read as Parquet even though the default filename in the
script ends in `.csv`. The optical detectability/output block in this script is
currently commented out; its optical selection flags do not perform that
classification.

## Calculate metrics

`RunMetrics.py` reads simulated observations as Parquet, population and
prepared-model parameters as CSV or Parquet, and two user-provided instrument
configuration JSON files: one for long GRBs and one for short GRBs. These
instrument JSON files are not included in the repository.

```bash
python RunMetrics.py \
  --lightcurves lsst_simulations/afterglow_models_sed_all_simulated_observations.parquet \
  --afterglowmodels lsst_simulations/afterglow_models_sed_parameters.parquet \
  --grbmodels GRB_population.parquet \
  --instruments /path/to/long_instruments.json /path/to/short_instruments.json \
  --output_suffix lsst
```

Each instrument JSON must contain an `instruments` array. Each entry needs
`name`, `instrument_name`, `sensitivity_type`, `sensitivity`, `fov` and
`duty_cycle`. The script selects the population column named
`<instrument_name>_<sensitivity_type>`; for example, `instrument_name` of
`15-150` and `sensitivity_type` of `photon_flux` select
`15-150_photon_flux`. Use field-of-view and sensitivity values consistent with
the script's rate calculations and population columns.

The script writes `metrics_<suffix>_<population>.csv` and
`rates_<suffix>_<population>.csv`. It counts detections and evaluates
multi-filter and fading criteria, then normalizes rates using hard-coded
long- and short-GRB prompt-flux thresholds. It expects event IDs with the
`afterglow_models_sed_` prefix and observation columns including
`event_id`, `band`, `time`, `time (days)`, `magnitude` and `e_magnitude`.
Verify that the installed Redback version produces the required schema.
The `--metrics` option does not currently bypass all other input loading and
still expects the per-population metrics files to exist.

For the full set of command-line options, run the relevant script with
`--help` after installing its dependencies.
