# Dual-target Pareto search

Use Python 3.10 and run the following from the repository root in a clean environment.

```sh
python -m pip install -r requirements-pareto.txt
python -m unittest discover -s tests -v
```

## Generation inputs

The [example YAML](../config/nampt_irak4_pareto.yaml) uses paths relative to the working directory.
Provide the following files locally. Only load trusted model, vocabulary and checkpoint files.

- For each generator, provide its architecture JSON, Keras weights and matching pickled
  token list at the paths in `model_setting`, `syn_model_setting`, `token` and `syn_token`.
  Use compatible sequence lengths and vocabularies.
- Put a native LightGBM pIC50 model in each of `inputs/NAMPT/lightgbm.txt` and
  `inputs/IRAK4/lightgbm.txt`. The toxicity predictor expects a pickled mapping at
  `data/model/lgb_models.pickle` with a fitted LightGBM estimator under `Tox`.
  All three predictors use 2,048-bit radius-2 Morgan fingerprints.
- Copy the RDKit SA score fragment table from `Contrib/SA_Score/fpscores.pkl.gz`
  to `data/fpscores.pkl.gz`.
- Set `QVINA2_BIN` to the path of a QVina2 executable or configure `qvina2_bin`
  for each receptor. The program reads the executable to calculate its checksum.
- For each target, place the prepared `receptor.pdbqt` and `site.json` beside its
  LightGBM model. The site file needs `center` and `size` as arrays of three
  numbers in angstroms, and `receptor_sha256` as the lowercase SHA-256 hex digest of
  the exact PDBQT file. Supply a validated box in that receptor's coordinate frame.

## Run

```sh
python scripts/run_pareto_generation.py -c config/nampt_irak4_pareto.yaml
```

Use a fresh output directory for each new run. The dedicated entry point enables
vector rewards and Pareto-UCB selection. The scalar CSV reward is diagnostic only.
The five objectives cover the two predicted activities, synthetic accessibility,
predicted acute toxicity and a preference for cLogP in [1, 3].

The standard generator starts the search. At 5,000, 6,000, 7,000, 8,000 and 9,000
unique accepted structures the search ranks parents by property tier, scaffold
round, Pareto rank and crowding distance. The first tier requires both predicted
pIC50 values >= 6, SA and toxicity scores <= 3, cLogP in [1, 3] and QED >= 0.6.
The second tier drops the QED condition. Remaining parents form the third tier.
Each round seeks 20 parents and requires at least 10 with accepted extensions.

For each eligible carbon bearing hydrogen, the search constructs a rooted SMILES
prefix and tests C, N, O, S, F and Cl additions. The same attachment site and
first atom must pass in each receptor's own coordinate frame. Accepted prefixes
include that first atom. The augmented generator samples from these nodes after
the first reinsertion. Geometry checks apply to the first step only. Completed
molecules undergo connectivity and property checks. Full-library docking is a
separate analysis outside this entry point.

The output directory contains the accepted molecules (`result_C1.0.csv` at the
default exploration constant), `pareto_front.csv`, `pareto_metrics.json`,
`selected_mothers.csv`, `direction_site_audit.csv` and `synonymous_events.csv`.
The docking cache is keyed by molecule and docking protocol.
