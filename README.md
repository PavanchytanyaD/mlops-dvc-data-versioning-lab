## Data Version Control (DVC)

This lab uses [DVC](https://dvc.org/) to version a dataset that changes over time,
store every version in a Google Cloud Storage bucket, run a reproducible training
pipeline on it, compare the model across data versions, try parameter experiments,
and go back to any earlier version of the data.

The model predicts whether the electricity price in New South Wales (Australia) goes
**up** compared with its average over the last 24 hours.

> **Lab Assignment 5 submission.** Adapted from
> [Data_Labs/DVC_Labs/Lab_1](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Data_Labs/DVC_Labs/Lab_1)
> in the [raminmohammadi/MLOps](https://github.com/raminmohammadi/MLOps) course
> repository. The setup is the same (DVC with a Google Cloud Storage remote in
> `us-east1` and a service account key, `dvc add` / `git commit` / `dvc push` for each
> data change, `git checkout` + `dvc checkout` to go back), and the dataset, the data
> versions, and the pipeline, metrics, experiments and automation are new. See
> [My Modifications](#my-modifications).

---

## Dataset

The **Elec2** electricity market dataset ([OpenML 151](https://www.openml.org/d/151)),
from the Australian New South Wales Electricity Market. It is not used in any of the
course labs.

- One row every 30 minutes, 7 May 1996 to 6 December 1998 (45,312 rows).
- 7 inputs, scaled to 0 to 1 by the dataset's authors: `day` (day of the week), `period`
  (time of day), `nswprice`, `nswdemand` (New South Wales), `vicprice`, `vicdemand`
  (Victoria) and `transfer` (electricity moved between the two states).
- Target `up`: 1 if the NSW price is above its 24-hour average, 0 if below.
- The file stores the date as a number from 0 to 1. The rows are in time order, so
  `src/get_data.py` rebuilds the real timestamp from the row number.
- Victoria's columns were not recorded before 5 May 1997 and are filled with a constant
  until then.

Source: Harries, M. (1999). Splice-2 comparative evaluation: Electricity pricing.
University of New South Wales. Distributed on OpenML (dataset 151).

### Data versions

The dataset is versioned the way a real one grows: a new year of data arrives, and
later a data problem is fixed. Every version was built with `src/get_data.py`, tracked
with `dvc add`, committed, tagged and pushed to the bucket.

| Git tag | Command | Rows | Dates | DVC hash (MD5) | Size |
|---|---|---|---|---|---|
| `data-v1` | `python src/get_data.py --until 1996-12-31` | 11,472 | May to Dec 1996 | `1c2e426a…` | 0.9 MB |
| `data-v2` | `python src/get_data.py --until 1997-12-31` | 28,992 | May 1996 to Dec 1997 | `4dbbc800…` | 2.2 MB |
| `data-v3` | `python src/get_data.py` | 45,312 | May 1996 to Dec 1998 | `19511fb6…` | 3.5 MB |
| `data-v4` | `python src/get_data.py --drop-victoria-filler` | 27,888 | May 1997 to Dec 1998 | `80a8eede…` | 2.2 MB |

Only `data/electricity.csv.dvc` (a few lines with the hash and size) is in git. The
CSV itself lives in the DVC cache and in the bucket, stored under its hash
(`files/md5/1c/2e426a…` for v1).

---

## My Modifications

The original lab tracks a 28-byte test file (`data/data.txt`) and describes, but does
not run, the steps for the Kaggle credit card data. Its README lists pipelines,
metrics, params, plots and experiments in a command table but never uses them. In
this version:

- **A real dataset with real versions:** four tagged versions of the electricity data
  (a year arriving at a time, then a cleaning fix), each pushed to Google Cloud
  Storage. The original has one test file.
- **Credentials kept out of git:** the original commits `.dvc/config` with
  `credentialpath = /home/ramin/.../dvc-lab-fall-25-4b6d9e73e256.json`, a path that only
  exists on the author's machine. Here the key path is set with
  `dvc remote modify --local`, so it goes into `.dvc/config.local`, which DVC never
  commits. `.gitignore` also blocks every `*.json` except `metrics.json`.
- **Least-privilege service account:** the README suggests the `Owner` role. Here the
  service account has `Storage Object Admin` on this one bucket only, nothing else in
  the project.
- **A DVC pipeline:** `dvc.yaml` with three stages (prepare, train, evaluate),
  parameters in `params.yaml`, `dvc.lock` recording the exact hash of every input and
  output, and `dvc repro` running only the stages whose inputs changed.
- **Metrics and plots:** `metrics.json` (ROC-AUC, accuracy, F1) and two plot files
  (ROC curve, confusion matrix) declared in `dvc.yaml`, compared across data versions
  with `dvc metrics diff`.
- **A fair comparison between versions:** the test set is the last 120 days of the
  data, so `data-v3` and `data-v4`, which both end on 6 Dec 1998, are scored on exactly
  the same 5,760 rows.
- **Experiments:** four `dvc exp run` experiments with different parameters, compared
  with `dvc exp show`.
- **Going back to an old version, tested:** done from a fresh clone with an empty
  cache, and again in GitHub Actions on every push.
- **Tests and GitHub Actions:** pytest tests for the data script, the split, the
  evaluation and the four tagged versions, and a workflow that pulls everything from
  the bucket with the service account key (stored as the `GCP_SA_KEY` secret), checks
  that `dvc repro` reproduces the committed results, compares versions, applies a
  ROC-AUC quality gate, and switches to `data-v1` and back.
- **Small fixes to the original README's commands:** `dvc remote modify --lab2
  credentialpath ...` is not valid DVC syntax (the remote name is a positional
  argument: `dvc remote modify lab2 credentialpath ...`), and `git add
  data/CC_GENERAL_csv.dvc` names a file `dvc add` would not create
  (`data/CC_GENERAL.csv.dvc`).

---

## How It Works

The sections follow the command groups in the original README.

### 1. Project setup and configuration

```sh
dvc init
dvc remote add -d gcs gs://mlops-dvc-lab-ge9qf-dvc
dvc remote modify --local gcs credentialpath ~/.config/mlops-dvc-lab/dvc-sa-key.json
```

`.dvc/config` (committed):

```
[core]
    remote = gcs
['remote "gcs"']
    url = gs://mlops-dvc-lab-ge9qf-dvc
```

`.dvc/config.local` (not committed) holds only the key path.

### 2. Data tracking and versioning

For each version:

```sh
python src/get_data.py --until 1996-12-31     # build the data
dvc add data/electricity.csv                    # hash it, move it to the cache
git add data/electricity.csv.dvc data/.gitignore
git commit -m "track data v1 (1996) with dvc"
dvc repro                                       # run the pipeline on it
git add dvc.lock metrics.json plots
git commit -m "run pipeline on data v1"
git tag -a data-v1 -m "data v1: May to Dec 1996"
dvc push                                        # upload data, model and outputs
```

### 3. Storage and syncing

`dvc push` uploads everything in the cache that the bucket does not have yet, and
`dvc pull` downloads what the current commit needs. After the four versions,
`dvc status -c` reports `Cache and remote 'gcs' are in sync`. The bucket holds about
21 MB: four versions of the data plus the prepared splits and the model for each.

### 4. Pipelines and experiments

`dvc.yaml`:

| Stage | Command | Depends on | Writes |
|---|---|---|---|
| prepare | `python src/prepare.py` | `data/electricity.csv`, `params.prepare` | `data/prepared/train.csv`, `test.csv` (last 120 days) |
| train | `python src/train.py` | `train.csv`, `params.train` | `model/model.joblib` (gradient boosting) |
| evaluate | `python src/evaluate.py` | model, `test.csv` | `metrics.json`, `plots/roc.csv`, `plots/predictions.csv` |

`dvc dag`:

```
+--------------------------+
| data/electricity.csv.dvc |
+--------------------------+
              *
              *
              *
         +---------+
         | prepare |
         +---------+
         **        **
       **            *
      *               **
+-------+               *
| train |             **
+-------+            *
         **        **
           **    **
             *  *
        +----------+
        | evaluate |
        +----------+
```

### 5. Metrics, params and plots

```sh
dvc metrics show
dvc metrics diff data-v1 data-v3
dvc metrics diff data-v3 data-v4
dvc plots show          # writes dvc_plots/index.html with the ROC curve and confusion matrix
```

### 6. Debugging and info

`dvc status` (pipeline and data up to date?), `dvc diff data-v3 data-v4` (which
tracked files changed), `dvc version`, `dvc doctor`.

### 7. Going back to a previous version

```sh
git checkout data-v1
dvc pull           # or dvc checkout, if the version is already in the local cache
# data/electricity.csv is now the 1996 data, metrics.json shows v1's scores
git checkout main
dvc checkout
```

---

## Results

### The model on each data version

Test set: the last 120 days of each version (5,760 rows).

| Version | Training rows | Test period | ROC-AUC | Accuracy | F1 |
|---|---|---|---|---|---|
| `data-v1` | 5,712 | Sep to Dec 1996 | 0.7913 | 0.7087 | 0.6832 |
| `data-v2` | 23,232 | Sep to Dec 1997 | 0.8031 | 0.7134 | 0.5210 |
| `data-v3` | 39,552 | Aug to Dec 1998 | 0.9074 | 0.7932 | 0.8084 |
| `data-v4` | 22,128 | Aug to Dec 1998 | 0.9064 | 0.7873 | 0.8048 |

`dvc metrics diff data-v3 data-v4` (same test rows, so this measures only the cleaning):

```
Path          Metric    data-v3    data-v4    Change
metrics.json  accuracy  0.7932     0.7873     -0.0059
metrics.json  f1        0.8084     0.8048     -0.0036
metrics.json  roc_auc   0.9074     0.9064     -0.001
```

- **More data helped:** from v1 to v3, ROC-AUC rose from 0.79 to 0.91.
- **Removing the filler rows did not change the model's quality** (0.001 ROC-AUC on the
  same test rows), while dropping 17,424 rows of made-up Victoria values. This is the
  kind of question DVC answers directly: the data change is a commit, and its effect
  is one `dvc metrics diff` away. `main` keeps v4 because its data has no invented
  values and the model is as good.

### Experiments (`dvc exp run --temp -S ...`)

| Experiment | Change | ROC-AUC | Accuracy | F1 |
|---|---|---|---|---|
| `main` | 300 iterations, learning rate 0.05, 31 leaves | 0.9064 | 0.7873 | 0.8048 |
| `leaves-15` | `train.max_leaf_nodes=15` | 0.9097 | 0.7818 | 0.8023 |
| `lr-0.02-iter-600` | `train.learning_rate=0.02 train.max_iter=600` | 0.9083 | 0.7917 | 0.8087 |
| `leaves-63` | `train.max_leaf_nodes=63` | 0.8991 | 0.7889 | 0.8046 |
| `lr-0.1` | `train.learning_rate=0.1` | 0.8957 | 0.7845 | 0.8015 |

The best experiment is 0.003 ROC-AUC above `main`, so the committed settings stay.
Experiments are kept by DVC (`dvc exp show`), not committed, and one can be applied with
`dvc exp apply leaves-15`.

### Going back to v1 from a fresh clone

A new clone has only `data/electricity.csv.dvc`. With an empty cache:

```
dvc pull                 -> 27,888 rows, 5 May 1997 to 6 Dec 1998 (v4)
git checkout data-v1
dvc pull                 -> 11,472 rows, 7 May 1996 to 31 Dec 1996, MD5 1c2e426a… (same as the tag)
dvc metrics show         -> roc_auc 0.7913 (v1's score)
git checkout main
dvc checkout             -> 27,888 rows again; "Data and pipelines are up to date."
```

---

## Project Structure

```
.
├── .dvc/
│   ├── config                    # remote: gs://mlops-dvc-lab-ge9qf-dvc
│   └── config.local              # key path (not in git)
├── data/
│   ├── electricity.csv.dvc       # hash and size of the current data version
│   └── .gitignore                # keeps the CSV and prepared/ out of git
├── dvc.yaml                      # pipeline: prepare -> train -> evaluate
├── dvc.lock                      # hashes of every input and output of the last run
├── params.yaml                   # test window, model settings, quality gate
├── metrics.json                  # dvc metrics
├── plots/                        # dvc plots: roc.csv, predictions.csv
├── model/.gitignore              # model.joblib is a DVC output
├── src/
│   ├── get_data.py               # builds each data version from OpenML
│   ├── prepare.py                # time-ordered split, last 120 days = test
│   ├── train.py                  # gradient boosting
│   ├── evaluate.py               # metrics and plot files
│   └── check_metrics.py          # ROC-AUC quality gate for CI
├── tests/
│   ├── test_pipeline.py          # data script, split, evaluation
│   └── test_versions.py          # the four tagged versions
├── requirements.txt              # dvc[gs], pandas, scikit-learn, pyyaml (pinned)
├── requirements-dev.txt          # + pytest
└── .github/workflows/dvc.yml
```

---

## How to Run

### Prerequisites

- Python 3.11 and Git
- A Google Cloud project with billing turned on (for your own bucket)

### Step 1: Get the code

```sh
git clone https://github.com/PavanchytanyaD/mlops-dvc-data-versioning-lab.git
cd mlops-dvc-data-versioning-lab
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

The repository's bucket is private, so to use DVC's remote features you need your own.

### Step 2: Create a bucket and a service account

In the [Google Cloud Console](https://console.cloud.google.com/), or with `gcloud`:

```sh
gcloud storage buckets create gs://<your-bucket> --location us-east1 --uniform-bucket-level-access
gcloud iam service-accounts create dvc-lab --display-name "DVC lab"
gcloud storage buckets add-iam-policy-binding gs://<your-bucket> \
  --member serviceAccount:dvc-lab@<your-project>.iam.gserviceaccount.com \
  --role roles/storage.objectAdmin
gcloud iam service-accounts keys create ~/dvc-sa-key.json \
  --iam-account dvc-lab@<your-project>.iam.gserviceaccount.com
```

Keep the key file outside the repository.

### Step 3: Point DVC at your bucket

```sh
dvc remote modify gcs url gs://<your-bucket>
dvc remote modify --local gcs credentialpath ~/dvc-sa-key.json
```

### Step 4: Rebuild the data versions and push them

The data is not in git, so recreate each version and push it to your bucket:

```sh
python src/get_data.py --until 1996-12-31 && dvc add data/electricity.csv && dvc repro && dvc push
```

Repeat with `--until 1997-12-31`, with no options, and with `--drop-victoria-filler`
for v2, v3 and v4. With the pinned packages the script builds the same file every time, so the hashes
match the table above. If OpenML answers 503 (it is sometimes down for a while),
download the ARFF file once and pass it with `--source path/to/electricity-normalized.arff`.

### Step 5: Explore

```sh
dvc dag
dvc metrics show
dvc metrics diff data-v1 data-v4
dvc exp run --temp -n my-exp -S train.learning_rate=0.1
dvc exp show
git checkout data-v1 && dvc checkout      # needs v1 in your cache or bucket
```

### Step 6: Tests

```sh
pytest
```

The 10 tests cover the timestamp rebuild, the `--until` and filler options, the
120-day split (and that two versions ending on the same day get the same test rows),
the evaluation outputs, and the four tagged versions (different hashes, sizes, v3
better than v1, v3 and v4 scored on the same rows).

### Step 7: GitHub Actions

Add the service account key as a repository secret named `GCP_SA_KEY` (Settings >
Secrets and variables > Actions). On every push, `.github/workflows/dvc.yml` runs the
tests, pulls from the bucket, checks that `dvc repro` gives the committed `dvc.lock` and
`metrics.json`, prints the metric differences between versions, applies the ROC-AUC
gate (at least 0.75), and switches to `data-v1` and back.

---

## Troubleshooting

- **A 403 or permission error on `dvc push` / `dvc pull`:** the service account has no
  role on the bucket, or `credentialpath` points to the wrong file. Check
  `cat .dvc/config.local`.
- **`dvc checkout` says a file is missing from the cache:** that version was never
  downloaded; run `dvc pull` (it fetches from the bucket).
- **`git push` does not send the tags:** use `git push --follow-tags` or `git push --tags`.
- **`dvc exp run -S ...` changed `params.yaml`:** without `--temp`, experiments run in
  the workspace and leave the changed parameters there. Use `--temp`, or restore with
  `git checkout params.yaml`.
