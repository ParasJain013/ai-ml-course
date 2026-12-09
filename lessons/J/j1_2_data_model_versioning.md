# J1.2 Data and model versioning

**Core** · Part J, week J1 (course week 28) · ~2 h · Lab:
[`labs/J/j1_2_data_model_versioning.py`](../../labs/J/j1_2_data_model_versioning.py)

## Why it matters

A model is built from code *and* data. Git versions the code, but the data usually lives in a folder or a bucket
where `train_final_v2.csv` is overwritten on Tuesday. Then three things break. You cannot rebuild last month's model,
because its training file no longer exists. You cannot explain why this week's model is worse, because you cannot
tell whether the code or the data changed. And someone re-splits "the same data" with a new seed, and the test set
fills with rows the model trained on. This lesson versions data by content, freezes splits, and adds a **model
registry**: a list of every model you might serve, each traceable to the run, commit and data snapshot that made it,
with a movable name ("champion") that serving code loads. That traceability (**lineage**) is also what an auditor,
a regulator or your future self asks for.

## Prerequisite check

- Can you explain what a hash function does and why two different files almost never share a SHA-256? If not, read
  the "Intuition" section slowly; no earlier lesson covers it.
- Do you know why the test set must never be used for choices, and what leakage is? If not, revisit
  [B1.4](../B/b1_4_data_leakage.md) and [B1.1](../B/b1_1_ml_workflow.md).
- Can you log a run's parameters, tags and model to MLflow and find it again with `search_runs`? If not, do
  [J1.1](j1_1_experiment_tracking.md) first.
- Do you know what overfitting does to the gap between training and test accuracy? If not, revisit
  [B4.5](../B/b4_5_bias_variance.md).

## Intuition

**A name is not a version.** `adult_clean_final.csv` tells you nothing about what is inside, and the file can be
replaced while its name stays the same. A date tells you when someone saved it, not what they saved. What does
identify the contents is a **content hash**: run the file's bytes through SHA-256 and you get a 64-character
fingerprint. Change one byte and the fingerprint changes completely; keep the bytes and it stays the same, whatever
the file is called or wherever it lives. A **snapshot** is a set of files identified by the hashes of their contents.

> **Bridge:** a dataset hash is a container image digest (`sha256:...`), and a snapshot manifest is the image
> manifest that lists layer digests. A mutable alias like `champion` is the `latest` tag: convenient to deploy from,
> useless as a record of what ran. **Where it breaks:** two images with the same digest behave the same. Two datasets
> with the same hash contain the same bytes, but they can still *mean* different things: if the team redefines the
> label ("income > 50K" becomes "income ≥ 50K"), or one export writes Windows line endings, the hash and the meaning
> come apart in both directions. So the manifest also records the label definition and the schema, and the files are
> written in one fixed byte format.

**Freeze the splits.** The train, validation and test split is part of the data, not something each run recomputes.
If a later run re-splits with a different seed, its "test" rows are mostly rows an earlier model was trained on. Any
comparison between the two models is then contaminated. Write the three split files once, snapshot them together, and
have every run read them.

**DVC** (Data Version Control) is the common tool for this. `dvc add data/train.csv` hashes the file, moves its bytes
into a cache, and writes a tiny text file, `data/train.csv.dvc`, containing the hash. Git tracks the small pointer
file; the data goes to a **DVC remote** (a folder, S3, GCS...). Checking out an old commit and running `dvc checkout`
brings back the exact bytes that commit pointed to. So a git commit pins both code and data.

**A model registry** is a named list of model versions. Registering a run's model creates version 1, 2, 3... of a
**registered model**. An **alias** is a movable pointer to one version: `champion` for what serves traffic, maybe
`challenger` for what is being tested. Serving code always loads `models:/adult-income@champion`; promoting a model or
rolling it back is moving the alias, not redeploying code.

**Lineage** is the chain back from a served model: version → run → commit → data snapshot → split sizes and label
definition. With it you can answer "what was this model trained on?" in one command, and you can rebuild it.

## The math

**Symbols**

| Symbol | Meaning | Shape / unit |
|---|---|---|
| $h(\cdot)$ | a cryptographic hash (SHA-256): bytes in, 256-bit fingerprint out | — |
| $f_1, \dots, f_m$ | the files of a snapshot | — |
| $\mathrm{id}$ | the snapshot's content id | 12 hex characters here |
| $n$ | rows in the dataset | int |
| $\pi_{\text{train}}$ | the share of rows in the training split | in $(0, 1)$ |
| $c$ | the share of a re-split test set that the old model trained on | in $[0, 1]$ |
| $a_{\text{seen}}, a_{\text{unseen}}$ | the model's accuracy on rows it trained on, and on rows it did not | in $[0, 1]$ |

**A content id for a set of files.** Hash each file, sort the hashes (so the order the files are listed in does not
matter), join them, and hash the result:

$$\mathrm{id} = h\big(\operatorname{sort}(h(f_1), \dots, h(f_m))\big), \text{ truncated to 12 hex characters.}$$

File names are not in the formula, so renaming a file keeps the id. The manifest records the names (and which file is
train, validation or test), and it is written once: the first manifest for an id is the one the id means. Twelve hex
characters are 48 bits, about $2.8 \times 10^{14}$ values; the chance that two of a few thousand snapshots collide is
about $k^2 / 2^{49}$ for $k$ snapshots, negligible. A security-sensitive system keeps the full 64 characters.

**What re-splitting does.** Suppose the first split put a share $\pi_{\text{train}}$ of all rows in training, and a
new random split is drawn independently. Each row of the new test set was a training row with probability
$\pi_{\text{train}}$, so the expected contaminated share is

$$c = \pi_{\text{train}}.$$

The accuracy the re-split "test" reports is a mixture of the two accuracies, weighted by those shares:

$$a_{\text{reported}} = c \cdot a_{\text{seen}} + (1 - c) \cdot a_{\text{unseen}}.$$

The more the model overfits ($a_{\text{seen}} \gg a_{\text{unseen}}$), the more the reported number lies.

## Worked example by hand

**Ten rows.** The original split put rows 1–6 in train, 7–8 in validation, 9–10 in test. Someone re-splits and the
new test set is rows 3 and 9. Row 3 was a training row, so half the new test set is contaminated.

**At scale.** $n = 10{,}000$ rows split 60/20/20, then re-split the same way. The new test set has 2,000 rows; each
was in the old training split with probability 0.6, so about $0.6 \times 2{,}000 = 1{,}200$ of them were trained on.

**The reported score.** If the model is right on 95% of rows it saw and 85% of rows it did not:
$a_{\text{reported}} = 0.6 \times 0.95 + 0.4 \times 0.85 = 0.570 + 0.340 = 0.91$. The honest test accuracy is 0.85;
the re-split test says 0.91.

```text
== worked example by hand ==
10 rows; old train [1, 2, 3, 4, 5, 6], val [7, 8], test [9, 10]; a new split puts [3, 9] in test
rows of the new test set the old model trained on: [3] -> 1/2
n = 10,000, a 60/20/20 split, then a fresh one: expected test rows the model trained on = 0.6 x 2,000 = 1,200
accuracy on seen rows 0.95, on unseen rows 0.85: the re-split test reports 0.6 x 0.95 + 0.4 x 0.85 = 0.91, not 0.85
```

## Key plot

![Bar chart of a random forest's accuracy: 0.994 on its training rows, 0.848 on the frozen test split, and 0.934 to 0.937 on the test sets of five fresh random re-splits; the title says re-splitting reports 0.935 while the honest test score is 0.848](img/j1_2_frozen_vs_resplit.png)

One model, one dataset. Only the frozen test split gives the honest 0.848. Every re-split "test" reports about 0.935,
because about 60% of its rows were training rows. The bars look consistent with each other, which makes the error
easy to believe.

## From scratch in Python

**The data.** The same 8,000-row stratified sample of UCI Adult as J1.1, with the label written as 0/1 and its
definition recorded as a sentence (`LABEL_DEFINITION`):

```text
== data ==
UCI Adult: 8,000 rows x 13 columns (12 features + the label), positive rate 0.239
```

**Fixed bytes.** `write_csv` always writes `\n` line endings, no index column, UTF-8. A hash sees bytes, so the same
table must always produce the same bytes. **`snapshot(folder, label_definition)`** hashes each CSV with SHA-256 (in
1 MB chunks, so a 50 GB file never sits in memory), reads it once to record row count, schema and positive rate,
copies the bytes into `store/objects/<sha256>` unless that object already exists, computes the id from the sorted
hashes, and writes `store/snapshots/<id>.json` if it does not exist yet. **`restore(id, dest)`** copies each object
back under its recorded name and re-checks every hash.

The lab writes the frozen 60/20/20 split as `train.csv`, `val.csv` and `test.csv`, snapshots it, then tries three
changes:

```text
== from scratch: snapshot by content hash ==
frozen splits snapshotted: id be2d58d6b13c
  test.csv   1600 rows   141,391 bytes  positive rate 0.2394  sha256 e76bd86e9d08
  train.csv  4800 rows   421,361 bytes  positive rate 0.2392  sha256 2befa8b60fc2
  val.csv    1600 rows   141,204 bytes  positive rate 0.2394  sha256 2474e168e06d
rename test.csv -> holdout.csv:        id be2d58d6b13c (same bytes, same id)
change one cell (row 0 age +1):        id 31740d373314 (different)
same table saved with Windows newlines: id b5f65924d50c (different: bytes, not meaning)
store: 4 snapshot calls -> 3 distinct ids; 12 file names -> 5 stored files (identical bytes are stored once)
```

The rename keeps the id; one changed cell gives a new id, as it should. The third line is the trap: the same table
written with `\r\n` line endings (what Windows tools often produce) has different bytes, so it gets a different id
though nothing in the data changed. Byte hashing is strict in both directions, which is why you fix the byte format
when you write. The store keeps 5 objects for 12 file names: the validation and test files never changed, so they
were stored once. That is how DVC and git avoid storing the same bytes twice.

**Why freeze, measured.** A random forest (it overfits, which makes the effect easy to see) is trained on the frozen
training split and scored on the frozen test split, then on the test sets of five fresh random 60/20/20 re-splits:

```text
== from scratch: frozen split versus re-splitting ==
random forest trained on the frozen train split: train accuracy 0.9935, frozen test 0.8475
re-split seed 1: 61.6% of the new test rows were training rows; test accuracy 0.9356 (mixture formula 0.9385)
re-split seed 2: 56.5% of the new test rows were training rows; test accuracy 0.9350 (mixture formula 0.9332)
re-split seed 3: 61.0% of the new test rows were training rows; test accuracy 0.9369 (mixture formula 0.9361)
re-split seed 4: 58.5% of the new test rows were training rows; test accuracy 0.9337 (mixture formula 0.9337)
re-split seed 5: 60.1% of the new test rows were training rows; test accuracy 0.9363 (mixture formula 0.9355)
mean re-split 'test' accuracy 0.9355 vs frozen 0.8475: +0.0880 of pure leakage
```

About 60% of each new test set was training data, as $c = \pi_{\text{train}} = 0.6$ predicts. The mixture formula
uses the seen rows' accuracy (0.9935) and the accuracy on the unseen rows of that same re-split, and it lands within
0.003 of the measured score. (It is not exact because the unseen rows of a re-split include old validation rows, a
slightly different sample from the frozen test rows.) The leakage is worth 8.8 accuracy points, larger than the gap
between most models you will ever compare.

## With DVC

The lab makes a throwaway git repository in `outputs/j1_2/dvc_demo/` (never the course repository) with a local
DVC remote next to it, and runs DVC in-process through `dvc.cli.main`, which is the same as typing the commands:

```bash
git init && dvc init && git commit -m "init dvc"
dvc add data/train.csv                   # hash, cache, write data/train.csv.dvc and data/.gitignore
dvc remote add -d local ../dvc_remote    # where `dvc push` sends the bytes
dvc push
git add data/train.csv.dvc data/.gitignore .dvc/config && git commit -m "data v1"
```

```text
== with DVC: version the training file next to the code ==
data/train.csv.dvc, the pointer git stores instead of the data:
  outs:
  - md5: f7f33844794a07cf2ac8bf42815dee12
    size: 421361
    hash: md5
    path: train.csv
its md5 equals hashlib.md5 of the file: matches DVC: OK
files git tracks: ['.dvc/.gitignore', '.dvc/config', '.dvcignore', 'data/.gitignore', 'data/train.csv.dvc']
data/.gitignore keeps the CSV out of git: '/train.csv'
v1 md5 f7f33844794a, v2 md5 58029add900c: one commit per data version
git checkout HEAD~1 -- data/train.csv.dvc; dvc checkout -> md5 f7f33844794a (v1 again: True)
deleted the file and the local cache, then dvc pull from the remote -> md5 58029add900c (v2: True)
~ git log: ['3ef25cd data v2: one age corrected', 'e867e0a data v1: frozen training split', 'd695a18 init dvc']
```

DVC uses MD5 rather than SHA-256 (fine for detecting changes; MD5 is not safe against someone deliberately forging a
collision, which is not the threat here). The pointer holds the hash and size; git tracks only small text files, and
`data/.gitignore` keeps the CSV itself out of git. After a second data version is committed, going back is two
commands: check out the old pointer with git, then `dvc checkout` makes the file match it. Deleting both the file
and the local cache and running `dvc pull` restores it from the remote, which is what a teammate or a CI job does on
a fresh clone.

In your own project the same pattern applies, with two course rules: the data stays gitignored (only `.dvc` pointers
are committed), and the remote lives outside the repository (a folder on another disk, or a bucket).

## With the MLflow model registry

Four models are trained on the snapshot, restored from the store into a working folder (so every model provably
reads the snapshot, not an in-memory dataframe). Each run logs `data_id` as a parameter and a tag, plus the git
commit, and its model is registered under one name, `adult-income`:

```text
== the model registry: versions, a champion alias, rollback ==
version 1: logistic    val AUC 0.9112
version 2: forest      val AUC 0.9209
version 3: hgb-default val AUC 0.9237
version 4: hgb-tuned   val AUC 0.9224
champion -> v3 (hgb-default); models:/adult-income@champion predicts [0.003 0.162 0.026]
promote:  champion -> v4 (hgb-tuned); same URI now predicts [0.014 0.198 0.064]
rollback: champion -> v3 (hgb-default); predicts [0.003 0.162 0.026]
the serving code loads 'models:/adult-income@champion' and never changes; only the alias moves
```

Version 4 uses J1.1's best cross-validated configuration and scores 0.0013 below the default on this validation
split. That is within the noise J1.1 measured, so neither is clearly better; the lab promotes v4 anyway to show the
mechanics, then rolls back. The same URI returns different probabilities as the alias moves: the alias is the
deployment switch.

`client.set_registered_model_alias(name, "champion", version)` moves the alias; `get_model_version_by_alias` reads
it. Older MLflow versions used fixed **stages** (`Staging`, `Production`, `Archived`) through
`transition_model_version_stage`; stages are deprecated in favour of aliases and tags (VERIFY (as of 2026-12) in the
MLflow docs for your version). Each model is saved with skops (J1.1), trusting exactly the types skops reports for a
pipeline this process just built. Never do that for a file someone sent you.

**Lineage**, from the registered version back to the data:

```text
== lineage: model -> run -> commit -> data -> splits ==
model   adult-income v3 (aliases ['champion'])
run     hgb-default, val_auc 0.9237
~ commit  cc1babb211
data    snapshot be2d58d6b13c: {'test.csv': 1600, 'train.csv': 4800, 'val.csv': 1600}
label   income: 1 if the census record's income field is '>50K' (US dollars, 1994 extract), else 0
restored snapshot be2d58d6b13c, retrained from the run's params: val AUC 0.9237 -> identical
```

`lineage(name, version)` follows `model_version.run_id` to the run, reads the `data_id` and `git_commit` tags, and
opens the snapshot manifest. Then the lab does what an audit would ask: restore that snapshot into a new folder,
retrain with the run's configuration, and check the validation AUC is identical. It is, so the model can be rebuilt
from its record alone. (The manifest shows `test.csv`, not `holdout.csv`: the rename produced the same id, and the
store kept the manifest the id was first written with.)

## In practice

- **When to use it:** as soon as a dataset feeds more than one run. Snapshot the frozen splits at the start of a
  project (P9 M0 does this), log the snapshot id on every run, and register every model that might be served.
- **Failure modes:**
  - *Re-splitting per run:* inflated test scores (+8.8 points here). Notice it when split sizes or positive rates
    differ between runs that claim the same data, or when `data_id` differs.
  - *Versioning by file name or date:* the file changes, the name does not. Notice it when a rerun of an old commit
    gives a different number.
  - *Byte format drift:* the same table hashes differently after a tool re-saves it. Write files through one function
    with a fixed format.
  - *Meaning drift with the same bytes:* the label definition or a unit changes in the documentation but not in the
    file. Record the definition in the manifest and review changes to it.
  - *Data in git:* the repository balloons and personal data ends up in history forever. Keep data in the DVC remote
    and commit only pointers.
  - *Serving a version number instead of an alias:* every promotion becomes a code change and a redeploy.
  - *Deleting old versions or snapshots:* a rollback or an audit finds nothing to go back to. Archive; set retention
    deliberately (J2.5).
- **Defaults that work:**
  - Content-addressed snapshots of frozen splits; the manifest records names, roles, row counts, schema, the label
    definition and the source.
  - `data_id` and `git_commit` tags on every run; models registered under one name per prediction task.
  - Aliases `champion` and `challenger`; promotion and rollback are alias moves, logged with who and why.
  - DVC with a remote outside the repository for files; for tables in a database, snapshot an export or record the
    query plus a table version (VERIFY (as of 2026-12): tools such as lakeFS, Delta Lake or Iceberg time travel).

## Exercises

Save your work to `my-work/J/j1_2_data_model_versioning.md` (and `.py`) and ask for a review.

1. **By hand:** A dataset of 50,000 rows was split 70/15/15 and a model trained on the 70%. Its accuracy is 0.97 on
   rows it trained on and 0.88 on rows it did not. (a) A colleague re-splits 70/15/15 with a new seed and scores the
   old model on the new test set. How many of the new test rows do you expect it trained on, and what accuracy do
   you expect the colleague to report? (b) The colleague instead re-splits 80/10/10. Recompute both numbers.
   (c) Three snapshot files have hashes beginning `c3`, `0a` and `7f`. In what order do they enter the id formula, and
   does listing the files in a different order change the id?
2. **Code:** Copy the lab. (a) Add `diff(id_a, id_b)` that compares two snapshot manifests and prints, per file name,
   whether the file is unchanged, changed, added or removed, with the row-count change and any schema change. Run it
   on the v1 and edited snapshots. (b) Add a `canonical_hash(df)` that hashes the table's *contents* rather than its
   bytes (sort the columns by name, write a fixed CSV format, hash that) and show that the v1 and Windows-newline
   versions of `train.csv` now get the same hash while the edited one still differs. (c) Write `promote(name,
   version, reason)` that moves `champion`, keeps the previous champion under the alias `previous`, and records the
   reason and time as a tag on the new version; `rollback(name)` moves `champion` back to `previous`. Demonstrate
   both.
3. **Think:** Your fraud model's training data is a nightly export of a Postgres table that the payments team owns.
   Last month they changed how refunds are labelled. Design versioning for this setup: what you snapshot and when,
   where the bytes live, what goes in the manifest, how you detect a definition change that does not change the
   schema, and how you would answer an auditor who asks "which transactions trained the model that declined this
   customer on 3 March?". Name one thing you would deliberately *not* keep forever and why.

## Takeaways

1. A name or a date is not a version; a content hash is. Renaming keeps the id, one changed cell changes it, and so
   does a change of line endings, so fix the byte format when writing.
2. Freeze the train/validation/test split once and snapshot it; a fresh random split put about 60% training rows in
   the "test" set and inflated accuracy from 0.848 to 0.935.
3. DVC puts a small pointer file (hash and size) in git and the bytes in a remote; `git checkout` plus `dvc checkout`
   restores the exact data of any commit.
4. A registry turns runs into numbered model versions; an alias such as `champion` is the deployment switch, so
   promotion and rollback are alias moves, not code changes.
5. Lineage (version → run → commit → data id → splits and label definition) lets you rebuild a model; the lab
   restored the snapshot, retrained and got the identical validation AUC.

**What builds on this:** [J1.3](j1_3_lora_qlora.md) and P9 (adapters registered with their data snapshot id; the
eval set frozen at M0); [J2.3](j2_3_ci_for_ml.md) (a CI gate that loads `@champion` and compares a candidate against
it); [J2.4](j2_4_deployment.md) (canary and rollback by alias); [J2.5](j2_5_documentation_governance.md) (datasheets and
retention).
