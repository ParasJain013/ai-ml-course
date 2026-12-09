# Answer key: J1.2 Data and model versioning

Lesson: [`lessons/J/j1_2_data_model_versioning.md`](../../../lessons/J/j1_2_data_model_versioning.md)

## Exercise 1 (by hand)

**Solution:**

(a) The new 70/15/15 split has a test set of $0.15 \times 50{,}000 = 7{,}500$ rows. Each was in the *old* training
split with probability $\pi_{\text{train}} = 0.70$, so about $0.70 \times 7{,}500 = 5{,}250$ were trained on. Reported
accuracy: $0.70 \times 0.97 + 0.30 \times 0.88 = 0.679 + 0.264 = 0.943$, against an honest 0.88.

(b) The new 80/10/10 split has a test set of $0.10 \times 50{,}000 = 5{,}000$ rows. The contamination probability
still comes from the **old** split, which trained on 70% of the rows: $0.70 \times 5{,}000 = 3{,}500$ rows. Reported
accuracy is unchanged: $0.943$. The new split's proportions change how many rows are contaminated, not which share.

(c) The hashes are sorted as strings before they are joined: `0a...`, `7f...`, `c3...` (hex digits sort `0`–`9`
before `a`–`f`). Because of the sort, listing the files in any order gives the same joined string and the same id.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) 7,500 test rows and 5,250 contaminated | 2 |
| (a) 0.943 from the mixture formula | 2 |
| (b) 3,500 rows, with the contamination share taken from the old split (0.70), not the new (0.80) | 3 |
| (b) 0.943 unchanged, with the reason | 1 |
| (c) correct order and "order does not matter because of the sort" | 2 |

**Likely mistakes:**
- In (b), using 0.80 (the new split's training share) as the contamination probability. The question is which rows
  the *old model* saw.
- Mixing up the weights: $0.3 \times 0.97 + 0.7 \times 0.88$.
- Sorting `c3` before `7f` by thinking of letters as larger digits only sometimes; in string order all digits come
  before all letters.

## Exercise 2 (code)

**Solution:** [`j1_2_data_model_versioning_ex2.py`](j1_2_data_model_versioning_ex2.py). It reads the lab's snapshot
store and registry. Real output:

```text
(a) diff be2d58d6b13c -> 31740d373314:
  test.csv   unchanged
  train.csv  changed rows +0, schema changes none
  val.csv    unchanged
(b) byte hashes      {'v1': '2befa8b60fc2', 'crlf': '48cdf1c90557', 'edited': 'c5bcc691a666'}
    canonical hashes {'v1': '6f20b3a0b073', 'crlf': '6f20b3a0b073', 'edited': '17b054d1e0d8'}
    v1 with its columns reversed: canonical 6f20b3a0b073
    v1 == crlf != edited, and column order does not matter: OK
(c)
    promote: champion v3 -> v4 (tuned config from J1.1, CV AUC 0.9161)
    champion v4, previous v3, reason tag 'tuned config from J1.1, CV AUC 0.9161'
    rollback: champion v4 -> v3
    champion v3, previous v4
~ elapsed: 3.0 s
```

What a full-marks solution has:

- `diff` works on manifests, not on the files, so it runs without restoring data; it covers all four statuses and
  reports row and schema changes. The edited file has the same row count and schema, which shows the limit of a
  manifest diff: it tells you *that* a file changed, not *which cell*. A cell-level diff needs the data
  (`pandas.DataFrame.compare` on the two restored files).
- `canonical_hash` reads the table, sorts the columns, writes one fixed format (including the float format, since
  `0.1` can be written several ways) and hashes that. It costs a full read, so it is for equality checks, not for
  every file in a large store.
- `rollback` swaps `champion` and `previous`, so a second rollback undoes the first, and fails loudly when there is
  no previous version. The reason and time are tags on the promoted version, so the registry itself is the audit log.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| (a) all four statuses handled; row and schema change reported | 3 |
| (b) canonical hash equal for v1 and crlf, different for edited; column order handled | 3 |
| (c) promote keeps `previous`, tags reason and time; rollback works and refuses with no `previous` | 3 |
| Assertions that check the claims; readable code with type hints | 1 |

**Likely mistakes:**
- Hashing `df.to_csv()` without fixing `lineterminator`: on Windows the default can still differ between tools.
- Comparing MLflow version numbers as strings in one place and integers in another (`"3" != 3`); the client returns
  versions as strings in some calls and integers in others. Convert once.
- A `rollback` that sets champion to `previous` without updating `previous`, so a second rollback does nothing.
- Writing the reason only to a log file outside the registry, where nobody looks.

## Exercise 3 (think)

**Strong answer:** Snapshot the export, not the live table: each nightly export is written in a fixed byte format and
snapshotted by content hash into an object store (the DVC remote or a bucket with versioning on). A training run
freezes one snapshot (or an explicit list of them for a time window), so the training data is "snapshots
a1b2…–e5f6…", not "the table". The manifest records the export query, the source table and its schema, row counts
per day, the positive (fraud) rate per day, the label definition as the payments team documents it (with a link to
their changelog), and the export code's commit. To catch a definition change that keeps the schema: a data contract
with the payments team (a label-definition version field they bump, or at least a changelog you subscribe to), plus
automatic checks on each export: refund-labelled share, fraud rate per merchant type and other label statistics
against the last 30 days, alerting on a jump (J2.2 drift tests applied to labels). For the auditor: the declined
decision is logged with the model version that served it (the alias resolved to a version at request time); the
registry gives version → run → data snapshot ids; the manifests list the transactions (or their ids) in those
snapshots, filtered by the training window. Not kept forever: raw exports with personal data beyond the retention
period the privacy policy sets (J2.5). Keep the manifests and hashes so lineage survives, and note in the model card
that a model older than the retention window cannot be fully rebuilt.

**Weak answer:** "Use DVC on the table and commit it to git every night so we always have the history."

**Why it is weak:** DVC versions files, not a live table, so the export step and its format are missing; "commit it to
git" puts personal data in git history (which is close to impossible to remove); it has no way to notice a changed
definition with the same schema, and no answer for the auditor's question, which needs the serving log as well as
the training data.

**Rubric (10 pts):**
| Criterion | Points |
|---|---|
| Snapshots of exports by content hash, stored outside git, frozen per training run | 2 |
| Manifest contents include label definition, query and per-day statistics | 2 |
| A concrete mechanism to detect a silent definition change (contract, statistics checks) | 2 |
| The audit chain includes the serving log → version → run → snapshot | 2 |
| Retention named, with its cost to rebuildability | 2 |

## Scoring

Total 30 pts. Pass ≥ 70% (21). Topic ids to revisit for each lost criterion: leakage and frozen splits → B1.4, B1.1;
overfitting gap → B4.5; tracking tags → J1.1; drift checks on labels → J2.2; retention and documentation → J2.5.
