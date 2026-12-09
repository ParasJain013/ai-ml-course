# %% [markdown]
# # J1.2 Data and model versioning — answer to exercise 2
# Run: uv run python labs/J/j1_2_data_model_versioning.py              (first: it writes the store and the registry)
#      uv run python answers/lessons/J/j1_2_data_model_versioning_ex2.py  (CPU, ~15 s)

# %%
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow  # noqa: E402

logging.getLogger("mlflow").setLevel(logging.ERROR)
T0 = time.perf_counter()


def repo_root() -> Path:
    here = Path(globals().get("__file__", Path.cwd())).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("Run from inside the ai-ml-course folder.")


ROOT = repo_root()
STORE = ROOT / "data" / "j1_2" / "store"
WORK = ROOT / "data" / "j1_2" / "work"
DB = ROOT / "outputs" / "j1_2" / "mlflow.db"
if not (STORE.exists() and DB.exists()):
    sys.exit("Run labs/J/j1_2_data_model_versioning.py first: it writes the snapshot store and the registry.")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot_id(folder: Path) -> str:
    """The lab's id formula: sha256 of the sorted file hashes, 12 characters."""
    hashes = sorted(file_sha256(p) for p in folder.glob("*.csv"))
    return hashlib.sha256("\n".join(hashes).encode()).hexdigest()[:12]


def manifest(content_id: str) -> dict[str, Any]:
    return json.loads((STORE / "snapshots" / f"{content_id}.json").read_text(encoding="utf-8"))


# %%
# (a) diff two snapshots by file name.
def diff(id_a: str, id_b: str) -> list[tuple[str, str]]:
    """Compare two manifests file by file. -> [(file name, status)] and a printed report."""
    a, b = manifest(id_a)["files"], manifest(id_b)["files"]
    report = []
    for name in sorted(set(a) | set(b)):
        if name not in b:
            status = "removed"
        elif name not in a:
            status = "added"
        elif a[name]["sha256"] == b[name]["sha256"]:
            status = "unchanged"
        else:
            status = "changed"
        detail = ""
        if status == "changed":
            drows = b[name]["rows"] - a[name]["rows"]
            schema = {c: (a[name]["schema"].get(c), b[name]["schema"].get(c))
                      for c in set(a[name]["schema"]) | set(b[name]["schema"])
                      if a[name]["schema"].get(c) != b[name]["schema"].get(c)}
            detail = f" rows {drows:+d}, schema changes {schema or 'none'}"
        print(f"  {name:10s} {status}{detail}")
        report.append((name, status))
    return report


v1, edited, crlf = snapshot_id(WORK / "v1"), snapshot_id(WORK / "edited"), snapshot_id(WORK / "crlf")
print(f"(a) diff {v1} -> {edited}:")
result = diff(v1, edited)
assert dict(result)["train.csv"] == "changed" and dict(result)["val.csv"] == "unchanged"


# %%
# (b) a canonical hash of a table's contents, independent of byte format and column order.
def canonical_hash(df: pd.DataFrame) -> str:
    """Hash a table's contents: columns sorted by name, one fixed CSV format. -> 12 hex characters."""
    canon = df[sorted(df.columns)].to_csv(index=False, lineterminator="\n", float_format="%.10g")
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:12]


hashes = {k: canonical_hash(pd.read_csv(WORK / k / "train.csv")) for k in ("v1", "crlf", "edited")}
byte_hashes = {k: file_sha256(WORK / k / "train.csv")[:12] for k in ("v1", "crlf", "edited")}
print(f"(b) byte hashes      {byte_hashes}")
print(f"    canonical hashes {hashes}")
shuffled_cols = pd.read_csv(WORK / "v1" / "train.csv").iloc[:, ::-1]
print(f"    v1 with its columns reversed: canonical {canonical_hash(shuffled_cols)}")
assert hashes["v1"] == hashes["crlf"] != hashes["edited"]
assert canonical_hash(shuffled_cols) == hashes["v1"]
print("    v1 == crlf != edited, and column order does not matter: OK")

# %%
# (c) promote and rollback with a 'previous' alias and a reason tag.
mlflow.set_tracking_uri(f"sqlite:///{DB.as_posix()}")
client = mlflow.MlflowClient()
NAME = "adult-income"


def alias_version(name: str, alias: str) -> str | None:
    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except mlflow.exceptions.MlflowException:
        return None


def promote(name: str, version: str, reason: str) -> None:
    """Point champion at version; keep the old champion as 'previous'; record why and when on the new version."""
    old = alias_version(name, "champion")
    if old == version:
        print(f"    v{version} is already champion")
        return
    if old is not None:
        client.set_registered_model_alias(name, "previous", old)
    client.set_registered_model_alias(name, "champion", version)
    client.set_model_version_tag(name, version, "promoted_reason", reason)
    client.set_model_version_tag(name, version, "promoted_at", datetime.now(timezone.utc).isoformat())
    print(f"    promote: champion v{old} -> v{version} ({reason})")


def rollback(name: str) -> None:
    """Move champion back to 'previous' and swap the two, so a second rollback undoes the first."""
    prev, cur = alias_version(name, "previous"), alias_version(name, "champion")
    if prev is None:
        raise RuntimeError("no previous champion to roll back to")
    client.set_registered_model_alias(name, "champion", prev)
    client.set_registered_model_alias(name, "previous", cur)
    print(f"    rollback: champion v{cur} -> v{prev}")


print("(c)")
promote(NAME, "4", "tuned config from J1.1, CV AUC 0.9161")
print(f"    champion v{alias_version(NAME, 'champion')}, previous v{alias_version(NAME, 'previous')}, reason tag "
      f"{client.get_model_version(NAME, '4').tags['promoted_reason']!r}")
rollback(NAME)
print(f"    champion v{alias_version(NAME, 'champion')}, previous v{alias_version(NAME, 'previous')}")
assert alias_version(NAME, "champion") == "3"
client.delete_registered_model_alias(NAME, "previous")  # leave the lab's registry as the lab left it
print(f"~ elapsed: {time.perf_counter() - T0:.1f} s")
