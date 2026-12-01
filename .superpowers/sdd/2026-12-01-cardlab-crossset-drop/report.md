# Report — `cardlab dataset --drop-cross-set-duplicates`

Worktree: `/Users/tyler_rlwajnb/Desktop/Projects/ML_DataScraper/wt-sdd-crossset-drop` (branch `sdd/crossset-drop`,
HEAD before the work `26f8b4e`). All commands `cd`'d into the worktree and confirmed with `pwd`.
No `.env` touched, `docs/superpowers/STEERING.md` untouched, no `../data` read/written, no live `cardlab` command,
no subagents, no existing test edited.

## 1. RED — new test file written first

`tests/cardlab/test_dataset_cross_set_drop.py` written before any source change, then:

```
$ PYTHONPATH="$PWD" .venv/bin/python -m pytest -q tests/cardlab/test_dataset_cross_set_drop.py
tests/cardlab/test_dataset_cross_set_drop.py:73: TypeError
E       TypeError: run() got an unexpected keyword argument 'drop_cross_set_duplicates'
=========================== short test summary info ============================
FAILED tests/cardlab/test_dataset_cross_set_drop.py::test_shared_group_flag_drops_only_the_train_only_side
FAILED tests/cardlab/test_dataset_cross_set_drop.py::test_shared_sha256_still_raises_with_the_flag_on
FAILED tests/cardlab/test_dataset_cross_set_drop.py::test_train_only_row_carrying_a_fold_still_raises_with_the_flag_on
FAILED tests/cardlab/test_dataset_cross_set_drop.py::test_no_leaks_flag_on_matches_flag_off
4 failed, 1 passed in 0.61s
```

Per test:

| Test | RED evidence |
| --- | --- |
| 1 `test_shared_group_flag_drops_only_the_train_only_side` | `TypeError: run() got an unexpected keyword argument 'drop_cross_set_duplicates'` |
| 2 `test_shared_sha256_still_raises_with_the_flag_on` | same `TypeError` (flag not accepted yet) |
| 3 `test_train_only_row_carrying_a_fold_still_raises_with_the_flag_on` | same `TypeError` (flag not accepted yet) |
| 4 `test_shared_group_still_raises_by_default` | **passed on RED** by design: it is the unchanged-behaviour control — today's `run` already raises on the shared group and prints no `dropped` line |
| 5 `test_no_leaks_flag_on_matches_flag_off` | same `TypeError` (flag not accepted yet) |

## 2. Final diff of the two source files

```
$ git diff
diff --git a/cardlab/cli.py b/cardlab/cli.py
index 5e38327..94f31ac 100644
--- a/cardlab/cli.py
+++ b/cardlab/cli.py
@@ -690,10 +690,16 @@ def ssl_gate(
 
 
 @app.command()
-def dataset() -> None:
+def dataset(
+    drop_cross_set_duplicates: bool = typer.Option(
+        False,
+        "--drop-cross-set-duplicates",
+        help="drop the train-only photos of a physical group that also holds a test photo",
+    ),
+) -> None:
     """Stage 6: physical groups, by_card split, labels and the training manifest."""
     settings: Settings = get_settings()
-    out = dataset_run(settings)
+    out = dataset_run(settings, drop_cross_set_duplicates=drop_cross_set_duplicates)
     manifest = pd.read_parquet(out["manifest"])
     labels = pd.read_parquet(out["labels"])
     by_card = json.loads(out["splits"].read_text())["by_card"]
diff --git a/cardlab/dataset.py b/cardlab/dataset.py
index faedd81..68c40c3 100644
--- a/cardlab/dataset.py
+++ b/cardlab/dataset.py
@@ -466,12 +466,17 @@ def _multi_card_groups(measured: pd.DataFrame, groups: pd.Series) -> list[tuple[
     return out
 
 
-def run(settings: Settings) -> dict[str, Path]:
+def run(settings: Settings, drop_cross_set_duplicates: bool = False) -> dict[str, Path]:
     """Build the dataset from `measured.parquet` and `scores.parquet`.
 
     Physical groups, a five-fold `by_card` split, the label records and the (photo, tile)
     manifest are written under `dataset/`; a split that leaks raises instead of writing a
     dishonest manifest. Returns the three output paths keyed `manifest`, `labels`, `splits`.
+
+    `drop_cross_set_duplicates` opts in to excluding the `train_only` side of a physical
+    group that also holds a test photo -- the one cross-set leak exclusion can resolve
+    without touching the evaluation. Same-photo (`sha256`/`phash_cluster`) leaks and a
+    `train_only` row carrying a fold still raise: those are bugs, not duplicates.
     """
     measured = pd.read_parquet(settings.measured_path)
     scores = pd.read_parquet(settings.scores_path)
@@ -488,6 +493,16 @@ def run(settings: Settings) -> dict[str, Path]:
     if not leaks.empty:
         raise ValueError(f"dataset: split leaks across folds:\n{leaks.to_string(index=False)}")
     cross = find_cross_set_leaks(manifest, test_set_id)
+    if not cross.empty and drop_cross_set_duplicates:
+        # Only ``group`` leaks are resolvable by exclusion. A shared ``sha256``/``phash_cluster`` means the
+        # same photo and a ``train_only`` row carrying a fold is an assignment bug: both must still raise.
+        hard = cross[~cross["kind"].eq("group")]
+        if hard.empty:
+            shared = set(cross.loc[cross["kind"].eq("group"), "key"])
+            drop = manifest["train_only"].fillna(False).astype(bool) & manifest["group"].isin(shared)
+            print(f"dataset: dropped {int(drop.sum())} train-only photos sharing a group with a test photo")
+            manifest = manifest[~drop].reset_index(drop=True)
+            cross = find_cross_set_leaks(manifest, test_set_id)
     if not cross.empty:
         raise ValueError(
             "dataset: test and train-only rows share a key:\n"
```

Nothing else in `run` changed: the frozen fold map (`_folds_for_test_cards`), `build_labels`, `build_manifest`,
the manifest columns/order and the written paths are untouched, and the trimmed `manifest` is what `to_parquet`
writes. Every existing echo line in `cardlab dataset` is kept; `manifest:`/`groups: ... in the manifest` read the
written (trimmed) manifest, so they reflect the drop.

## 3. `git diff --stat`

```
 cardlab/cli.py     | 10 ++++++++--
 cardlab/dataset.py | 17 ++++++++++++++++-
 2 files changed, 24 insertions(+), 3 deletions(-)
```

## 4. Focused suite (mandatory invocation)

```
$ PYTHONPATH="$PWD" .venv/bin/python -m pytest -q tests/cardlab/test_dataset_cross_set_drop.py tests/cardlab/test_dataset_neural.py
.............                                                            [100%]
13 passed in 13.77s
```

## 5. Full suite (mandatory invocation)

```
$ PYTHONPATH="$PWD" .venv/bin/python -m pytest -q
........................................................................ [ 11%]
........................................................................ [ 23%]
........................................................................ [ 34%]
........................................................................ [ 46%]
........................................................................ [ 58%]
........................................................................ [ 69%]
........................................................................ [ 81%]
........................................................................ [ 93%]
..........................................                               [100%]
618 passed in 511.96s (0:08:31)
```

## 6. Notes / concerns

- Test 3 (`train_only` row carrying a fold) cannot be produced by the real `build_manifest`, which forces
  `fold = <NA>` on every `train_only` row. The test therefore monkeypatches `cardlab.dataset.build_manifest`
  with a wrapper that calls the real one and sets a fold on one `train_only` row; `run` and
  `find_cross_set_leaks` are the real functions, so the "hard leak still raises with the flag on" path is real.
- The `dataset: dropped N ...` line is printed only on the opt-in path (verified by test 4 asserting no such
  line on the default, raising path).
- Behaviour for calls without the flag is byte-identical to `26f8b4e` (test 5 asserts frame equality with the
  flag-off run; the whole pre-existing suite is green).
