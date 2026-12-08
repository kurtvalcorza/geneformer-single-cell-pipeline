# Release verification

`tutorials/geneformer_single_cell_colab.ipynb` (`E2E`, **standalone** carrier) is a **release candidate** until the exact
notebook revision has executed top-to-bottom in a clean supported runtime. Unit tests, JSON validation, code-cell
compilation, the generator parity checks and `tools/validate_release_assets.py` are necessary checks but are **not**
runtime evidence under DIMER Notebook Specification 2.2 (REL8). This file is the durable release-gate record.

## Automatic coverage (static, every pull request)

CI runs `tools/validate_release_assets.py`, which checks:

- notebook JSON parses; every code cell compiles as plain Python (no `%`/`!` magics); no persisted outputs or
  execution counts; no unresolved placeholder markers; every code cell is preceded by an explanatory markdown cell;
- exactly one tutorial notebook, named in `tutorials/README.md` with its `E2E` profile, the notebook-spec version
  and the standalone carrier; `metadata.dimer` declares that profile, spec `2.2`, a §3.3 pedagogical mode,
  `standalone: true` and `generated_from` (repository, revision, `modules_sha256_concat` plus each module's own
  SHA-256 in `per_module_sha256`, generator);
- the standalone carrier (ST1–ST8, PAR1–PAR4): no clone, repository install or repository import on the primary
  path; one cell per carried module (`pipeline.py`, `samples.py`, `metrics.py`), each equal to its source after the
  generator's documented rewrites; the inline `MANIFEST` equal to the committed snapshot manifest and the inline
  `PINS` equal to the `pyproject.toml` runtime pins; the notebook byte-identical (on LF) to
  `tools/build_notebook.py` output for its recorded revision; exactly two kernel cells — the isolated
  install (pinned `uv` wheel checked by size and SHA-256, managed CPython, `--require-hashes --only-binary :all:`
  over the carried lock) and the router to the isolated worker, whose `google.colab` stubs carry a module spec —
  and seven cells titled `Infrastructure` and collapsed; `NOTEBOOK_SOURCE` recorded in exports; the guided-layer
  markers and the absence of the removed text (review GF-M1, GF-M2, GF-m1..m4);
- `MODEL_ID`/`MODEL_REVISION` bound only in the carried module cell (and repeated in the inline manifest, which the
  notebook asserts against the module before fetching), the revision a 40-hex immutable commit, and the same
  identity string in `README.md`, `MODEL_CARD.md` and `docs/WEIGHTS.md` with no stray revisions;
- the profile-specific public-API calls (`stage_missing_files`, `verify_snapshot`,
  `GeneformerPipeline.from_pretrained(weights_dir=...)`, `validate_dataset`, `split_dataset`, `validate_splits`,
  `pipe.reset_adaptation`, `write_dataset_csv`,
  `pipe.embed`, `majority_baseline`, `library_size_baseline`, `pipe.adapt` with its explicit hyperparameters,
  `pipe.evaluate` on both the validation and the test split, `validate_inputs`, `pipe.classify`,
  `pipe.save_artifact`, `GeneformerPipeline.from_artifact` and the reload-parity assertion), the six expected `outputs/`
  paths, the learner-facing statements (scores are not calibrated probabilities, validation is monitoring only,
  embeddings are representations, the excluded capabilities, homology-aware splitting) and the gated-off BYOD
  default; forbidden patterns (credential-in-URL, any `git clone` / `github.com` / repository import on the primary
  path, a mutable `revision='main'`, direct `transformers` / `huggingface_hub` / `safetensors` / `RestrictedUnpickler` use **outside the
  carried module cells**, `trust_remote_code=True`, `pickle.load`, `torch.load(` without `weights_only=True`,
  `extractall(`);
- `STATUS.md`, `README.md` and `tutorials/README.md` agree on one release-status token and no document makes an
  unsupported release-grade, production-readiness or benchmark claim;
- `MODEL_CARD.md` front matter (`model_card_spec: "1.1"`), single H1, the 19 required headings in order, and the
  immutable provenance section.

CI also runs `ruff check src tests tools`, `tools/build_notebook.py --check`, and the offline unit suite
(`tests/test_pipeline.py`, `tests/test_adaptation.py`, `tests/test_role_helpers.py`,
`tests/test_import_boundary.py`, `tests/test_notebook_parity.py`,
`tests/test_geneformer_single_cell_colab_review_fixes.py`; injected backends and temporary manifests, no
weights). These are source/provenance and unit checks. They are **not** execution evidence.

## Executor paths

| Path | Runtime | Role |
|---|---|---|
| Google Colab (supported user path) | Colab CPU or GPU runtime (Linux x86_64; CUDA used automatically when present) | The runtime the tutorial is written for; a clean top-to-bottom run here is promotion evidence |
| Kaggle CLI kernel or equivalent fresh container | Fresh Linux x86_64 CPU or GPU container; the committed notebook executed verbatim with **no repository checkout** (the notebook is standalone), its first cell building the isolated environment | Reproducible clean-room executor of the same class; promotion evidence |
| Local harness (pre-flight only) | Workstation, sequential cell executor with `DIMER_NOTEBOOK_CI_PREINSTALLED=1` (the isolated environment is skipped), a `google.colab` shim and pre-installed pins | Builder pre-flight to catch defects before spending cloud runs; **not** a supported runtime and **not** promotion evidence |

## Supported release verification procedure

Before changing the registry status from `Candidate` to `Release-grade`:

1. resolve the exact PR/commit head under review and confirm static CI is green;
2. open that exact notebook revision in a new CPU or CUDA runtime (Colab, or a fresh-container executor above) with
   **no repository checkout**, an empty Hugging Face cache, and no pre-staged files under the working-directory
   snapshot `weights/geneformer-v2-104m/` (the standalone path writes the manifest itself and stages every listed
   file, so the directory may not be seeded);
3. choose **Run all once** without editing implementation cells (form parameters at their defaults:
   `USE_BYOD = False`, `BYOD_PATH = ''`, `VAL_FRACTION = 0.2`, `TEST_FRACTION = 0.25`, `SEED = 42`, `EPOCHS = 4`,
   `LEARNING_RATE = 2e-4`, `BATCH_SIZE = 4`, `TRAINABLE_LAYERS = 2`); the run must complete every code cell with no
   error output and **no restart** — record `restarted: false`; a run that needed a restart is not promotion
   evidence (RUN1, RUN10);
4. verify that Section 1 builds the isolated environment (it prints the isolated Python 3.12.12 and the number of
   locked packages), that the runtime cell reports `NOTEBOOK_SOURCE.repository_revision` equal to the revision
   recorded in `metadata.dimer.generated_from`, and that the imported core package versions equal the inline `PINS`
   (= `pyproject.toml`): `torch==2.14.0`, `torchvision==0.29.0`, `torchaudio==2.11.0`, `transformers==5.20.2`,
   `huggingface-hub==1.32.0`, `safetensors==0.8.0`, `numpy==2.5.3`;
5. verify every default-path stage completes:
   - the isolated environment built from the carried hash-locked lock with no GitHub access, and every later cell
     routed to it;
   - the three carried module cells execute (defining `GeneformerPipeline`, `verify_snapshot`, `stage_missing_files`,
     `load_gene_vocabulary`, `RestrictedUnpickler`, `rank_value_encode`, `validate_inputs`,
     `validate_dataset`, `split_dataset`, `generate_sample_dataset`, `write_dataset_csv`,
     `classification_metrics`, `majority_baseline`, `library_size_baseline`) with no import of the repository package;
   - the inline manifest asserted against the module's constants, then `stage_missing_files(..., allow_download=True)`
     reporting the 6 entries fetched from `ctheodoris/Geneformer` at the immutable revision, and
     `verify_snapshot` reporting 6 verified files before the model loads;
   - the three gene dictionaries loaded through the restricted unpickler (20,275 tokens, 42,005 corpus
     medians, 63,675 symbol mappings) and the dataset manifest printed with 64 cells, classes
     `['programme-A', 'programme-B']`, 32/32 class counts, the ceilings and the digest, and the
     splits 36 / 12 / 16, each holding both classes;
   - one rank-value encoding read cell by cell, with the ranked heads of the two classes differing;
   - `pipe.embed` reporting 768-dimensional vectors and writing `outputs/geneformer_single_cell_embeddings.csv`;
   - both baselines reported on the test split (majority accuracy 0.5 on the balanced split; the library-size
     baseline near chance, because every cell carries the same library size);
   - `pipe.adapt` reporting the trainable/total parameter counts and a four-epoch history with per-epoch validation
     metrics;
   - `pipe.evaluate` reporting validation and test accuracy, macro-F1, AUROC and per-class rows, and writing
     `outputs/geneformer_single_cell_evaluation_report.json` with both baselines and the delta against the majority baseline;
   - `validate_inputs` accepting the six new cells and `pipe.classify` writing
     `outputs/geneformer_single_cell_predictions.csv` with per-class scores;
   - `pipe.save_artifact` writing `outputs/geneformer_single_cell_adapter/{adapter.safetensors,manifest.json}`, and
     `GeneformerPipeline.from_artifact` reloading it with identical labels and a maximum absolute score difference below
     `1e-5` (the cell asserts both);
   - `outputs/geneformer_single_cell_result.json` written with `NOTEBOOK_SOURCE`, the model identity, revision and licence,
     the dataset manifest, the evaluation report, the predictions, the artifact manifest and the runtime versions;
6. verify the exports exist and the interpretation section matches the observed path;
   then, in the same runtime, the **BYOD gate (REL12)**: set `USE_BYOD = True` with a representative labelled file
   (for example a genes-as-columns CSV of real human cells, at least 8 records and 3 per class) and **Run after**
   from Section 4 — it must pass through adaptation, evaluation, export and reload with the BYOD data source in the
   adapter metadata — and record one refused input (for example an `.h5ad` file or an empty upload) with its
   one-line message;
7. record the notebook Git blob id, commit, runtime (platform, Python, PyTorch, Transformers, device), the model
   identifier and immutable revision, whether the model cache and the weights directory were clean, outcome,
   produced outputs, the observed metrics (as observations, not a benchmark) and any warning or applicable `SHOULD`
   deviation in the tables below;
8. record no access tokens or other secrets.

A known-failing default path in the supported runtime blocks release (REL11).

## Manual clean-runtime evidence

| Notebook | Commit / notebook blob | Date (UTC) | Executor | Outcome |
|---|---|---|---|---|
| `geneformer_single_cell_colab.ipynb` | `366fc71` / `792c87c11c03` | 2026-09-18 | Kaggle batch kernel `dimer-nb2-geneformer-single-cell` v1 (Python 3.12.13, Tesla T4, empty Hugging Face cache, no repository checkout) | **Passed only after a manual restart** — not a one-pass Run all, not promotion evidence. 14/14 code cells after a fresh-process restart following the in-kernel dependency install (review GF-M1) |
| `geneformer_single_cell_colab.ipynb` | `ae8acce` / `792c87c11c03` | 2026-09-18 | Local pre-flight harness (Windows, CPython 3.12, CPU, `google.colab` shim, pins pre-installed) | PASS — pre-flight only, **not** promotion evidence |

## Recorded executions

Notebook identity is the Git blob id of `tutorials/geneformer_single_cell_colab.ipynb` (verify with
`git rev-parse <commit>:tutorials/geneformer_single_cell_colab.ipynb`). Wall times are the sum of per-cell times reported by
the executor and include the model download where it occurred; they are measurements for the stated runtime, not
general estimates.

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-12-08 00:22 | `11ea9d0` / `ab836f1b` (branch `deps/transformers-5.20.2`, unpushed; transformers 5.20.2 / huggingface-hub 1.32.0 lock) | Colab CLI 0.8.0 sequential execution, fresh Colab Tesla T4; the suite was fed the committed bytes from `git cat-file` and its Git-blob check passed | default settings, no overrides; no DAT20 refusal run of this blob | 145.5 s | **One pass, no restart, 0 errors**; 17/17 code cells; every printed metric equals the 2026-11-02 run of `f2839d6e`; [retained evidence](execution-evidence/2026-12-08-colab-t4/) |
| 2026-11-02 20:29 | `315cf0a` / `f2839d6e` | Colab CLI sequential execution, fresh Colab Tesla T4 | default settings, no overrides | 105.0 s | **One pass, no restart, 0 errors**; 17/17 code cells; [retained evidence](execution-evidence/2026-11-02-colab-t4/) |
| 2026-11-02 20:32 | `315cf0a` / `f2839d6e` | Colab CLI sequential execution, fresh Colab Tesla T4 | scripted DAT20 refusal: `USE_BYOD` `False` → `True` and `BYOD_PATH` `''` → `'/content/sample_data/california_housing_test.csv'` | 104.7 s | **Refused as designed**: 8/8 code cells of the cut copy, one `Refused:` line, no traceback, earlier cells clean; [retained evidence](execution-evidence/2026-11-02-colab-t4/) |
| 2026-10-29 | `f2531c1b29dca0bf0f83f13875e3f4fa73dd929d` (PR #9 head) / `geneformer_single_cell_colab.ipynb` blob `bddfc5db66af717b33e55f1d995e9b537dd457d9` (the current blob on 2026-10-29; history, REL14) | Google Colab CLI sequential execution (`colab exec -f`), fresh Colab Tesla T4 (session `suite-geneformer-f2531c1-2cf2`): every code cell run in order in one kernel; not a browser `Run all`, and the CLI records no execution counts, so order is evidenced by `exec.log` (cells 1–17 in order); kernel Python 3.13.16, isolated CPython 3.12.12 (47 locked packages, 49 s); the committed blob fetched at the 40-character SHA and Git-blob verified, input unchanged | Default path only, form fields at their defaults, no overrides | 113.8 s | **PASSED** — one pass, no restart, 0 errors; 17/17 code cells; VM released (`stop_verified`); the executed notebook's SHA-256 equals `run_summary.json` `executed_sha256`. 6 of 6 snapshot files (421,180,349 bytes) verified, `cuda:0`; synthetic median-matched dataset 64 cells, splits 36 / 12 / 16; 768-d embeddings, mean cosine within class 0.9961 vs between 0.9948; baselines majority-class accuracy 0.5 / macro-F1 0.3333, library-size threshold 0.5 / 0.4921 (AUROC 0.4922); fine-tuning of the head, pooler and last 2 encoder layers (14,767,874 of 104,366,594 parameters), 4 epochs, `val_accuracy` 0.5 → 1.0 from epoch 3; validation and test accuracy / macro-F1 / AUROC 1.0 (test n = 16), `delta_vs_majority` accuracy 0.5, macro-F1 0.6667; 6 of 6 freshly generated cells matched; `reload_parity` `PASS`, `max_abs_score_diff` 0.0. Evidence `docs/execution-evidence/2026-10-29-colab-t4/`: SHA-256 captured → committed: `geneformer_single_cell_colab_f2531c1_colab-cli-t4_default.ipynb` `1d13c6088386989bbac34c7fa52143877c6c453fcc8a105bee66d30a58c8a159` → unchanged (no local path); `geneformer_single_cell_colab_f2531c1_colab-cli-t4_default_exec.log` `2f67a097fc696f952c794b8aa44cc443b03598d8280311cb84c896e6fb8040a4` → `152bbba3e266af9aae2ffd8ad6fabd3409e9eba58bb0741be397322287fbdce1` (2 local-path replacements); `geneformer_single_cell_colab_f2531c1_colab-cli-t4_default_run_summary.json` `0e94bb6214b1222f3812a149c42215aed70b9f67ad360366abfc03c6c1292266` → unchanged (no local path). Not exercised: an accepted BYOD input, optional switches off their defaults, and the form widgets |
| 2026-10-29 | same | same, fresh VM (session `suite-geneformer-f2531c1-2cf2`) | Scripted DAT20 refusal: `USE_BYOD = True`; `BYOD_PATH = '/content/sample_data/california_housing_test.csv'` (set by `--set` on a copy; the run copy differs from the blob in exactly those 2 source lines), and the run copy cut right after the refusing cell `geneformer_single_cell-17`, dropping 19 cells (9 code cells), which reproduces `Run all` stopping at the first error | 88.2 s | **PASSED (refused as designed)** — 8/8 code cells of the cut copy. The 7 earlier code cells completed without an error; the refusing cell printed exactly one `Refused:` line, with no traceback: `Refused: california_housing_test.csv: ValueError: CSV must start with an 'id' column, end with a 'label' column, and carry one gene per column in between; got header ['longitude', 'latitude', 'housing_median_age']...['median_house_value']; fix the file, then run this cell and every cell after it again (the earlier results of this session and their outputs/ files were removed).`. The suite recorded the halting error as `IsolatedCellRefusal`. `verdict` `PASS`, input unchanged, VM released. Cut copy `run_copy.ipynb` SHA-256 `9655962ddcde002307481ee88d66bea84b9f5ceaf6604b4dcc9bb783c5cd4199` (Git blob `0db5f818`), equal to the summary's `run_copy_sha256`. This run says nothing about the 19 cut cells, which did not run in it. Evidence `docs/execution-evidence/2026-10-29-colab-t4/`: SHA-256 captured → committed: `geneformer_single_cell_colab_f2531c1_colab-cli-t4_refusal.ipynb` `f67beb671166500120eea8d1585d1e593c1123b78df4bc248088d79d3b12adb7` → unchanged (no local path); `geneformer_single_cell_colab_f2531c1_colab-cli-t4_refusal_exec.log` `9c80a86a828701249a3c313c039b4d7eab329dbf276a59963ac526a3bfbf3256` → `66ed752ff80b048f661f5af822f1c0a62c5423d585e3873acc6b790433c23fc7` (2 local-path replacements); `geneformer_single_cell_colab_f2531c1_colab-cli-t4_refusal_run_summary.json` `d8c16cb60e8da5eed56e140ac26e2235704f8966816e665211d17b98155348f8` → unchanged (no local path); `geneformer_single_cell_colab_f2531c1_colab-cli-t4_refusal_run_copy.ipynb` `9655962ddcde002307481ee88d66bea84b9f5ceaf6604b4dcc9bb783c5cd4199` → unchanged (no local path) |
| 2026-09-18 | `366fc71` / `792c87c11c03` | Kaggle batch kernel `dimer-nb2-geneformer-single-cell` v1 (Python 3.12.13, Tesla T4, clean cache) | Default sample path (download and verify the model snapshot → validate → tokenize → split → embed → baselines → adapt → evaluate → classify → export → reload) | 279.4 s | **Passed only after a manual restart** — not a one-pass Run all, not promotion evidence. 14/14 code cells after one fresh-process restart following the in-kernel install; test accuracy/macro-F1/AUROC 1.0 (n=16) against majority and library-size accuracy 0.5; reload parity 0.0. |
| 2026-09-18 | `ae8acce` / `792c87c11c03` | Local pre-flight harness (Windows, CPython 3.12, CPU float32) | Default sample path (validate → split → embed → baselines → adapt → evaluate → classify → export → reload) | 150.1 s | **PASSED** — pre-flight; hosted clean-runtime run still required |
| 2026-10-04 | review-fix branch (revised notebook, before commit) | Local pre-flight harness (Windows, CPython 3.12, CPU float32, torch 2.14.0+cpu, transformers 4.57.6, `DIMER_NOTEBOOK_CI_PREINSTALLED=1`, snapshot pre-staged, `CUDA_VISIBLE_DEVICES=-1`) | Default path (15/15 learner cells: split 36/12/16, majority 0.5 and library-size 0.5 / AUROC 0.4922, 14,767,874 of 104,366,594 trained, validation accuracy 0.5, 0.5, 1.0, 1.0, test 1.0/1.0/1.0, 6/6 new cells at ~0.998, 36 tensors, parity 0.0, 7 files); Section 13 activity (`EPOCHS = 2`, Run after from Section 8: test accuracy 0.5 with AUROC 1.0, every export `epochs: 2`); BYOD at the stated minimum via `BYOD_PATH` (8-record CSV, splits 4/2/2, through export and reload, sample template unchanged); refusals: `.h5ad`, cancelled upload and a non-Colab runtime with no `BYOD_PATH` with one-line messages, and after a refusal evaluation refuses (no head) | 149.3 s (all journeys; default learner cells 90.8 s) | **PASSED** — pre-flight only, **not** promotion evidence; the isolated-environment install path (Linux) was not exercised |
| 2026-10-04 | `35126b3` / `f3849c55ba63` | Colab CLI 0.7.4 sequential execution, fresh Colab VM, Tesla T4 (kernel Python 3.13.15; isolated Python 3.12.12, torch 2.14.0+cu130, transformers 4.57.6, safetensors 0.8.0, `cuda: True`; empty Hugging Face cache, no repository checkout) — not a browser Run all | Default settings only (download and verify the 6-file model snapshot → validate → tokenize → split → embed → baselines → adapt → evaluate → classify → export → reload) | 113.6 s (session wall time, including the 53 s environment build) | **PASSED — one pass, no restart, 0 errors.** 17/17 code cells in order (see the record below) |

### 2026-10-04 Colab CLI T4 run of `35126b3` (blob `f3849c55ba63`)

- **Executor:** Google Colab CLI 0.7.4 (`colab exec -f`) on a fresh Colab VM with a Tesla T4. The CLI executes every
  code cell in order in one kernel; it is **not** a browser Run all, it records no execution counts (order is taken
  from the `Executing cell k/17` lines in the log), and it renders no forms.
- **Source identity:** the notebook was fetched from `raw.githubusercontent.com` at the full commit
  `35126b320e19afcc95bf84113116da0989574ae6`; its Git blob `f3849c55ba63409a520cc08284ed05905c93f713` was checked
  before the VM was allocated, and the executed notebook's 17 code-cell sources equal the committed ones.
- **Outcome:** 17/17 code cells, one pass, **no restart**, 0 error outputs, no output asks for a restart. Cells 4–6
  (the carried `metrics`, `pipeline` and `samples` modules) print nothing by design.
- **Runtime (cells 1–3):** isolated environment `/content/dimer_isolated_env`, Python 3.12.12, 47 locked packages,
  built in 53 s; every later cell routed to it; `NOTEBOOK_SOURCE.repository_revision` `958ce30` equals
  `metadata.dimer.generated_from.revision` (generator `build_notebook.py/2.1`).
- **Model (cell 7):** `ctheodoris/Geneformer` at `1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5` (Apache-2.0), 6 files
  (421,180,349 bytes) fetched and 6 verified; device `cuda:0`.
- **Observed metrics** (observations, not a benchmark; all equal to the worked answers quoted from the local CPU
  check): 64 cells, 32/32, splits 36/12/16, 348 detected and encoded genes per cell; embedding cosine within 0.9961 /
  between 0.9948; test baselines majority 0.5 (macro-F1 0.3333), library-size threshold 0.5 (macro-F1 0.4921, AUROC
  0.4922); 14,767,874 of 104,366,594 parameters trained, validation accuracy 0.5 → 0.5 → 1.0 → 1.0; test accuracy,
  macro-F1 and AUROC 1.0 (n = 16); 6/6 new cells correct (scores 0.9982–0.9986); adapter 36 tensors (59,075,552
  bytes), reload parity PASS, maximum score difference 0.0; seven files under `outputs/`.
- **Evidence files** (`docs/execution-evidence/2026-10-04/`, byte-exact copies):
  - `geneformer_single_cell_colab_35126b3_colab-cli-t4.ipynb` — SHA-256 `18a8bea925604a7f364d397d9ae4e010ff9bf6a6012d855261b54d1d17c34815`
  - `geneformer_single_cell_colab_35126b3_colab-cli-t4_exec.log` — SHA-256 `e5ce9892936a13cea1bc40eaffb1922cb48b385a14f1742933daaae1a68650fe`
  - `geneformer_single_cell_colab_35126b3_colab-cli-t4_run_summary.json` — SHA-256 `7fd2cf9d0749320af94122815e460d55f6e22748d3cb43095ca70c210fae4ec3`
- **Not exercised:** a browser Run all, the BYOD gate (REL12, step 6) and its refusals, and the Section 13 activity
  (`EPOCHS = 2`; its worked answer of test accuracy 0.5 with AUROC 1.0 comes from the local CPU check only).

### Hosted run of blob `ab836f1b` (2026-12-08, transformers 5.20.2)

This run executed `11ea9d0bdd4d9dc22efe37d73ab2834d809b98d8` (branch `deps/transformers-5.20.2`, unpushed; the transformers 5.20.2 / huggingface-hub 1.32.0 / safetensors 0.8.0 / tokenizers 0.23.3 lock), `tutorials/geneformer_single_cell_colab.ipynb` blob `ab836f1be84f85f4187a4b1faec3599e835cdf3d`, as a Colab CLI 0.8.0 sequential execution (`colab exec -f`) on a fresh Colab Tesla T4 VM (session `suite-geneformer-11ea9d0-2cf2`, 2026-12-08 00:22:29 UTC start) via the workspace `colab-cli-serial-test-suite`, not a browser `Run all`. The branch was unpushed, so the suite was fed the committed bytes from `git cat-file`, and its Git-blob check passed. The saved notebook has no execution counts; cell order is taken from `exec.log` (`Executing cell 1/17` … `17/17`). `run_summary.json` records the commit and notebook blob above, `verdict` `PASS`, `exec_exit_code` 0, `wall_s` 145.5, `code_cells` 17, 0 errors, `input_unchanged` true and `stop_verified` true (the VM was released); the SHA-256 of the executed notebook equals the summary's `executed_sha256`. Isolated Python 3.12.12, 60 locked packages; `torch` 2.14.0+cu130, `transformers` 5.20.2. Local paths in the exec log are redacted byte-wise to `<local-run-dir>`; the notebook and summary carried none. Default path only; no DAT20 refusal run was made on this blob.

Compared with the 2026-11-02 default run of blob `f2839d6e` (transformers 4.57.6) by `difflib` over every printed line, with timings, progress-bar states and paths normalised (61 lines then, 112 now), every metric line equals, including the epoch-4 training loss `0.043388`: 6 of 6 files verified at `1f7fbae4`, splits 36 / 12 / 16, majority-class accuracy 0.5 (macro-F1 0.3333), library-size threshold accuracy 0.5 (macro-F1 0.4921, AUROC 0.4922), validation accuracy 0.5 → 0.5 → 1.0 → 1.0, test accuracy, macro-F1 and AUROC 1.0 (n = 16), `delta_vs_majority` 0.5 / 0.6667, 6 new cells accepted, reload parity PASS with maximum score difference 0.0. The differences are: `locked_packages` 47 → 60; in the `NOTEBOOK_SOURCE` line, `repository_revision` `3f7308d` → `7628a41` and `transformers` 4.57.6 → 5.20.2 (the lock change); the adapter manifest's `adapter.safetensors` SHA-256 (`2a165a4d…` then, `c7fe911e…` now; same 59,075,552 bytes; it also differed between the 2026-10-04, 2026-10-29 and 2026-11-02 runs). New under transformers 5.20.2 / huggingface-hub 1.32.0: the Hub's unauthenticated-request warning, a `Loading weights` progress bar at each of the 4 model loads, and a `LOAD REPORT` table at each load (`BertModel`: 5 `cls.predictions.*` keys `UNEXPECTED`; `BertForSequenceClassification`: the same 5 `UNEXPECTED` plus `classifier.*` and `bert.pooler.dense.*`, 4 keys, `MISSING`), which replace 4.57.6's two-line "Some weights of BertForSequenceClassification were not initialized … You should probably TRAIN this model" notice at each of the 2 classifier loads.

| File (under `docs/execution-evidence/2026-12-08-colab-t4/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `geneformer_single_cell_colab_11ea9d0_colab-cli-t4_default.ipynb` | `9aecfc936ca2d520e7c33f98719e9e369bdb1613e35bff45a1d727bb8c068290` | `9aecfc936ca2d520e7c33f98719e9e369bdb1613e35bff45a1d727bb8c068290` (unchanged, no local path) |
| `geneformer_single_cell_colab_11ea9d0_colab-cli-t4_default_exec.log` | `81f28fd8d14ca5df91998917f19e0b9e01bf4e125beeb9e3b03ce201f4d718af` | `3d2dfc269c28343ded5318ac06467f2386bcaa626eaf0cb2e872242129ceb832` (2 local-path replacements) |
| `geneformer_single_cell_colab_11ea9d0_colab-cli-t4_default_run_summary.json` | `f68f0490587ff3420314504a8a3e1027e977b668fbad307893ff9c184a15e447` | `f68f0490587ff3420314504a8a3e1027e977b668fbad307893ff9c184a15e447` (unchanged, no local path) |

Not exercised by this run: the DAT20 refusal, an accepted BYOD input (REL12), the Section 13 activity, Colab forms and uploads, and a browser `Run all` (REL2); maintainer approval is still required.

### REL14 hosted runs of blob `f2839d6e` (2026-11-02)

These 2 runs executed main `315cf0a398b12f5fea3123a55ddc9d69bc039ee4` (`tutorials/geneformer_single_cell_colab.ipynb` blob `f2839d6ef3eed149969a9612b3efccf024a05bf0`) as Colab CLI sequential executions (`colab exec -f`) on fresh Colab Tesla T4 VMs (session `suite-geneformer-315cf0a-2cf2`), not a browser `Run all`. The Colab CLI version is not recorded in `exec.log` or `run_summary.json`. The saved notebooks have no execution counts; cell order is taken from `exec.log`. Each `run_summary.json` records the commit and notebook blob above, `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released); the SHA-256 of each executed notebook equals the summary's `executed_sha256`. Local paths in the exec logs are redacted byte-wise to `<local-run-dir>`; the notebooks and summaries carried none.

Lines printed by the default run (quoted from the executed notebook):

```text
{'verified_files': 6, 'revision': '1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5'}
{'baseline': 'majority-class', 'predicted_label': 'programme-A', 'accuracy': 0.5, 'macro_f1': 0.3333}
{'split': 'test', 'n': 16, 'accuracy': 1.0, 'macro_f1': 1.0, 'auroc': 1.0}
{'delta_vs_majority': {'accuracy': 0.5, 'macro_f1': 0.6667}, 'report': 'outputs/geneformer_single_cell_evaluation_report.json'}
{'reload_parity': 'PASS', 'labels_equal': True, 'max_abs_score_diff': 0.0, 'loaded_from': 'outputs/geneformer_single_cell_adapter'}
```

Apart from timings, run ids, process ids and the carried source revision, the printed output equals the 2026-10-29 default run of blob `bddfc5db` line for line, except the epoch-4 training loss in the sixth decimal (`0.043388` here, `0.043387` then).

**DAT20 refusal record (2026-11-02).** Overrides, set by `--set` on a copy of the blob: `USE_BYOD` `False` → `True` and `BYOD_PATH` `''` → `'/content/sample_data/california_housing_test.csv'` (the run copy differs from the blob in exactly those 2 source lines). The suite cut the run copy right after the refusing cell `geneformer_single_cell-17`, dropping 19 cells (9 of them code cells), which reproduces `Run all` stopping at the first error; the cut copy is `run_copy.ipynb`, SHA-256 `35bfac418d96ac2719796285f31660ae560728a81a9bbc65a3fbdfb45d17fc1e` (Git blob `14062518`), equal to the summary's `run_copy_sha256`. The 7 earlier code cells completed without an error. The refusing cell halted with `ename` `IsolatedCellRefusal` and printed exactly one `Refused:` line, with no traceback:

```text
Refused: california_housing_test.csv: ValueError: CSV must start with an 'id' column, end with a 'label' column, and carry one gene per column in between; got header ['longitude', 'latitude', 'housing_median_age']...['median_house_value']; fix the file, then run this cell and every cell after it again (the earlier results of this session and their outputs/ files were removed).
```

This run says nothing about the 19 cut cells, which did not run in it.

| File (under `docs/execution-evidence/2026-11-02-colab-t4/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `geneformer_single_cell_colab_315cf0a_colab-cli-t4_default.ipynb` | `84c52a4e0b8cad334bb1797df16f73708fcd8c5e0c49cbb2459206f9bb6bbe40` | `84c52a4e0b8cad334bb1797df16f73708fcd8c5e0c49cbb2459206f9bb6bbe40` (unchanged, no local path) |
| `geneformer_single_cell_colab_315cf0a_colab-cli-t4_default_exec.log` | `f679b7ed57224663bef74c33922a3dc360060bf19b77d0c2720c3893e0f080c6` | `0160f533168bd2b3fc70bb9a072b696118de2a44b72173b842affedb11557865` (2 local-path replacements) |
| `geneformer_single_cell_colab_315cf0a_colab-cli-t4_default_run_summary.json` | `f4119a0a12dabcb04bf8ac340a5203984fc10eaaa9925787bda0c91d875c6340` | `f4119a0a12dabcb04bf8ac340a5203984fc10eaaa9925787bda0c91d875c6340` (unchanged, no local path) |

| File (under `docs/execution-evidence/2026-11-02-colab-t4/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `geneformer_single_cell_colab_315cf0a_colab-cli-t4_refusal.ipynb` | `d2bd3250fb5cb2acfc4b95d3c2911ce653850983b8a84943e1d72bfa85d1f630` | `d2bd3250fb5cb2acfc4b95d3c2911ce653850983b8a84943e1d72bfa85d1f630` (unchanged, no local path) |
| `geneformer_single_cell_colab_315cf0a_colab-cli-t4_refusal_exec.log` | `9547688bc5f6e2817ddc0ee23f118a179e1b8dc50b726eb0b09db916f102a335` | `c8e97ce8326711356bd40e22eebc6ee248259b5da5fa70adace2f79a8cf0d256` (2 local-path replacements) |
| `geneformer_single_cell_colab_315cf0a_colab-cli-t4_refusal_run_summary.json` | `5a2ca5f4215f8b82d0e5577a816bc0c7e5b44057c7a7e86a93a7b2a881417737` | `5a2ca5f4215f8b82d0e5577a816bc0c7e5b44057c7a7e86a93a7b2a881417737` (unchanged, no local path) |
| `geneformer_single_cell_colab_315cf0a_colab-cli-t4_refusal_run_copy.ipynb` | `35bfac418d96ac2719796285f31660ae560728a81a9bbc65a3fbdfb45d17fc1e` | `35bfac418d96ac2719796285f31660ae560728a81a9bbc65a3fbdfb45d17fc1e` (unchanged, no local path) |

Not exercised by these runs: an accepted BYOD input (REL12), the Section 13 activity, Colab forms and uploads, and a browser `Run all` (REL2); maintainer approval is still required.

## Current status

The current blob is `ab836f1b` (branch `deps/transformers-5.20.2` at `11ea9d0`, the transformers 5.20.2 / huggingface-hub 1.32.0 lock; not yet on `main`). Its default path passed on a hosted Colab Tesla T4 on 2026-12-08 (Colab CLI 0.8.0 `colab exec -f`, not a browser `Run all`; 17/17 code cells, one pass, no restart, 0 errors, 145.5 s), and every printed metric equals the 2026-11-02 run of `f2839d6e` under transformers 4.57.6. No DAT20 refusal run was made on this blob. The hosted runs of earlier blobs, including `f2839d6e`, are history for it (REL14). The remaining gates for this blob are REL12 (the BYOD gate), REL2 (a browser `Run all`), the Section 13 activity and the maintainer's approval.

Previous blob (2026-11-02; history, REL14): the blob `f2839d6e` (the current blob on 2026-11-02, `main` at `315cf0a`, the lock-upgrade revision of PRs #10 and #11; history since the transformers 5.20.2 lock) passed on a hosted Colab T4 on 2026-11-02: its default path (17/17 code cells, one pass, no restart, 0 errors) and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_PATH='/content/sample_data/california_housing_test.csv'`: exactly one `Refused:` line at cell `geneformer_single_cell-17`, no traceback, earlier cells clean, VM released); REL14 for this blob. The remaining gates for this blob are REL12 (the BYOD gate), REL2 (a browser `Run all`), the Section 13 activity and the maintainer's approval. Blob `bddfc5db` (code commit `876206f`), which was the current blob on 2026-10-29 and is history now (REL14), shows a refused BYOD input as one `Refused: <file>: <reason>` line with no traceback, removes the earlier run's results and `outputs/` files and stops Run all at that cell, while genuine failures keep their traceback (NOTEBOOK_SPEC DAT19/DAT20); on 2026-10-29 its default path (17/17 code cells, one pass, no restart, 0 errors) and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_PATH='/content/sample_data/california_housing_test.csv'`: exactly one `Refused:` line at cell `geneformer_single_cell-17`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI sequential execution, not a browser `Run all`; see "Recorded executions" in `docs/release-verification.md`), and the hosted runs of earlier blobs, including `f3849c55ba63`, are history for it (REL14).

**History (before REL14): Candidate.** The 2026-09-18 promotion rested on a Kaggle run of blob `792c87c11c03` that completed only after a
manual restart following the in-kernel install; under NOTEBOOK_SPEC 2.2 (RUN1, RUN10) that is not a one-pass Run all,
so the Notebook Review Framework v1 review (2026-10-03, GF-M1) returned the repository to Candidate. The revised
notebook builds an isolated, hash-locked environment instead (Linux x86_64 only), and also fixes the review's
guided-layer (GF-M2), BYOD (GF-m1), provenance-label (GF-m2), activity (GF-m3) and embedding-reading (GF-m4) findings.
Its local CPU pre-flight (above) is not promotion evidence. On 2026-10-04 blob `f3849c55ba63` (commit
`35126b3`) completed one pass with no restart and 0 errors on a fresh Colab Tesla T4 under the Colab CLI (17/17 code
cells, recorded above). That run is sequential CLI execution, not a browser Run all. Status stays **Candidate**:
promotion still needs the BYOD gate of step 6 (REL12) and the maintainer's approval.
