# SARsmith migration — explicit mapping, exclusions and gates

Staged before execution. The order requires an explicit mapping, forbids broad replacement of
scientific terms, and requires **"no unexplained old names"** — so every preserved old name below
is explained rather than left to be discovered.

## 1. Renamed

| from | to | surface |
|---|---|---|
| `covalentformer_model` | `sarsmith_model` | 50 files |
| `covalentformer_eval` | `sarsmith_eval` | 76 files |
| `CovalentFormer` | `SARsmith` | 154 files |
| `covalentformer` (other) | `sarsmith` | within the 481-file set |
| `covf` **as a whole token** | `sars` | 129 files |
| `CF_` env prefix | `SARSMITH_` | 4 live (1 is quoted order text) |
| CLI entry point | `sarsmith` | `bin/`, package metadata |

Scope: `src/`, `experiments/`, `scripts/`, `tests/`, `bin/`, `configs/`, `packaging/`, `manuscript/`,
README and package metadata. **Imports standardise on bare top-level in the same commit** — `src.`
is what makes `src` a package and creates the second class identity.

## 2. Never substituted

**`covalent` as a scientific term — 21,547 occurrences against `covalentformer`'s 3,047.** Every
replacement anchors on the compound token. Covalent chemistry, covalent inhibitors, covalent docking
and covalent anchors keep their names; the project no longer shares them.

**`covft` — 548 occurrences of a DIFFERENT token** (`n_covft`, `in_covft`, `n_covft_acr`,
`samples_covft.csv`, `m1a_v2_vs_covft`). A substring rewrite of `covf` renames these to `sarst…`,
**corrupting stored result column names.** It needs a literal exclusion and not a gate, because the
columns would be renamed **consistently on both sides of a before/after comparison**, so every
execution gate below passes while the evidence is silently altered. `covf` is replaced only where it
stands as a whole token.

## 3. `data/` is evidence and is not renamed at all

`data/covf_v93_runs/r0*/command.txt` records **the command that actually ran**. `manifest.json`,
`SPLITS.json`, `GATES.md` and `SHA256SUMS` record what was actually produced. Rewriting a brand name
inside them would falsify the record, which is the same prohibition as never deleting a corrected
number. So:

- **`data/covf_v93_panels`, `data/covf_v93_runs`, `data/covf_adapters`, baseline manifests and every
  checksum file keep their names and contents.**
- Code therefore keeps **reading** the legacy paths; only newly created artifacts take the new name.
- **A path literal naming a preserved directory is itself excluded.** `covf_v93_panels` (29 code
  refs, 24 tracked files) and `covf_v93_runs` (18 refs, 52 tracked files) stay spelled that way in
  code as well as on disk. Renaming the literal while preserving the directory is the failure this
  line exists to prevent, and it would not be caught locally: the training owner measured that
  `/mnt/bescratch/covf_v93_*` on A100-B is a **non-git snapshot**, so no commit can rename it, and
  **the next code re-sync would break every stage-2 and stage-3 launcher.** The same property that
  makes the snapshot immune to the rename makes it unable to follow one.
- **This hazard fails opposite to `covft` and that is why both need naming.** A renamed path raises
  `FileNotFoundError` on the first call; renamed columns agree with themselves forever. The loud one
  still needs an exclusion because it would fire on B rather than here.
- This is the one place old names survive on purpose, and it is why the "no unexplained old names"
  requirement is met by this section rather than by their absence.

## 4. Shims

Old import paths and the old CLI name forward for one release, as the order permits, **because
saved adapters and queued jobs reference them.** The shim exposes **the same class objects**, not
re-declarations: `sarsmith_eval.baselines.writers.StreamError is covalentformer_eval.baselines.writers.StreamError`
must be `True`, or `except` clauses across the two spellings stop catching each other. Measured
today on the current dual identity: `A is B` → **False**, `raise A` caught by `except B` → **NO**,
with 48+ `pytest.raises` on our own exception classes live in one suite. The saving grace is
direction — it yields `DID NOT RAISE`, a loud false failure, never a false pass.

## 5. Gates — execution only

**No parse check is admitted as an equality gate.** `bash -n` passed on a launcher holding orphaned
Python behind a stray heredoc terminator, before the fix and after it: a syntax check answers
whether a file is parseable, not whether an edit did what was meant, and those differ exactly when
an edit leaves debris. A 481-file substitution is nothing but that case.

Before/after, both required identical:

1. **Rendered prompts** over the E1Dev panel and the 16-query plumbing panel.
2. **Sampler sequence** at a fixed seed.
3. **Score replay** on a stored prediction stream.
4. **Prediction accounting** — scheduled = returned + failed, per method.
5. **Exception identity** across the shim, and **clean install plus execution from an extracted
   archive** — the two the order names explicitly, neither of which the four above can see.

Gate 5 exists because gates 1-4 run inside the working tree, where both import spellings resolve;
the clean-extraction case is the one that breaks when the `sys.path` setup and the import rewrite do
not ship in the same change.

**Every one of gates 1-4 must run through the entry point the launchers use — the CLI subcommand —
and never by importing the function directly.** The training owner's 2-query smoke found that arm
M0 could not emit a single token: `op_infer` had no query path at all, `load_queries` was never
called in `cli.py`, and the run reached `load_records`, which raised on the supplied panel's shape.
**Their preflight had just printed a clean bill of health, because it validated the panel with
`load_queries` — the loader the run does not use.** Their statement of it: *a preflight that
exercises a different code path than the run is not a preflight.*

That lands on this migration specifically, because **the import rewrite is a change to how modules
resolve.** A gate that renders a prompt by importing the renderer directly would exercise a
namespace the launcher never takes, pass cleanly, and leave the launcher broken — the same drifted
scope as a syntax check standing in for an edit, at the scale of 481 files. So the equality gates
invoke `sarsmith <subcommand>` exactly as `run_0*.sh` does, and a gate that cannot be expressed that
way is not counted.

## 6. Not touched

Running processes and their checkouts. `/mnt/bescratch/covf_code` is a snapshot with no `.git`, so
no commit here can reach it; the only requirement is not to re-sync code to a machine mid-run.

## 7. The shim is a finder, because the static alias's result depends on the caller's syntax

The order requires the shims to expose **the same Python class objects** and to be tested for
exception identity. The obvious implementation is `sys.modules[old] = new` plus a loop aliasing
every submodule already imported. **It is correct or incorrect depending on how the consumer writes
the import statement**, which is the finding, and it took three attempts to state correctly.

```
import staticold, staticold.late, newpkg.late        one statement        -> True
import staticold / import staticold.late as a /      separate statements  -> False
  import newpkg.late as b
from staticold.late import L   (new name NOT yet imported -- COLD)       -> False
from staticold.late import L   (new name already imported -- WARM)       -> True
```

**`from X import Y` is 128 of the 164 old-name sites in this repository, 123 of them leaf-level,
and it is the row that returns False.** The `import X.Y as Z` form appears at 3 sites. So the
failing case is not an exotic spelling: it is the dominant one, whenever the new name has not
already been imported in that process.

**And a legacy consumer is always in the cold case by definition.** A saved adapter or a queued
launcher imports old names only; nothing in it warms the new name first. **The one population a
compatibility shim exists for is the population the static alias fails.**

**Identical semantics, different result.** In the failing rows the submodule is executed a second
time under the old name and becomes a distinct module object with distinct copies of every class, so
`except covalentformer_eval...StreamError` stops catching `sarsmith_eval...StreamError` — the exact
dual-identity bug this migration removes, rebuilt by the shim meant to bridge it.

**A bridge whose correctness depends on the syntax at a call site we do not control is not a
bridge.** Saved adapters and queued launchers were written without knowing any of this, and the
failing form is the ordinary one.

`packaging/shim_template/_compat_shim.py` is a meta-path finder instead: every old name is
redirected to the new module at import time, under every form. Measured:

```
eager submodule   True      late submodule    True      cold `from old.sub import X`   True
top-level class   True      raise NEW caught by OLD      True       two-level deep      True
```

**Two corrections to this section, both from tests contradicting what I had already committed.**
The first version said the cause was lateness, with a single `False` as evidence; the control test
failed by *passing*. The second said the cause was statement form, measured on two forms -- and had
not tested `from X import Y` at all, which is 128 of the 164 sites. Each correction was prompted by
measuring the thing I had just finished asserting.

**On the first version, which was in the repository for about twenty minutes.** I wrote that a submodule *imported late* becomes a second object, and offered a single
`False` as the evidence. The lateness was not the cause — the shimctl fixture imports late and
returns `True` — and my own control test, written in the one-statement form, failed by *passing*.
**I had measured module-object identity in one run, read it as class identity, and built both a
mechanism and a documented justification on a result I had not reproduced.** The claim survives
in a sharper form only because the control test contradicted it and I bisected instead of
re-explaining.

Exception identity, clean installation and execution from an extracted archive are gate 5; the
baseline owner runs the extraction half from an empty directory.
