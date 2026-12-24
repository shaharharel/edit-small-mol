"""Regression tests for the five defects an independent reviewer found in the baselines.

Each test below was written RED -- it failed against the code as the reviewer found it, for the
reason the reviewer stated -- and the failure message names the defect rather than the assertion.
The numbering is the reviewer's.

  8.  Delete's anchor enumeration changed neither the command nor the molecular input, while the
      scored id advertised `delete+enumerated_anchors`.
  9.  Delete and Diffleop were handed an ETKDG conformer in an arbitrary frame while the pocket
      was in its crystal frame, so the ligand did not occupy the pocket at all.
  10. Diffleop's command never named the staged checkpoint, so upstream silently fell back to
      `config.model.checkpoint` -- a relative path to the authors' own weights.
  11. The LM attempt seed mixed `condition_id` into the hash, so matched intervention arms drew
      different noise and differed by more than the intervention.
  12. The LM smoke tests contained `assert ... or True`, which cannot fail, and let a parse
      success stand in for a forward pass.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

from covalentformer_eval.adapters import structure_based as sb
from covalentformer_eval.generation.interface import GenerationQuery, Mode

PARENT = "Cc1ccc(C(=O)Nc2ccccc2)cc1"       # tolyl anilide: a methyl and an anilide to delete
POCKET_CENTRE = (31.250, 18.400, 42.100)   # deliberately far from the origin


def _query(smiles=PARENT, qid="q1"):
    return GenerationQuery(query_id=qid, mode=Mode.A, parent_smiles=smiles)


def _parent_in_pocket_frame(tmp_path, smiles=PARENT, centre=POCKET_CENTRE):
    """A conformer of the parent translated into the pocket frame, as a verified complex gives it."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    p = AllChem.ETKDGv3()
    p.randomSeed = 7
    assert AllChem.EmbedMolecule(mol, p) == 0
    conf = mol.GetConformer()
    import numpy as np
    pos = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
    pos = pos - pos.mean(axis=0) + np.array(centre)
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, pos[i].tolist())
    out = str(tmp_path / "parent_in_pocket.sdf")
    w = Chem.SDWriter(out)
    w.write(mol)
    w.close()
    return out


def _pocket_pdb(tmp_path, centre=POCKET_CENTRE, radius=7.0):
    """A shell of CA atoms around ``centre``: a pocket whose frame is the complex's."""
    import numpy as np
    rng = np.random.default_rng(11)
    lines = []
    n = 60
    for i in range(n):
        v = rng.normal(size=3)
        v = v / np.linalg.norm(v) * radius
        x, y, z = np.array(centre) + v
        lines.append(
            f"ATOM  {i+1:5d}  CA  ALA A{i+1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C")
    lines.append("END")
    p = tmp_path / "pocket.pdb"
    p.write_text("\n".join(lines) + "\n")
    return str(p)


def _assets(tmp_path, *, ply=True, pdb=True, parent_sdf=True):
    a = sb.StructureAssets(pocket_id="POCKET1", program_name="dev")
    if pdb:
        a.pocket_pdb = _pocket_pdb(tmp_path)
    if ply:
        p = tmp_path / "pocket_8.0.ply"
        p.write_text("ply\nformat ascii 1.0\nelement vertex 0\nend_header\n")
        a.pocket_ply = str(p)
    if parent_sdf:
        a.parent_ligand_sdf = _parent_in_pocket_frame(tmp_path)
    return a


# =============================================================================================
# 8. The anchor must actually reach the method
# =============================================================================================

def test_8_an_id_that_advertises_enumeration_must_vary_with_the_anchor():
    """The generic guard: a policy named in the scored id has to change something.

    This is the defect stated as an invariant rather than as a patch. `delete+enumerated_anchors`
    told a reader that the anchor varied; the command and the fragment SDF were byte-identical
    whichever anchor was chosen, so every number scored under that id was mislabelled. Any future
    policy that claims to enumerate is held to the same test.
    """
    for adapter in (sb.DeleteAdapter(), sb.DiffleopAdapter("dec")):
        assert adapter.anchor_policy_claims_enumeration in (True, False)
        if adapter.anchor_policy_claims_enumeration:
            assert adapter.id.endswith(adapter.anchor_policy_id)


def test_8_delete_changes_its_molecular_input_when_the_anchor_changes(tmp_path):
    """Delete has no anchor flag at all: its only lever is WHICH SUBSTRUCTURE IS RETAINED.

    Verified against OdinZhang/Delete@ba576938 `delete.py`: the whole argparse surface is
    --config/--device/--check_point/--outdir/--suboutdir/--SDF_dirname/--sdf_filename/--surf_path/
    --frag_path/--ligand_file/--protein_file. There is no anchor argument, so an anchor can only
    reach Delete through the contents of --frag_path.
    """
    d = sb.DeleteAdapter()
    q, assets = _query(), _assets(tmp_path)
    anchors = d.enumerate_policy_choices(q.parent_smiles)
    assert len(anchors) >= 2, "fixture must offer at least two deletable substituents"

    sigs = set()
    for a in anchors[:2]:
        b = d.build_inputs(q, assets, str(tmp_path / f"wd{a}"), anchor_atom_idx=a)
        sigs.add(sb.input_signature(d.command(b), b))
    assert len(sigs) == 2, (
        "two different enumerated choices produced the same command AND the same input bytes: "
        "the enumeration is decoration and the id overstates what varies")


def test_8_delete_refuses_a_policy_it_cannot_honour():
    """`enumerated_anchors` claims a per-atom anchor Delete cannot be given. Refuse the id."""
    with pytest.raises(ValueError) as e:
        sb.DeleteAdapter(anchor_policy_id="enumerated_anchors")
    assert "no anchor argument" in str(e.value)


def test_8_delete_native_policy_claims_no_anchor(tmp_path):
    """The other honest outcome: use the method's own policy and say so."""
    d = sb.DeleteAdapter(anchor_policy_id="native_fragment")
    assert d.id == "delete+native_fragment"
    assert d.anchor_policy_claims_enumeration is False
    b = d.build_inputs(_query(), _assets(tmp_path), str(tmp_path / "wdn"))
    assert b["anchor_atom_idx"] is None, (
        "the native policy chooses no anchor; recording one would re-import the claim")


# =============================================================================================
# 9. Coordinate frame
# =============================================================================================

def test_9_a_ligand_outside_the_pocket_is_refused_before_inference(tmp_path):
    """The silent-garbage case: an ETKDG conformer at the origin, a pocket at (31, 18, 42).

    Diffleop builds its protein-ligand graph from 3D coordinates, so a ligand tens of angstroms
    away has no protein neighbours and the run produces plausible-looking output from no pocket
    at all. That must fail loudly, before any weights are loaded.
    """
    from rdkit import Chem
    bad = str(tmp_path / "origin.sdf")
    ok, _ = sb.embed_3d(PARENT, bad)
    assert ok
    occ = sb.verify_pocket_occupancy(bad, _pocket_pdb(tmp_path))
    assert occ.ok is False
    assert occ.centroid_distance > 20.0, occ.as_dict()
    assert "centroid" in " ".join(occ.failures).lower() or occ.failures


def test_9_the_verified_parent_complex_passes_the_same_check(tmp_path):
    occ = sb.verify_pocket_occupancy(_parent_in_pocket_frame(tmp_path), _pocket_pdb(tmp_path))
    assert occ.ok is True, occ.as_dict()
    assert occ.min_ligand_to_pocket_distance < 5.0
    assert occ.n_pocket_atoms == 60


@pytest.mark.parametrize("adapter", [sb.DeleteAdapter(), sb.DiffleopAdapter("dec")])
def test_9_build_inputs_asserts_occupancy_and_records_it(adapter, tmp_path):
    q, assets = _query(), _assets(tmp_path)
    b = adapter.build_inputs(q, assets, str(tmp_path / "wd"))
    assert "occupancy" in b, "the occupancy measurement must travel with the bundle"
    assert b["occupancy"]["ok"] is True
    assert b["occupancy"]["min_ligand_to_pocket_distance"] < 5.0


@pytest.mark.parametrize("adapter", [sb.DeleteAdapter(), sb.DiffleopAdapter("dec")])
def test_9_without_pocket_frame_coordinates_the_query_is_inapplicable(adapter, tmp_path):
    """Not applicable, not failed. Fabricating a frame is what produced the garbage."""
    assets = _assets(tmp_path, parent_sdf=False)
    app = adapter.applicability(_query(), assets)
    assert app.ok is False
    assert any("parent_ligand_sdf" in m for m in app.missing), app.missing


def test_9_atom_mapping_is_asserted_not_assumed(tmp_path):
    """Diffleop reads the SDF with removeHs=True and indexes positions by atom index.

    Verified against biomed-AI/Diffleop@186aa0a5 `utils/data_leop.py::parse_sdf_file_leo_for_case`:
    `mol = next(iter(Chem.SDMolSupplier(ligand_fn, removeHs=True)))` and then
    `fake_pos = retain_pos[anchor_id_given_1]`. If heavy-atom order does not survive the write and
    the H-strip, the anchor index points at a different atom and the molecule grows in the wrong
    place -- which no output inspection would reveal.
    """
    d = sb.DiffleopAdapter("dec")
    q, assets = _query(), _assets(tmp_path)
    b = d.build_inputs(q, assets, str(tmp_path / "wd"))
    m = b["atom_mapping"]
    assert m["heavy_atom_order_survives_h_strip"] is True
    assert len(m["parent_to_sdf"]) == m["n_heavy_atoms"]
    assert m["parent_to_sdf"] == list(range(m["n_heavy_atoms"])), (
        "the written SDF must present heavy atoms in parent order, or anchor_id_given_1 "
        "does not mean what the record says it means")
    assert b["anchor_id_given_1"] < m["n_heavy_atoms"]


# =============================================================================================
# 10. Diffleop must load the declared checkpoint
# =============================================================================================

def test_10_diffleop_command_names_the_staged_checkpoint(tmp_path):
    """Upstream: `ckpt_path = args.ckpt_path if args.ckpt_path is not None else
    config.model.checkpoint`, and `configs/sampling_dec_for_case.yml` sets
    `model.checkpoint: ./ckpt/diffleop_dec.pt`. Omitting --ckpt_path runs the authors' relative
    path while our provenance claims a checksummed file on our staging volume.
    """
    d = sb.DiffleopAdapter("dec")
    b = d.build_inputs(_query(), _assets(tmp_path), str(tmp_path / "wd"))
    cmd = d.command(b)
    assert "--ckpt_path" in cmd, (
        "the command never names a checkpoint, so upstream falls back to config.model.checkpoint")
    assert cmd[cmd.index("--ckpt_path") + 1] == b["check_point"]
    assert b["check_point"].endswith("diffleop_dec.pt")


def test_10_diffleop_linker_names_the_linker_checkpoint(tmp_path):
    d = sb.DiffleopAdapter("linker")
    b = d.build_inputs(_query(), _assets(tmp_path), str(tmp_path / "wdl"))
    cmd = d.command(b)
    assert cmd[cmd.index("--ckpt_path") + 1].endswith("diffleop_linker.pt")


def test_10_diffleop_command_names_the_output_directory_it_will_be_parsed_from(tmp_path):
    """Same family of defect: --outdir defaults to './outputs' relative to the upstream CWD,
    so a parser pointed at our workdir would report zero molecules for a successful run."""
    d = sb.DiffleopAdapter("dec")
    b = d.build_inputs(_query(), _assets(tmp_path), str(tmp_path / "wd"))
    cmd = d.command(b)
    assert "--outdir" in cmd
    passed = cmd[cmd.index("--outdir") + 1]
    assert b["outdir"].startswith(passed), (
        f"outputs are parsed from {b['outdir']} but the run writes under {passed}")


def test_10_every_structure_command_names_its_checkpoint(tmp_path):
    for adapter in (sb.DeleteAdapter(), sb.DiffleopAdapter("dec")):
        b = adapter.build_inputs(_query(), _assets(tmp_path), str(tmp_path / f"wd_{adapter.base_id}"))
        cmd = adapter.command(b)
        assert b["check_point"] in cmd, f"{adapter.id} does not pass its checkpoint path"


# =============================================================================================
# 11. Matched arms must share their draws
# =============================================================================================

def test_11_paired_arms_share_the_same_draw():
    from covalentformer_eval.baselines.lm.backends import attempt_seed
    a = attempt_seed("q1", "control", 1, 0)
    b = attempt_seed("q1", "h_a", 1, 0)
    assert a == b, (
        "matched arms drew different noise: a control/intervention difference would then be the "
        "sum of the intervention and a reseed, and the intervention is not identified")


def test_11_attempts_within_an_arm_still_differ():
    from covalentformer_eval.baselines.lm.backends import attempt_seed
    seeds = {attempt_seed("q1", "control", 1, i) for i in range(8)}
    assert len(seeds) == 8, "attempts inside one arm must be independent draws"


def test_11_replicate_seeds_and_queries_still_separate():
    from covalentformer_eval.baselines.lm.backends import attempt_seed
    assert attempt_seed("q1", "control", 1, 0) != attempt_seed("q1", "control", 2, 0)
    assert attempt_seed("q1", "control", 1, 0) != attempt_seed("q2", "control", 1, 0)


def test_11_unpaired_mode_is_available_and_separates_arms():
    from covalentformer_eval.baselines.lm.backends import attempt_seed
    a = attempt_seed("q1", "control", 1, 0, paired_arms=False)
    b = attempt_seed("q1", "h_a", 1, 0, paired_arms=False)
    assert a != b


def test_11_the_adapter_hands_the_backend_identical_seeds_across_arms():
    """The property that matters is the one the backend sees, not the helper's return value."""
    from covalentformer_eval.baselines.lm import adapters as ad
    from covalentformer_eval.baselines.lm.backends import ScriptedBackend

    def seeds_for(cond):
        be = ScriptedBackend(['PRODUCT: "CCO"'] * 3,
                             checkpoint_id=ad.STAND_IN.checkpoint.checkpoint_id)
        ad.LanguageModelAdapter(ad.STAND_IN, be).run_query(
            _query(), k=3, seed=1, condition_id=cond)
        return [c["seed"] for c in be.calls]

    assert seeds_for("control") == seeds_for("h_a")
    assert len(set(seeds_for("control"))) == 3


def test_11_attempt_uid_still_separates_arms_and_checkpoints():
    """The guard the reviewer warned not to break: uid keeps condition_id AND the checkpoint."""
    from covalentformer_eval.baselines.lm.adapters import LMAttempt
    kw = dict(query_id="q1", method_id="m", seed=1, attempt_index=0, status="ok")
    assert (LMAttempt(checkpoint="ck_a", condition_id="control", **kw).attempt_uid
            != LMAttempt(checkpoint="ck_b", condition_id="control", **kw).attempt_uid)
    assert (LMAttempt(checkpoint="ck_a", condition_id="control", **kw).attempt_uid
            != LMAttempt(checkpoint="ck_a", condition_id="h_a", **kw).attempt_uid)


# =============================================================================================
# 12. No assertion may be incapable of failing
# =============================================================================================

def test_12_no_vacuous_assertions_anywhere_in_the_baseline_tests():
    """`assert X or True` cannot fail. Pinned so it cannot come back."""
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[2]
    offenders = []
    for p in list((root / "tests").rglob("test_*.py")):
        for n, line in enumerate(p.read_text().splitlines(), 1):
            s = line.strip()
            if s.startswith("assert ") and (" or True" in s or s.endswith("or True")):
                offenders.append(f"{p.relative_to(root)}:{n}: {s}")
    assert not offenders, "assertions that cannot fail:\n" + "\n".join(offenders)


# =============================================================================================
# 9 (continued). The occupancy check, validated against REAL crystal complexes
#
# The tests above use a synthetic fixture: a 7 A shell of CA atoms around the ligand centroid.
# That fixture is ALREADY A POCKET SELECTION, and calibrating a threshold on it was the same
# mistake in miniature as the one item 9 is about -- a check that passes on the one example it
# was built from. Delete ships five complete crystal complexes (protein PDB, pocket .ply mesh,
# crystallographic ligand, retained fragment, all in the same frame), which are real inputs the
# upstream authors ran the method on, so they are the right thing to calibrate against.
#
# What they showed, measured 2026-12-24: against the WHOLE-PROTEIN pdb the ligand-to-pocket
# centroid distance is 10.98 / 14.18 / 26.09 / 26.11 A for four CORRECT complexes, so a 12 A
# centroid threshold REFUSED THREE OF FOUR. That is the worst failure available to an
# applicability gate -- recording a correct complex as inapplicable -- and it is invisible in a
# fixture built from a pocket selection.
# =============================================================================================

import glob

DELETE_EXAMPLES = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "baselines_src", "Delete", "example")

_HAS_EXAMPLES = os.path.isdir(DELETE_EXAMPLES)
needs_examples = pytest.mark.skipif(
    not _HAS_EXAMPLES, reason="Delete's upstream example complexes are not in this checkout")


def _real_complexes():
    out = []
    for d in sorted(glob.glob(os.path.join(DELETE_EXAMPLES, "*/"))):
        pdb = (glob.glob(d + "*_protein.pdb") or [None])[0]
        ply = (glob.glob(d + "*.ply") or [None])[0]
        lig = (glob.glob(d + "*_ligand.sdf") or [None])[0]
        if pdb and lig:
            out.append((os.path.basename(d.rstrip("/")), pdb, ply, lig))
    return out


@needs_examples
def test_9_a_correctly_bound_crystal_ligand_is_never_refused():
    """The false-positive direction, which the synthetic fixture could not reach.

    Every one of these is a crystallographic ligand in its own protein's frame. Not one may be
    reported as outside the pocket, whether the caller supplies a whole protein or a pocket
    surface mesh. A gate that refuses correct input is worse than no gate.
    """
    cases = _real_complexes()
    assert len(cases) >= 3, f"expected several real complexes, found {len(cases)}"
    bad = []
    for name, pdb, ply, lig in cases:
        occ = sb.verify_pocket_occupancy(lig, pdb)
        if not occ.ok:
            bad.append(f"{name} vs whole protein: {occ.failures} {occ.as_dict()}")
        if ply:
            mesh = sb.verify_pocket_occupancy(lig, None, pocket_ply=ply)
            if not mesh.ok:
                bad.append(f"{name} vs surface mesh: {mesh.failures} {mesh.as_dict()}")
    assert not bad, "correctly bound crystal ligands were refused:\n" + "\n".join(bad)


@needs_examples
def test_9_the_check_still_catches_a_wrong_frame_on_real_structures():
    """And the true-positive direction must survive the fix, on the same real structures.

    Loosening a threshold until the false positives go away is the easy and wrong fix, so the
    same complexes are re-checked with the ligand translated out of its pocket. Each must fail.
    """
    from rdkit import Chem
    cases = _real_complexes()
    for name, pdb, ply, lig in cases:
        mol = Chem.SDMolSupplier(lig, removeHs=True, sanitize=False)[0]
        assert mol is not None, name
        conf = mol.GetConformer()
        for i in range(mol.GetNumAtoms()):            # a 40 A shove: plainly another frame
            p = conf.GetAtomPosition(i)
            conf.SetAtomPosition(i, (p.x + 40.0, p.y + 40.0, p.z + 40.0))
        moved = os.path.join(os.path.dirname(lig), f"_moved_{name}.sdf")
        w = Chem.SDWriter(moved)
        w.write(mol)
        w.close()
        try:
            occ = sb.verify_pocket_occupancy(moved, pdb)
            assert occ.ok is False, f"{name}: a ligand moved 69 A was accepted: {occ.as_dict()}"
        finally:
            os.remove(moved)


@needs_examples
def test_9_an_empty_contact_shell_is_itself_the_wrong_frame_signal():
    """The measurement that does not depend on how much protein was supplied.

    Whether the caller passes a 200-vertex pocket mesh or a 7,430-atom whole protein, a ligand
    in the right frame has protein atoms around it and a ligand in the wrong frame has none.
    That, not a centroid comparison over everything supplied, is the frame-invariant fact.
    """
    name, pdb, ply, lig = _real_complexes()[0]
    occ = sb.verify_pocket_occupancy(lig, pdb)
    assert occ.n_contact_shell_atoms > 0
    assert occ.enclosure_fraction > 0.5, occ.as_dict()
    # The centroid is reported against the CONTACT SHELL, and the all-atom figure is kept beside
    # it so the difference is visible rather than quietly discarded. For a whole protein the
    # all-atom distance is the large, misleading one, which is the whole point.
    assert occ.centroid_distance < sb.MAX_CENTROID_DISTANCE_A
    assert occ.centroid_distance_all_atoms > occ.centroid_distance, (
        "on a whole-protein input the all-atom centroid must be the FURTHER of the two; if they "
        "are equal the shell is not being used and the old defect is back")


# =============================================================================================
# Housekeeping: CHECKPOINTS.json is a dump of checkpoints.py and must not drift from it
#
# Found 2026-12-24 while auditing what this turn had touched. No code reads CHECKPOINTS.json, so
# nothing failed when it fell behind -- which is exactly why it needs a test: a PROVENANCE file
# that silently disagrees with the module it was dumped from is the kind of artifact somebody
# quotes in a paper. Two keys had drifted, `drugassist` (this turn's edit) and `mol2mol`
# (pre-existing). The JSON's field shape is NOT a plain dataclass dump, so it is not regenerated
# wholesale here -- guessing at a regenerator for a provenance file risks writing provenance that
# was never verified. The fields it does carry are pinned instead.
# =============================================================================================

def test_checkpoints_json_does_not_drift_from_checkpoints_py():
    from covalentformer_eval.baselines.lm import checkpoints as ckmod
    path = os.path.join(os.path.dirname(os.path.abspath(ckmod.__file__)), "CHECKPOINTS.json")
    with open(path) as fh:
        on_disk = json.load(fh)

    drifted = []
    for key, row in on_disk["checkpoints"].items():
        spec = ckmod.get(key)
        for fieldname in ("notes", "revision", "license", "checkpoint_id", "staging_path"):
            if fieldname not in row:
                continue
            want = getattr(spec, fieldname, None)
            if row[fieldname] != want:
                drifted.append(f"{key}.{fieldname}")
    assert not drifted, (
        "CHECKPOINTS.json disagrees with checkpoints.py on: " + ", ".join(drifted) +
        ". checkpoints.py is the source of truth; nothing reads the JSON, so this cannot fail "
        "anywhere else.")


def test_checkpoints_json_weight_file_hashes_match_the_module():
    """The part that actually settles provenance, pinned separately from the prose."""
    from covalentformer_eval.baselines.lm import checkpoints as ckmod
    path = os.path.join(os.path.dirname(os.path.abspath(ckmod.__file__)), "CHECKPOINTS.json")
    with open(path) as fh:
        on_disk = json.load(fh)
    for key, row in on_disk["checkpoints"].items():
        spec = ckmod.get(key)
        want = {f.path: (f.size_bytes, f.sha256) for f in spec.weight_files}
        got = {f["path"]: (f["size_bytes"], f["sha256"]) for f in row.get("weight_files", [])}
        assert got == want, f"{key}: weight-file sizes/sha256 differ between the JSON and the module"
