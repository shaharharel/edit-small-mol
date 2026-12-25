"""CPU tests for the Delete and Diffleop adapters.

WHAT THESE TESTS DO NOT SHOW. No checkpoint is loaded and no model is run. Every test here
exercises input construction, applicability, command construction or output parsing against
fixtures. A green run means the INTERFACE holds. It says nothing about either method's chemistry,
and `test_run_refuses_without_a_runner` exists to keep that distinction load-bearing rather than
merely documented.
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from covalentformer_eval.adapters import structure_based as sb
from covalentformer_eval.generation.interface import GenerationQuery, Mode

PARENT = "Cc1ccc(C(=O)Nc2ccccc2)cc1"      # a tolyl anilide: several anchors, nothing exotic
FULLY_SUBSTITUTED = "FC(F)(F)C(F)(F)F"     # no hydrogens anywhere -> no anchor
NO_DELETION = "c1ccccc1"                   # every bond is a ring bond -> nothing to delete
POCKET_CENTRE = (31.250, 18.400, 42.100)   # deliberately far from the origin


def _query(smiles=PARENT, qid="q1"):
    return GenerationQuery(query_id=qid, mode=Mode.A, parent_smiles=smiles)


def _parent_in_pocket_frame(tmp_path, smiles=PARENT, centre=POCKET_CENTRE, name="parent_pocket"):
    """The parent's coordinates IN THE POCKET'S FRAME, as a verified complex supplies them.

    Previously these tests handed the adapters nothing of the kind and the adapters embedded an
    ETKDG conformer about the origin, which is reviewer item 9: a pocket in its crystal frame is
    tens of angstroms away, so the ligand occupied no pocket and the run would have produced
    plausible-looking output from no structure at all.
    """
    import numpy as np
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = 7
    assert AllChem.EmbedMolecule(mol, params) == 0
    conf = mol.GetConformer()
    pos = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
    pos = pos - pos.mean(axis=0) + np.array(centre)
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, pos[i].tolist())
    out = str(tmp_path / f"{name}.sdf")
    w = Chem.SDWriter(out)
    w.write(mol)
    w.close()
    return out


def _pocket_pdb(tmp_path, centre=POCKET_CENTRE, radius=7.0):
    """A shell of CA atoms around ``centre``: a pocket whose frame is the complex's."""
    import numpy as np
    rng = np.random.default_rng(11)
    lines = []
    for i in range(60):
        v = rng.normal(size=3)
        v = v / np.linalg.norm(v) * radius
        x, y, z = np.array(centre) + v
        lines.append(
            f"ATOM  {i+1:5d}  CA  ALA A{i+1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C")
    lines.append("END")
    p = tmp_path / "pocket.pdb"
    p.write_text("\n".join(lines) + "\n")
    return str(p)


def _assets(tmp_path, ply=True, pdb=True, parent_sdf=True, smiles=PARENT):
    a = sb.StructureAssets(pocket_id="POCKET1", program_name="dev")
    if ply:
        p = tmp_path / "pocket_8.0.ply"
        p.write_text("ply\nformat ascii 1.0\nelement vertex 0\nend_header\n")
        a.pocket_ply = str(p)
    if pdb:
        a.pocket_pdb = _pocket_pdb(tmp_path)
    if parent_sdf:
        a.parent_ligand_sdf = _parent_in_pocket_frame(tmp_path, smiles)
    return a


# --------------------------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------------------------

def test_revisions_are_full_shas_not_prefixes():
    """A 7-character prefix is not a revision: it is ambiguous and cannot be verified later."""
    for repo in (sb.DELETE_REPO, sb.DIFFLEOP_REPO):
        assert len(repo.revision) == 40, repo.url
        assert all(c in "0123456789abcdef" for c in repo.revision)


def test_every_checkpoint_carries_a_retrievable_record():
    for ck in list(sb.DELETE_CHECKPOINTS) + list(sb.DIFFLEOP_CHECKPOINTS):
        assert ck.url.startswith("https://"), ck.name
        assert ck.doi, ck.name
        assert ck.size_bytes and ck.size_bytes > 0, ck.name
        assert ck.checksum and ":" in ck.checksum, ck.name
        assert ck.licence, ck.name


def test_the_two_diffleop_checkpoints_are_distinguished_by_checksum_not_size():
    dec, linker = sb.DIFFLEOP_CHECKPOINTS
    assert dec.size_bytes == linker.size_bytes
    assert dec.checksum != linker.checksum


def test_the_scored_id_carries_the_anchor_policy():
    """The qualifier lives in the id, not only in the manifest.

    A reader scans `method_id` first and the manifest second, so "delete" in a results table would
    read as the published method when the scored system is the method plus an anchor this harness
    chose. `base_id` keeps the link to the upstream row and the literature.
    """
    d = sb.DeleteAdapter()
    assert d.base_id == "delete"
    # CORRECTED 2026-12-24 (reviewer item 8): this test previously pinned
    # `delete+enumerated_anchors`, an id that advertised a per-atom anchor Delete has no argument
    # for and that changed neither the command nor the molecular input. Delete's default policy is
    # now the one that actually varies -- which substituent is deleted.
    assert d.id == "delete+enumerated_deletions"
    assert sb.DiffleopAdapter("dec").id == "diffleop+enumerated_anchors"


def test_changing_the_anchor_policy_changes_the_id():
    """Composed, not hand-typed: an adapter given real anchors is a different system and must not
    be able to keep the same id."""
    assert sb.DeleteAdapter(anchor_policy_id="source_record_anchor").id == (
        "delete+source_record_anchor")
    assert sb.DeleteAdapter().id != sb.DeleteAdapter(anchor_policy_id="native_fragment").id
    # And an id may not name a policy whose meaning is undeclared.
    with pytest.raises(ValueError):
        sb.DeleteAdapter(anchor_policy_id="x")


def test_provenance_report_states_that_nothing_was_run():
    rep = sb.provenance_report()
    assert "No inference has been run" in rep["untested"]
    assert rep["delete"]["id"] == "delete+enumerated_deletions"
    assert rep["delete"]["base_id"] == "delete"
    assert rep["delete"]["requires_gpu"] is True
    assert rep["diffleop"]["requires_gpu"] is True


# --------------------------------------------------------------------------------------------
# Applicability
# --------------------------------------------------------------------------------------------

def test_delete_needs_a_ply_not_merely_a_pdb(tmp_path):
    """A pocket PDB does not make a query applicable to Delete; it reads a MaSIF surface mesh."""
    app = sb.DeleteAdapter().applicability(_query(), _assets(tmp_path, ply=False, pdb=True))
    assert not app.ok
    assert any("pocket_ply" in m for m in app.missing)


def test_delete_is_applicable_with_a_surface(tmp_path):
    app = sb.DeleteAdapter().applicability(_query(), _assets(tmp_path))
    assert app.ok, app.missing


def test_diffleop_needs_a_pocket_pdb(tmp_path):
    app = sb.DiffleopAdapter().applicability(_query(), _assets(tmp_path, pdb=False))
    assert not app.ok
    assert "pocket_pdb" in app.missing


def test_a_molecule_with_no_anchor_is_inapplicable(tmp_path):
    """Split per method, because the two enumerate different things.

    Diffleop needs a hydrogen-bearing heavy atom to pass as `--anchor_id_given_1`. Delete has no
    anchor argument and needs a deletable terminal substituent instead, so the molecule that
    defeats it is a different one: perfluoroethane HAS a removable CF3 while benzene has no
    acyclic single bond at all. Asserting one molecule against both would have let Delete's
    requirement go unchecked.
    """
    app = sb.DiffleopAdapter().applicability(_query(FULLY_SUBSTITUTED), _assets(tmp_path))
    assert not app.ok
    assert any("anchor" in m for m in app.missing), app.missing

    app = sb.DeleteAdapter().applicability(
        _query(NO_DELETION), _assets(tmp_path, smiles=NO_DELETION))
    assert not app.ok
    assert any("deletable" in m for m in app.missing), app.missing


def test_both_methods_need_pocket_frame_coordinates(tmp_path):
    """Reviewer item 9, as applicability rather than as a crash: no frame, no query."""
    for ad in (sb.DeleteAdapter(), sb.DiffleopAdapter()):
        app = ad.applicability(_query(), _assets(tmp_path, parent_sdf=False))
        assert not app.ok
        assert any("parent_ligand_sdf" in m for m in app.missing), ad.id


def test_delete_needs_the_pdb_the_mesh_was_built_from(tmp_path):
    """The mesh carries vertices, not atoms; the occupancy check against real atoms is stricter."""
    app = sb.DeleteAdapter().applicability(_query(), _assets(tmp_path, pdb=False))
    assert not app.ok
    assert any("pocket_pdb" in m for m in app.missing), app.missing


def test_applicability_always_discloses_the_policy_actually_in_force(tmp_path):
    """The disclosure must travel with the result, and must be THIS policy's disclosure.

    One shared sentence was part of how item 8 went unnoticed: the `delete` rows carried a note
    about enumerated anchors while no anchor was enumerated. Each policy now has its own
    disclosure and the adapter returns the one it is running under.
    """
    for ad in (sb.DeleteAdapter(), sb.DeleteAdapter(anchor_policy_id="native_fragment"),
               sb.DiffleopAdapter()):
        app = ad.applicability(_query(), _assets(tmp_path))
        assert ad.policy_disclosure in app.notes, ad.id
        assert ad.policy_disclosure == sb.POLICY_DISCLOSURES[ad.anchor_policy_id]

    assert "WHICH TERMINAL SUBSTITUENT TO DELETE" in sb.DeleteAdapter().policy_disclosure
    assert "no anchor and no deletion" in (
        sb.DeleteAdapter(anchor_policy_id="native_fragment").policy_disclosure)
    assert "anchor supplied by the harness" in sb.DiffleopAdapter().policy_disclosure


def test_a_missing_asset_is_not_counted_as_a_generation_failure(tmp_path):
    """Inapplicable must be a refusal to pose the query, not an empty result."""
    ad = sb.DeleteAdapter()
    with pytest.raises(ValueError, match="not applicable"):
        ad.build_inputs(_query(), _assets(tmp_path, ply=False), str(tmp_path / "w"))


# --------------------------------------------------------------------------------------------
# Anchors
# --------------------------------------------------------------------------------------------

def test_anchors_are_hydrogen_bearing_heavy_atoms_in_index_order():
    from rdkit import Chem
    idxs = sb.enumerate_anchors(PARENT)
    assert idxs == sorted(idxs)
    mol = Chem.MolFromSmiles(PARENT)
    for i in idxs:
        assert mol.GetAtomWithIdx(i).GetTotalNumHs() >= 1


def test_a_fully_substituted_molecule_yields_no_anchor():
    assert sb.enumerate_anchors(FULLY_SUBSTITUTED) == []


def test_anchor_enumeration_is_deterministic():
    assert sb.enumerate_anchors(PARENT) == sb.enumerate_anchors(PARENT)


def test_an_unenumerated_anchor_is_refused(tmp_path):
    ad = sb.DiffleopAdapter()
    with pytest.raises(ValueError, match="not an enumerated anchor"):
        ad.build_inputs(_query(), _assets(tmp_path), str(tmp_path / "w"), anchor_atom_idx=999)


def test_an_unenumerated_deletion_is_refused(tmp_path):
    ad = sb.DeleteAdapter()
    with pytest.raises(ValueError, match="not an enumerated deletion anchor"):
        ad.build_inputs(_query(), _assets(tmp_path), str(tmp_path / "w"), anchor_atom_idx=999)


def test_one_anchor_names_exactly_one_deletion():
    """`anchor_atom_idx` is how a caller names a choice, so the map must be a function.

    Atom 5 of the tolyl anilide carries two removable branches; without deduplication two distinct
    enumerated choices would quietly resolve to the same one and the enumeration would overstate
    its own size.
    """
    choices = sb.enumerate_deletable_substituents(PARENT)
    anchors = [a for a, _ in choices]
    assert len(anchors) == len(set(anchors)), choices
    assert len(choices) >= 2


# --------------------------------------------------------------------------------------------
# Input construction
# --------------------------------------------------------------------------------------------

def test_delete_builds_a_retained_fragment_in_the_pocket_frame_and_a_command(tmp_path):
    ad = sb.DeleteAdapter()
    b = ad.build_inputs(_query(), _assets(tmp_path), str(tmp_path / "w"))
    assert os.path.exists(b["frag_path"])
    from rdkit import Chem
    m = Chem.SDMolSupplier(b["frag_path"], removeHs=False, sanitize=False)[0]
    assert m is not None and m.GetNumConformers() == 1
    # It is a FRAGMENT, not the parent: the chosen branch is gone.
    assert b["deleted_atom_indices"], "nothing was deleted, so nothing was enumerated"
    assert m.GetNumAtoms() < Chem.MolFromSmiles(PARENT).GetNumAtoms()
    # And it is in the pocket's frame, measured rather than assumed.
    assert b["occupancy"]["ok"] is True, b["occupancy"]
    cmd = ad.command(b)
    assert "--surf_path" in cmd and "--frag_path" in cmd and "--check_point" in cmd
    # The checkpoint must be explicit: upstream's default path does not exist in a fresh clone.
    assert cmd[cmd.index("--check_point") + 1].endswith("delete.pt")


def test_diffleop_passes_the_anchor_index_through_unchanged(tmp_path):
    ad = sb.DiffleopAdapter("dec")
    anchor = sb.enumerate_anchors(PARENT)[2]
    b = ad.build_inputs(_query(), _assets(tmp_path), str(tmp_path / "w"), anchor_atom_idx=anchor)
    cmd = ad.command(b)
    assert cmd[cmd.index("--anchor_id_given_1") + 1] == str(anchor)
    assert b["anchor_atom_idx"] == anchor


def test_diffleop_mode_selects_the_matching_checkpoint(tmp_path):
    for t, fname in (("dec", "diffleop_dec.pt"), ("linker", "diffleop_linker.pt")):
        b = sb.DiffleopAdapter(t).build_inputs(_query(), _assets(tmp_path), str(tmp_path / f"w{t}"))
        assert b["check_point"].endswith(fname)
        assert b["type"] == t


def test_an_unknown_diffleop_mode_is_refused():
    with pytest.raises(ValueError, match="task_type"):
        sb.DiffleopAdapter("scaffold_hop")


def test_embedding_reports_failure_rather_than_writing_nothing(tmp_path):
    ok, reason = sb.embed_3d("not a smiles at all", str(tmp_path / "x.sdf"))
    assert not ok and reason == "parent_unparseable"


# --------------------------------------------------------------------------------------------
# Output parsing -- against Delete's actual layout, oddities included
# --------------------------------------------------------------------------------------------

def _write_sdf(path, smiles_list):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    os.makedirs(os.path.dirname(path), exist_ok=True)
    w = Chem.SDWriter(path)
    for s in smiles_list:
        m = Chem.AddHs(Chem.MolFromSmiles(s))
        AllChem.EmbedMolecule(m, randomSeed=1)
        w.write(m)
    w.close()


def test_parsing_finds_molecules_despite_deletes_odd_filenames(tmp_path):
    """Delete writes '<frag>._<ckpt>.sdf' (trailing dot) plus one file per molecule in a directory
    named after the checkpoint, ignoring its own --SDF_dirname. Globbing finds all of it; a parser
    that predicted the path would report zero."""
    out = tmp_path / "outputs" / "q1"
    _write_sdf(str(out / "q1_frag._delete.sdf"), ["CCO", "CCN"])
    _write_sdf(str(out / "delete" / "0.sdf"), ["CCO"])
    _write_sdf(str(out / "delete" / "1.sdf"), ["CCN"])
    mols = sb.DeleteAdapter().parse_outputs(str(tmp_path / "outputs"))
    assert {m.smiles for m in mols} == {"CCO", "CCN"}


def test_the_double_write_is_deduplicated_by_structure(tmp_path):
    """Delete writes each molecule twice. Counted twice, its output count doubles its generation
    count and every per-molecule rate is halved."""
    out = tmp_path / "outputs" / "q1"
    _write_sdf(str(out / "combined._delete.sdf"), ["CCO", "CCN", "CCC"])
    for i, s in enumerate(["CCO", "CCN", "CCC"]):
        _write_sdf(str(out / "delete" / f"{i}.sdf"), [s])
    mols = sb.DeleteAdapter().parse_outputs(str(tmp_path / "outputs"))
    assert len(mols) == 3


def test_an_empty_output_directory_parses_to_nothing_without_raising(tmp_path):
    os.makedirs(tmp_path / "outputs")
    assert sb.DeleteAdapter().parse_outputs(str(tmp_path / "outputs")) == []


def test_an_unparseable_record_is_kept_in_the_denominator(tmp_path):
    """A molecule the generator wrote and RDKit cannot read is a result, not a gap."""
    out = tmp_path / "outputs"
    os.makedirs(out)
    (out / "broken.sdf").write_text("this is not an sdf\n$$$$\n")
    mols = sb.DeleteAdapter().parse_outputs(str(out))
    assert all(m.smiles == "" for m in mols)
    assert all("unparseable" in m.note or "unserialisable" in m.note for m in mols)


def test_parsed_candidates_carry_the_anchor_and_the_disclosure(tmp_path):
    out = tmp_path / "outputs"
    _write_sdf(str(out / "a.sdf"), ["CCO"])
    mols = sb.DiffleopAdapter().parse_outputs(str(out), anchor_atom_idx=4)
    assert mols[0].anchor_atom_idx == 4
    assert "anchor supplied by the harness" in mols[0].policy_disclosure
    assert mols[0].method == "diffleop+enumerated_anchors"


# --------------------------------------------------------------------------------------------
# The seam that keeps "interface verified" from reading as "method verified"
# --------------------------------------------------------------------------------------------

def test_run_refuses_without_a_runner(tmp_path):
    ad = sb.DeleteAdapter()
    b = ad.build_inputs(_query(), _assets(tmp_path), str(tmp_path / "w"))
    with pytest.raises(RuntimeError, match="does not execute inference itself"):
        ad.run(b)


def test_run_delegates_to_an_injected_runner(tmp_path):
    ad = sb.DiffleopAdapter()
    b = ad.build_inputs(_query(), _assets(tmp_path), str(tmp_path / "w"))
    captured = {}

    def runner(cmd):
        captured["cmd"] = cmd
        return 0

    assert ad.run(b, runner=runner) == 0
    assert captured["cmd"][0] == "python"
    assert "sample_for_case.py" in " ".join(captured["cmd"])
