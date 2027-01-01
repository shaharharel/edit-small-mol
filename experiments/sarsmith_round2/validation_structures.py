"""Validation-only target evidence and parent cofold input QA. No product read by selection."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds
from scipy.spatial import cKDTree

from sarsmith_eval.adapters.structure_based import (
    DeleteAdapter,
    DiffleopAdapter,
    StructureAssets,
)

# Explicit manual disposition for archived candidates. No extrapolation to new targets.
NOTES = {
    "CHEMBL4333": "S1P1 agonism primary, S1P3 counterscreen. Check agonist pocket and construct.",
    "CHEMBL2815": "Wild-type TrkA alone does not cover other kinases and resistant mutant.",
    "CHEMBL2148": "Unnamed selectivity target. JAK3 could be a counterscreen.",
    "CHEMBL2835": "Unnamed selectivity target. JAK1 could be a counterscreen.",
    "CHEMBL1163125": "GST-tagged BRD4 bromodomain unspecified. Resolve BD1/BD2 and construct.",
    "CHEMBL4078": "Electric eel AChE alone cannot cover the dual AChE and MAO-B objective.",
    "CHEMBL264": "Oral absorption and PK objective does not identify a binding target.",
    "CHEMBL5620": "Bioavailability objective, homologous LMP7 assay only.",
    "CHEMBL3105": "Both denotes two regions of one PARP1 pocket. Direct human enzyme assay.",
}
# PARP1 inhibitor pocket evidence https://pmc.ncbi.nlm.nih.gov/articles/PMC11475289/
PARP = {
    "66eacdb126afcb953a4f0e170108382d": "CHEMBL361675",
    "ce84afaad2936552a862f0c6f891d954": "CHEMBL189670",
}


def require(test, msg):
    if not test:
        raise ValueError(msg)


def parp_inputs(cif, r, prot, work):
    require(
        r.target == "CHEMBL3105"
        and r.mol == PARP[r.query]
        and r.doc == "CHEMBL1137224"
        and r.assay == "CHEMBL826331"
        and r.confidence_score == 9
        and r.relationship_type == "D"
        and pd.isna(r.variant_id)
        and pd.isna(r.data_validity_comment)
        and prot["accession"] == "P09874"
        and "PARP inhibition" in r.objective,
        "Unexpected PARP1 attribution",
    )
    structure = gemmi.read_structure(str(cif))
    protein, ligand = structure[0]
    seq = "".join(gemmi.find_tabulated_residue(z.name).one_letter_code for z in protein)
    require(len(seq) == 1014 and seq == prot["sequence"], "PARP sequence mismatch")
    require(len(ligand) == 1, "Unexpected ligand count")
    xyz = [a for a in ligand[0] if not a.element.is_hydrogen]
    m = Chem.MolFromXYZBlock(
        str(len(xyz))
        + "\n\n"
        + "\n".join(f"{a.element.name} {a.pos.x} {a.pos.y} {a.pos.z}" for a in xyz)
        + "\n"
    )
    rdDetermineBonds.DetermineConnectivity(m)
    template = Chem.MolFromSmiles(r.parent)
    require(
        template.GetNumAtoms() == m.GetNumAtoms()
        and template.GetNumBonds() == m.GetNumBonds(),
        "Ligand size mismatch",
    )
    require(
        not Chem.FindMolChiralCenters(template, includeUnassigned=True),
        "Pose requires stereochemical review",
    )
    # Match element-labelled adjacency before assigning the parent's known bond orders.
    simple = Chem.Mol(template)
    for a in simple.GetAtoms():
        a.SetIsAromatic(False)
    for b in simple.GetBonds():
        b.SetIsAromatic(False)
        b.SetBondType(Chem.BondType.SINGLE)
    order = m.GetSubstructMatch(simple)
    require(len(order) == len(xyz), "Inferred connectivity mismatch")
    conf = Chem.Conformer(len(xyz))
    for i, j in enumerate(order):
        conf.SetAtomPosition(i, m.GetConformer().GetAtomPosition(j))
    template.AddConformer(conf)
    tree = cKDTree(conf.GetPositions())
    dist = np.array(
        [min(tree.query([[a.pos.x, a.pos.y, a.pos.z] for a in z])[0]) for z in protein]
    )
    contacts = {z.seqid.num: (z.name, d) for z, d in zip(protein, dist) if d <= 4}
    require(
        dist.min() > 2
        and all(
            contacts.get(i, ("",))[0] == name
            for i, name in [(863, "GLY"), (904, "SER"), (907, "TYR")]
        ),
        "Pocket mismatch or clash",
    )
    work.mkdir(parents=True, exist_ok=True)
    s, p = work / "parent.sdf", work / "pocket.pdb"
    with Chem.SDWriter(str(s)) as w:
        w.write(template)
    # Retain complete residues within 10 A of the parent for adapter QA only.
    del structure[0][1]
    for idx in reversed(np.where(dist > 10)[0].tolist()):
        del protein[idx]
    structure.write_minimal_pdb(str(p))
    assets = StructureAssets(pocket_pdb=str(p), parent_ligand_sdf=str(s))
    q = SimpleNamespace(query_id=r.query, parent_smiles=r.parent)
    adapter = DiffleopAdapter()
    anchors = adapter.enumerate_policy_choices(r.parent)
    bundles = []
    for i in anchors:
        bundle = adapter.build_inputs(
            q, assets, str(work / f"anchor-{i}"), anchor_atom_idx=i
        )
        bundles.append({"inputs": bundle, "command": adapter.command(bundle)})
    require(len(bundles) > 0, "No valid parent anchors")
    delete = DeleteAdapter()
    blocked = delete.applicability(q, assets).missing
    result = {
        "contacts": contacts,
        "sequence_length": len(seq),
        "accession": prot["accession"],
        "pose_sha256": hashlib.sha256(cif.read_bytes()).hexdigest(),
        "assay": r.assay,
        "nearest": float(dist.min()),
        "parent_to_cif": order,
        "anchors": anchors,
        "delete_missing": blocked,
        "delete_choices": delete.enumerate_policy_choices(r.parent),
        "diffleop": bundles,
        "ligand_iptm": json.loads(
            cif.with_name("confidence_" + cif.stem + ".json").read_text()
        )["ligand_iptm"],
    }
    (work / "qa.json").write_text(json.dumps(result, indent=2))
    return result


def audit(source, validation, root):
    dest = root / "structure-qa"
    dest.mkdir(parents=True, exist_ok=True)
    q = pd.read_csv(source / "query_review.csv").query("split=='validation'").copy()
    d = pd.read_csv(source / "structure_all.csv").query("split=='validation'").copy()
    v = {
        r["query_id"]: (r["paper_id"], r["objective"])
        for r in map(json.loads, validation.read_text().splitlines())
    }
    require(
        len(q) == len(v) == 308
        and len(d) == 1124
        and set(v) == set(d.prompt_group_M2) == set(q["query"]),
        "Population mismatch",
    )
    q = q.merge(
        d.drop_duplicates("prompt_group_M2")[
            ["prompt_group_M2", "paper_id", "doi", "existing_model0"]
        ],
        left_on="query",
        right_on="prompt_group_M2",
        validate="1:1",
    )
    require(
        all(v[r.query] == (r.paper_id, r.objective) for r in q.itertuples()),
        "Manifest mismatch",
    )
    a = pd.read_parquet(source / "activities12.parquet")
    prot = json.loads((source / "proteins12.json").read_text())
    hits = {}
    for f in sorted(source.glob("*.cifs")):
        for line in f.read_text().splitlines():
            length, path = line.split(" ", 1)
            if int(length) > 0:
                hits[Path(path).parent.name] = {"inventory": f.name, "path": path}
    m = q.merge(a, left_on=["doc", "parent"], right_on=["doc", "key"])
    m["complex_id"] = m.mol + "__" + m.target
    m = m[m.complex_id.isin(hits)].copy()
    rows = []
    for r in m.drop_duplicates(["query", "complex_id"]).itertuples():
        f = list((root / "complexes").rglob(r.complex_id + "_model_0.cif"))
        require(len(f) <= 1, "Duplicate local CIF")
        result = {}
        if r.query in PARP and r.target == "CHEMBL3105" and f:
            result = parp_inputs(f[0], r, prot[r.target][0], dest / r.query)
        rows.append(
            dict(
                query=r.query,
                paper=r.paper_id,
                doi=r.doi,
                objective=r.objective,
                complex_id=r.complex_id,
                target=r.target,
                target_name=r.target_name,
                assay=r.assay,
                assay_desc=r.assay_desc,
                notes=NOTES.get(r.target, "Review required"),
                local_cif=bool(f),
                anchor_count=len(result.get("anchors", [])),
                diffleop_inputs_checked=bool(result),
                delete_deletions=len(result.get("delete_choices", [])),
                delete_mesh_available=False,
                **hits[r.complex_id],
            )
        )
    records = pd.DataFrame(rows)
    records.to_csv(dest / "complexes.csv", index=False)
    q["archived_hits"] = (
        q["query"].map(records.groupby("query").size()).fillna(0).astype(int)
    )
    q["diffleop_inputs_checked"] = q["query"].isin(
        records.loc[records.diffleop_inputs_checked, "query"]
    )
    q.to_csv(dest / "queries.csv", index=False)
    counts = q.groupby("tier_new").size().to_dict()
    # This gate only schedules human review. Never pass retrospective evidence to generation.
    candidates = q[q.candidate.notna() & q.archived_hits.eq(0)].copy()
    candidates["sequence_length"] = candidates.candidate.map(
        lambda t: len(prot[t][0]["sequence"])
    )
    candidates["accession"] = candidates.candidate.map(
        lambda t: prot[t][0]["accession"]
    )
    candidates["references"] = candidates["query"].map(
        d.groupby("prompt_group_M2").size()
    )
    candidates.to_csv(dest / "potential-missing.csv", index=False)
    distinct = len(candidates.drop_duplicates(["parent", "candidate"]))
    summary = {
        "validation_queries": len(q),
        "references": len(d),
        "legacy_hits": int(q.existing_model0.eq(True).sum()),
        "matched_queries": int(q.archived_hits.gt(0).sum()),
        "distinct_complexes": records.complex_id.nunique(),
        "local_cifs": int(records.local_cif.sum()),
        "diffleop_qa": int(q.diffleop_inputs_checked.sum()),
        "delete_qa": 0,
        "tiers": counts,
        "provisional_complexes_without_archive_match": distinct,
        "provisional_queries_reference_count": int(candidates.references.sum()),
        "provisional_targets": candidates.candidate.nunique(),
        "production_released": 0,
    }
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "validation", "root"):
        p.add_argument(arg, type=Path)
    print(audit(**vars(p.parse_args())))
