"""Adapters for the structure-based generative baselines: Delete and Diffleop.

Everything in this module was CHECKED against the upstream repositories and archives on 2026-12-24,
not copied from a handoff. Revisions are full SHAs, checkpoint sizes and md5s come from the Zenodo
REST API, and licences come from the repositories' own metadata. A DOI that resolves is not a
checkpoint, so "verified" below means a file with a size and a checksum.

WHAT THESE TWO METHODS ACTUALLY NEED, WHICH IS MORE THAN THE BENCHMARK HAS

A `GenerationQuery` carries a parent SMILES and, optionally, pocket IDENTIFIERS. Both methods need
three things it does not carry:

1. A 3D POCKET. Diffleop takes a pocket PDB. Delete takes a `.ply` SURFACE MESH, which is not a
   structure file at all -- it is the output of the MaSIF pipeline (MSMS + APBS + pdb2pqr +
   pymesh2), a non-pip toolchain that must be installed and run before Delete sees anything.
2. A 3D CONFORMER of the retained substructure, as SDF.
3. AN ANCHOR: which atom the new chemistry grows from. THE TWO METHODS DIFFER HERE, and the
   difference was got wrong until 2026-12-24. Diffleop takes an explicit atom index
   (`--anchor_id_given_1`), which reaches the model: upstream places twenty masked "fake" atoms
   AT THAT ATOM'S COORDINATES and sets an anchor feature on it
   (`utils/data_leop.py::parse_sdf_file_leo_for_case` at 186aa0a5). Delete has NO ANCHOR ARGUMENT
   AT ALL -- its whole argparse surface is config/device/check_point/outdir/suboutdir/SDF_dirname/
   sdf_filename/surf_path/frag_path/ligand_file/protein_file (`delete.py` at ba576938). An anchor
   can only reach Delete through WHICH SUBSTRUCTURE IS RETAINED in `--frag_path`.

(3) is the one that matters scientifically. These methods answer "decorate HERE"; the benchmark
asks "what would a chemist change". Supplying an anchor supplies part of the answer. There is no
way to run either method without choosing one, so the choice is made explicitly, recorded on every
candidate, and named for what it is: an ANCHOR POLICY THIS HARNESS ADDED. Scored output belongs to
"Delete + <policy>", not to "Delete", and ``policy_disclosure`` carries that string so a results
table cannot quietly drop it.

CORRECTION, 2026-12-24 (reviewer item 8). Delete previously ran under the scored id
`delete+enumerated_anchors` while the chosen anchor changed NEITHER the command NOR the molecular
input: `build_inputs` embedded the whole parent whatever the anchor, and `command` never mentioned
it. The id advertised a capability the code did not have, so every number scored under it was
mislabelled. Delete now offers exactly two honest policies and `enumerated_anchors` is REFUSED for
it by name:

  * `delete+enumerated_deletions` (default) -- the method's own deletion-and-regrowth paradigm.
    A terminal substituent is removed and the RETAINED FRAGMENT goes to `--frag_path`, so a
    different choice is a different molecular input, demonstrably and byte-for-byte.
  * `delete+native_fragment` -- the parent is handed over whole and Delete regrows wherever it
    likes. No anchor is chosen and `anchor_atom_idx` is None, because recording one would
    re-import the claim the id just dropped.

``input_signature`` and ``anchor_policy_claims_enumeration`` make this enforceable rather than
documented: a policy whose id says it enumerates must produce a different command or different
input bytes for a different choice, and a test holds every adapter to it.

CORRECTION, 2026-12-24 (reviewer item 9). THE COORDINATE FRAME. Both methods were handed an
ETKDG conformer generated about the origin while the pocket was in its crystal frame. Diffleop
builds its protein-ligand graph from 3D coordinates and Delete reads a surface mesh in the
protein's frame, so a ligand tens of angstroms away has no pocket neighbours at all and the run
yields plausible-looking output from no pocket. Nothing in the output reveals it. The adapters now
REQUIRE `parent_ligand_sdf` -- the parent's coordinates from the verified complex -- map the parent
SMILES onto it atom by atom, and measure occupancy (`verify_pocket_occupancy`) BEFORE returning a
bundle. A query without pocket-frame coordinates is INAPPLICABLE, not failed: fabricating a frame
is what produced the garbage.

CORRECTION, 2026-12-24 (reviewer item 10). Diffleop's command named no checkpoint, and upstream
reads `ckpt_path = args.ckpt_path if args.ckpt_path is not None else config.model.checkpoint`
with `configs/sampling_dec_for_case.yml` setting `model.checkpoint: ./ckpt/diffleop_dec.pt`. The
run would therefore have used a relative path to the authors' own weights while the provenance
claimed our checksummed staged file. `--ckpt_path` is now passed and asserted. `--outdir` was
missing in the same way and is now passed, or the parser would have globbed an empty directory
while upstream wrote to `./outputs` in its own working directory.

WHAT IS AND IS NOT TESTED ON CPU. Input construction, applicability, the command line, the
coordinate frame and output parsing are exercised and tested here. NO INFERENCE IS RUN: neither
checkpoint has been loaded and neither model has produced a molecule. ``run`` refuses rather than
pretending, and the mock runner used by the tests returns fixtures, so a passing test says the
INTERFACE works and says nothing whatever about the METHOD.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import shutil
import struct
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple


# =============================================================================================
# Provenance -- enough to retrieve the exact bytes without trusting this file
# =============================================================================================

@dataclass(frozen=True)
class RepoProvenance:
    url: str
    revision: str                 # FULL sha, never the 7-character prefix a registry quotes
    licence: str
    pushed_at: str
    verified_on: str = "2026-12-24"

    def clone_command(self) -> List[str]:
        return ["git", "clone", self.url, "&&", "git", "-C", self.url.rsplit("/", 1)[-1],
                "checkout", self.revision]


@dataclass(frozen=True)
class CheckpointProvenance:
    """One weight file, retrievable independently of this repository."""

    name: str
    filename: str
    url: str
    doi: Optional[str]
    size_bytes: Optional[int]
    checksum: Optional[str]       # as the archive states it, algorithm prefix included
    licence: str
    verified_on: str = "2026-12-24"
    note: str = ""

    @property
    def present(self) -> bool:
        return False              # overridden by a staging check; never asserted from a URL

    def as_dict(self) -> dict:
        return dict(self.__dict__)


DELETE_REPO = RepoProvenance(
    url="https://github.com/OdinZhang/Delete",
    revision="ba57693822ac82950bf0aa081b788772039373de",
    licence="MIT",
    pushed_at="2026-01-30T09:50:30Z",
)

DIFFLEOP_REPO = RepoProvenance(
    url="https://github.com/biomed-AI/Diffleop",
    revision="186aa0a5243834a771c8b53d64989a90f54ee45d",
    licence="MIT",
    pushed_at="2025-02-20T11:23:19Z",
)

#: Delete's weights are NOT in the repository. The previous registry recorded them as "in repo
#: `models/`"; `models/` holds Python modules, and the largest non-image blob in the whole clone is
#: a 57 KB source file. They are on Zenodo, under a DIFFERENT record from the environment tarball.
DELETE_CHECKPOINTS = (
    CheckpointProvenance(
        name="delete",
        filename="delete.pt",
        url="https://zenodo.org/api/records/7985201/files/delete.pt/content",
        doi="10.5281/zenodo.7985201",
        size_bytes=44853961,
        checksum="md5:fecf2f778bd77efe83574dd461a757b1",
        licence="CC-BY-4.0",
        note=("The repo's own argparse defaults to './ckpt/val_53.pt' while its README says "
              "'./checkpoint/ckpt/delete.pt'; the archive publishes 'delete.pt'. Pass --check_point "
              "explicitly: the default path does not exist in a fresh clone and the script would "
              "fail on torch.load rather than on anything informative."),
    ),
)

#: Verified against the Zenodo REST API: record 14210941, 'Models of Diffleop', CC-BY-4.0, two
#: files. The brief said "reportedly at Zenodo 14210941"; it is there, and these are its contents.
DIFFLEOP_CHECKPOINTS = (
    CheckpointProvenance(
        name="diffleop_dec",
        filename="diffleop_dec.pt",
        url="https://zenodo.org/api/records/14210941/files/diffleop_dec.pt/content",
        doi="10.5281/zenodo.14210941",
        size_bytes=60598317,
        checksum="md5:1e37e30e164f4dd3dfdf38655c5eaf31",
        licence="CC-BY-4.0",
        note="scaffold decoration (--type dec)",
    ),
    CheckpointProvenance(
        name="diffleop_linker",
        filename="diffleop_linker.pt",
        url="https://zenodo.org/api/records/14210941/files/diffleop_linker.pt/content",
        doi="10.5281/zenodo.14210941",
        size_bytes=60598317,
        checksum="md5:b240dabb0f5c962a989ecc97226ffde0",
        licence="CC-BY-4.0",
        note=("fragment linking (--type linker). Identical SIZE to diffleop_dec.pt and a different "
              "md5 -- same architecture, different weights. Equal sizes are exactly how two "
              "checkpoints get swapped without anybody noticing, so verify by checksum, never by "
              "size."),
    ),
)

#: Weights stage here, on machine B. Not to the V100: its disks hold ~7 GB free in total and the
#: 500 GB volume is 99% full with unrelated October work.
CHECKPOINT_STAGING = "/mnt/bescratch/_lm_checkpoints_baselines"


# =============================================================================================
# Applicability
# =============================================================================================

@dataclass
class Applicability:
    """Whether a query can be posed to a method at all, and what is missing if not.

    A method that cannot be given an input has NOT failed to generate: it was never asked. Counting
    the two together would charge a missing pocket file to the model's chemistry, which is the same
    error the rule baselines make when they merge no-match with invalid.
    """

    ok: bool
    missing: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"ok": self.ok, "missing": list(self.missing), "notes": list(self.notes)}


@dataclass
class StructureAssets:
    """The 3D inputs a structure-based method needs, supplied from outside the query.

    Deliberately NOT derived from the query: a pocket is an experimental fact about a target, and
    silently docking or folding one here would make a structural baseline's result depend on a
    structure-prediction step nobody declared.
    """

    pocket_pdb: Optional[str] = None       # Diffleop, and the FRAME OF RECORD for both methods
    pocket_ply: Optional[str] = None       # Delete -- a MaSIF surface mesh, not a structure
    #: The parent's coordinates IN THE POCKET'S FRAME, from the verified complex (crystal or the
    #: cofold that was accepted for this programme). Required by both adapters since 2026-12-24.
    #: Without it there is no frame, and an adapter that invents one produces output that looks
    #: like chemistry and is not -- see reviewer item 9 in the module docstring. It is deliberately
    #: an ASSET rather than something derived on demand: docking or folding a pose here would make
    #: a structural baseline's result depend on a structure-prediction step nobody declared.
    parent_ligand_sdf: Optional[str] = None
    program_name: Optional[str] = None
    pocket_id: Optional[str] = None

    def exists(self, attr: str) -> bool:
        p = getattr(self, attr, None)
        return bool(p) and os.path.exists(p)


@dataclass
class GeneratedMolecule:
    """One parsed candidate, with where it came from and under which policy."""

    smiles: str
    source_file: str
    index: int
    method: str
    anchor_atom_idx: Optional[int] = None
    policy_disclosure: str = ""
    note: str = ""

    def as_dict(self) -> dict:
        return dict(self.__dict__)


# =============================================================================================
# Coordinate frame -- reviewer item 9
#
# A ligand in the wrong frame does not crash; it produces plausible-looking garbage, because both
# methods build their protein-ligand representation from 3D coordinates. Everything below exists
# so that fact is measured and asserted before a checkpoint is ever loaded, rather than inferred
# afterwards from output that cannot reveal it.
# =============================================================================================

#: How far out to look for the protein atoms that LINE the ligand. Everything below is measured
#: against this contact shell rather than against whatever the caller happened to supply.
CONTACT_SHELL_RADIUS_A = 6.0
#: A ligand centroid further than this from THE CONTACT SHELL's centroid is not in the pocket.
#:
#: CALIBRATION CORRECTED 2026-12-24, against real data. This was originally measured against every
#: atom supplied, with the comment that "a real pocket selection puts the two centroids within a
#: few angstroms". That is true of a pocket selection and FALSE of a whole protein, and nothing
#: stopped a caller supplying one. Delete's five shipped crystal complexes supply
#: `*_protein.pdb` -- 2,195 to 7,430 atoms, the entire protein -- and for four CORRECT complexes
#: the all-atom centroid distance is 10.98 / 14.18 / 26.09 / 26.11 A, so a 12 A all-atom threshold
#: REFUSED THREE OF FOUR. Refusing a correct complex is the worst failure an applicability gate
#: has, because it is recorded as "inapplicable" and never looked at again. Measured against the
#: contact shell the same four give 0.63 to 3.71 A. The threshold is unchanged; WHAT IT IS
#: MEASURED AGAINST is the fix.
MAX_CENTROID_DISTANCE_A = 12.0
#: A bound ligand touches the protein. If no pocket atom is within this distance, the ligand is
#: sitting in solvent whatever its centroid says.
MAX_CONTACT_DISTANCE_A = 5.0
#: Most of the ligand must be in contact, not just one atom of it: a ligand clipping the edge of
#: a pocket with a single contact is not occupying it. Measured as the fraction of ligand heavy
#: atoms with at least one pocket atom within MAX_CONTACT_DISTANCE_A.
MIN_ENCLOSURE_FRACTION = 0.5
#: Below this, ligand and protein ATOMS are on top of each other: either the same coordinates were
#: written twice or the frames were composed wrongly. Either way it is not a pose.
MIN_CONTACT_DISTANCE_A = 1.0
#: The same floor for a SURFACE MESH, which is lower because a mesh vertex is not an atom -- the
#: solvent-excluded surface legitimately passes within about an angstrom of the ligand it was
#: built around. Delete's shipped meshes give minima of 1.09 / 1.11 / 1.15 / 1.66 A against their
#: own crystal ligands, which the atom floor of 1.0 A was within 0.09 A of tripping on.
MIN_CONTACT_DISTANCE_MESH_A = 0.4


@dataclass
class PocketOccupancy:
    """Where the ligand actually is, relative to the pocket. Measured, not assumed."""

    ok: bool
    #: Ligand centroid to CONTACT SHELL centroid. The criterion.
    centroid_distance: float
    min_ligand_to_pocket_distance: float
    n_ligand_atoms: int
    n_pocket_atoms: int
    ligand_centroid: Tuple[float, float, float]
    pocket_centroid: Tuple[float, float, float]
    #: Ligand centroid to the centroid of EVERYTHING supplied. Reported, never asserted on: for a
    #: whole protein it is large and means nothing, and keeping it visible beside the shell figure
    #: is what makes the difference between the two auditable instead of quietly discarded.
    centroid_distance_all_atoms: float = float("inf")
    n_contact_shell_atoms: int = 0
    #: Fraction of ligand heavy atoms with a pocket atom within MAX_CONTACT_DISTANCE_A.
    enclosure_fraction: float = 0.0
    is_mesh: bool = False
    failures: List[str] = field(default_factory=list)
    source: str = ""

    def as_dict(self) -> dict:
        d = dict(self.__dict__)
        d["ligand_centroid"] = list(self.ligand_centroid)
        d["pocket_centroid"] = list(self.pocket_centroid)
        d["failures"] = list(self.failures)
        d["thresholds"] = {
            "contact_shell_radius_A": CONTACT_SHELL_RADIUS_A,
            "max_centroid_distance_A": MAX_CENTROID_DISTANCE_A,
            "max_contact_distance_A": MAX_CONTACT_DISTANCE_A,
            "min_enclosure_fraction": MIN_ENCLOSURE_FRACTION,
            "min_contact_distance_A": (MIN_CONTACT_DISTANCE_MESH_A if self.is_mesh
                                       else MIN_CONTACT_DISTANCE_A),
            "measured_against": "contact shell within contact_shell_radius_A of the ligand",
        }
        return d


class FrameError(ValueError):
    """The ligand is not in the pocket's frame. Raised BEFORE any inference."""


def pocket_atom_coords(pocket_pdb: str) -> List[Tuple[float, float, float]]:
    """Heavy-atom coordinates from ATOM/HETATM records, read by PDB COLUMN POSITION.

    Columns 31-38/39-46/47-54, as the format fixes them, and not by whitespace splitting: a PDB
    with a four-character atom name or a negative coordinate past -99.999 runs its fields together
    and a split-based reader silently returns the wrong numbers or skips the line. Getting this
    wrong would make an occupancy check that passes on garbage, which is worse than no check.
    """
    out: List[Tuple[float, float, float]] = []
    with open(pocket_pdb) as fh:
        for line in fh:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            if len(line) < 54:
                continue
            element = line[76:78].strip().upper() if len(line) >= 78 else ""
            if element == "H":
                continue
            try:
                out.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
            except ValueError:
                continue
    return out


def ply_vertex_coords(path: str, *, limit: int = 20000) -> List[Tuple[float, float, float]]:
    """Vertex coordinates from a MaSIF surface mesh, ascii or binary_little_endian.

    Delete's only structural input is this mesh, so this is the only way to check that Delete's
    pocket and the ligand share a frame. Returns [] for a mesh this reader cannot parse rather
    than raising: an unreadable mesh is a missing check, which is recorded, and not a failed one.
    """
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except OSError:
        return []
    marker = b"end_header"
    i = raw.find(marker)
    if i < 0:
        return []
    header = raw[:i].decode("ascii", "replace")
    body_at = raw.find(b"\n", i) + 1
    fmt = ""
    n_vertex = 0
    props: List[Tuple[str, str]] = []
    in_vertex = False
    for line in header.splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "format":
            fmt = t[1]
        elif t[0] == "element":
            in_vertex = (t[1] == "vertex")
            if in_vertex:
                n_vertex = int(t[2])
        elif t[0] == "property" and in_vertex and len(t) >= 3:
            props.append((t[1], t[2]))
    if n_vertex <= 0:
        return []
    names = [n for _, n in props]
    if not {"x", "y", "z"} <= set(names):
        return []
    out: List[Tuple[float, float, float]] = []
    if fmt == "ascii":
        text = raw[body_at:].decode("ascii", "replace")
        ix, iy, iz = names.index("x"), names.index("y"), names.index("z")
        for line in text.splitlines()[:min(n_vertex, limit)]:
            t = line.split()
            if len(t) <= max(ix, iy, iz):
                continue
            try:
                out.append((float(t[ix]), float(t[iy]), float(t[iz])))
            except ValueError:
                continue
        return out
    if fmt == "binary_little_endian":
        sizes = {"float": 4, "float32": 4, "double": 8, "float64": 8, "uchar": 1, "uint8": 1,
                 "char": 1, "int8": 1, "short": 2, "int16": 2, "ushort": 2, "uint16": 2,
                 "int": 4, "int32": 4, "uint": 4, "uint32": 4}
        codes = {"float": "f", "float32": "f", "double": "d", "float64": "d", "uchar": "B",
                 "uint8": "B", "char": "b", "int8": "b", "short": "h", "int16": "h",
                 "ushort": "H", "uint16": "H", "int": "i", "int32": "i", "uint": "I",
                 "uint32": "I"}
        if any(t not in sizes for t, _ in props):
            return []
        stride = sum(sizes[t] for t, _ in props)
        offsets, acc = {}, 0
        for t, n in props:
            offsets[n] = (acc, codes[t])
            acc += sizes[t]
        for k in range(min(n_vertex, limit)):
            base = body_at + k * stride
            if base + stride > len(raw):
                break
            vals = []
            for n in ("x", "y", "z"):
                off, code = offsets[n]
                vals.append(struct.unpack_from("<" + code, raw, base + off)[0])
            out.append((float(vals[0]), float(vals[1]), float(vals[2])))
        return out
    return []


def _centroid(pts: Sequence[Tuple[float, float, float]]) -> Tuple[float, float, float]:
    n = len(pts)
    return (sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n, sum(p[2] for p in pts) / n)


def _ligand_coords(ligand_sdf: str) -> List[Tuple[float, float, float]]:
    """Heavy-atom coordinates as the UPSTREAM METHODS read them: removeHs=True.

    Diffleop reads `Chem.SDMolSupplier(ligand_fn, removeHs=True)` and indexes positions by atom
    index, so the occupancy check must see exactly the atom set the method will see. Checking the
    coordinates of hydrogens the method discards would measure a different molecule.
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    supp = Chem.SDMolSupplier(ligand_sdf, removeHs=True, sanitize=False)
    mol = next(iter(supp), None)
    if mol is None or mol.GetNumConformers() == 0:
        return []
    conf = mol.GetConformer()
    out = []
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 1:
            continue
        pos = conf.GetAtomPosition(a.GetIdx())
        out.append((float(pos.x), float(pos.y), float(pos.z)))
    return out


def verify_pocket_occupancy(ligand_sdf: str, pocket_pdb: Optional[str] = None, *,
                            pocket_ply: Optional[str] = None) -> PocketOccupancy:
    """Measure whether the ligand occupies the pocket, and say so in numbers.

    Returns the measurement whether or not it passes; the caller decides what to do with a
    failure.

    MEASURED AGAINST THE CONTACT SHELL -- the supplied atoms within ``CONTACT_SHELL_RADIUS_A`` of
    any ligand atom -- and not against everything supplied. That distinction is the correction of
    2026-12-24 and it is the whole reliability of this function: ``pocket_pdb`` may be a tight
    pocket selection or an entire protein, and nothing in the file says which. Against a whole
    protein the all-atom centroid distance of a CORRECTLY BOUND crystal ligand runs to 26 A, so a
    criterion built on it refuses correct complexes. Against the shell the same ligands give under
    4 A. The shell is defined by the ligand, so the measurement does not depend on how generous
    the caller was with the structure.

    FOUR NUMBERS, because they fail in four different ways:

    * ``n_contact_shell_atoms`` -- zero is the frame-invariant wrong-frame signal. A ligand at the
      origin and a pocket at (31, 18, 42) have nothing in common whatever else is supplied.
    * ``enclosure_fraction`` -- most of the ligand must be in contact. One atom clipping the edge
      of a pocket is not occupancy.
    * ``min_ligand_to_pocket_distance`` -- an upper bound catches a ligand floating in solvent and
      a lower bound catches one superimposed on the protein. The lower bound is looser for a
      surface mesh, because a mesh vertex is not an atom.
    * ``centroid_distance`` -- against the shell, catches a ligand threaded through the pocket
      wall or sitting along one face of it.
    """
    lig = _ligand_coords(ligand_sdf)
    src = ""
    pocket: List[Tuple[float, float, float]] = []
    is_mesh = False
    if pocket_pdb and os.path.exists(pocket_pdb):
        pocket = pocket_atom_coords(pocket_pdb)
        src = f"pocket_pdb:{os.path.basename(pocket_pdb)}"
    if not pocket and pocket_ply and os.path.exists(pocket_ply):
        pocket = ply_vertex_coords(pocket_ply)
        src = f"pocket_ply:{os.path.basename(pocket_ply)}"
        is_mesh = True

    if not lig or not pocket:
        missing = []
        if not lig:
            missing.append("ligand has no readable heavy-atom coordinates")
        if not pocket:
            missing.append("pocket has no readable atom or vertex coordinates")
        return PocketOccupancy(
            ok=False, centroid_distance=float("inf"),
            min_ligand_to_pocket_distance=float("inf"),
            n_ligand_atoms=len(lig), n_pocket_atoms=len(pocket),
            ligand_centroid=(0.0, 0.0, 0.0), pocket_centroid=(0.0, 0.0, 0.0),
            centroid_distance_all_atoms=float("inf"), is_mesh=is_mesh,
            failures=missing, source=src or "none")

    lc = _centroid(lig)
    floor = MIN_CONTACT_DISTANCE_MESH_A if is_mesh else MIN_CONTACT_DISTANCE_A

    # Per-ligand-atom nearest pocket distance: one pass, reused for the minimum, the enclosure
    # fraction and the shell membership, so the three cannot disagree with each other.
    shell: List[Tuple[float, float, float]] = []
    nearest: List[float] = []
    for a in lig:
        best = float("inf")
        for b in pocket:
            d = math.dist(a, b)
            if d < best:
                best = d
        nearest.append(best)
    for b in pocket:
        if any(math.dist(a, b) <= CONTACT_SHELL_RADIUS_A for a in lig):
            shell.append(b)

    mind = min(nearest)
    enclosed = sum(1 for d in nearest if d <= MAX_CONTACT_DISTANCE_A) / len(nearest)
    all_atom_centroid_distance = math.dist(lc, _centroid(pocket))
    pc = _centroid(shell) if shell else _centroid(pocket)
    cdist = math.dist(lc, pc)

    failures = []
    if not shell:
        failures.append(
            f"no supplied atom lies within {CONTACT_SHELL_RADIUS_A} A of any ligand atom: the "
            f"ligand is not in this structure's frame at all (nearest contact {mind:.1f} A)")
    if mind > MAX_CONTACT_DISTANCE_A:
        failures.append(
            f"nearest pocket atom is {mind:.1f} A away (limit {MAX_CONTACT_DISTANCE_A} A): the "
            "ligand makes no contact with the pocket")
    if mind < floor:
        failures.append(
            f"nearest pocket atom is {mind:.2f} A away (floor {floor} A for "
            f"{'a surface mesh' if is_mesh else 'atoms'}): ligand and pocket are superimposed, "
            "which is not a pose")
    if enclosed < MIN_ENCLOSURE_FRACTION:
        failures.append(
            f"only {enclosed:.0%} of ligand heavy atoms have a pocket atom within "
            f"{MAX_CONTACT_DISTANCE_A} A (need {MIN_ENCLOSURE_FRACTION:.0%}): the ligand is not "
            "enclosed by the pocket")
    if shell and cdist > MAX_CENTROID_DISTANCE_A:
        failures.append(
            f"ligand centroid is {cdist:.1f} A from the contact shell's centroid (limit "
            f"{MAX_CENTROID_DISTANCE_A} A): the ligand is not in this pocket's frame")
    return PocketOccupancy(
        ok=not failures, centroid_distance=round(cdist, 3),
        min_ligand_to_pocket_distance=round(mind, 3),
        n_ligand_atoms=len(lig), n_pocket_atoms=len(pocket),
        ligand_centroid=tuple(round(v, 3) for v in lc),
        pocket_centroid=tuple(round(v, 3) for v in pc),
        centroid_distance_all_atoms=round(all_atom_centroid_distance, 3),
        n_contact_shell_atoms=len(shell),
        enclosure_fraction=round(enclosed, 4),
        is_mesh=is_mesh,
        failures=failures, source=src)


# =============================================================================================
# Atom mapping -- reviewer item 9, second half
# =============================================================================================

def write_in_parent_atom_order(parent_smiles: str, source_sdf: str, out_sdf: str,
                               *, keep_atoms: Optional[Sequence[int]] = None) -> dict:
    """Write the parent's pocket-frame coordinates with heavy atoms IN PARENT INDEX ORDER.

    ``anchor_id_given_1`` is an index into the molecule upstream parses, so the index space the
    anchor was enumerated in and the index space the method reads must be the same molecule in the
    same order. That was previously assumed to hold; here it is CONSTRUCTED and then CHECKED by
    re-reading the written file the way upstream reads it (``removeHs=True``) and comparing the
    element sequence against the parent's. An off-by-one here grows the molecule somewhere other
    than where the record says it grew, and no inspection of the output would reveal it.

    ``keep_atoms`` writes only those parent atoms, for Delete's retained fragment. The returned
    mapping then gives each kept parent atom's new index.
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    parent = Chem.MolFromSmiles(parent_smiles)
    if parent is None:
        raise FrameError(f"parent SMILES does not parse: {parent_smiles!r}")
    n_parent = parent.GetNumAtoms()

    supp = Chem.SDMolSupplier(source_sdf, removeHs=True)
    src = next(iter(supp), None)
    if src is None:
        raise FrameError(
            f"{source_sdf} holds no molecule RDKit can read; the verified complex's ligand is "
            "the only source of a pocket frame, so there is nothing to build an input from")
    if src.GetNumConformers() == 0:
        raise FrameError(f"{source_sdf} has no conformer: no coordinates, so no frame")

    match = src.GetSubstructMatch(parent, useChirality=False)
    if len(match) != n_parent:
        raise FrameError(
            f"the parent ({n_parent} heavy atoms) does not map onto the verified complex ligand "
            f"({src.GetNumAtoms()} heavy atoms): matched {len(match)}. The complex ligand is not "
            "this parent, so its coordinates are not this parent's frame. Supply the complex "
            "whose ligand IS the parent rather than re-deriving one.")

    order = list(match)                      # new index i holds parent atom i
    ordered = Chem.RenumberAtoms(src, order)

    if keep_atoms is not None:
        keep = sorted(set(int(i) for i in keep_atoms))
        if not keep:
            raise FrameError("keep_atoms is empty: a retained fragment with no atoms")
        rw = Chem.RWMol(ordered)
        for idx in sorted(set(range(n_parent)) - set(keep), reverse=True):
            rw.RemoveAtom(idx)
        ordered = rw.GetMol()
        parent_to_sdf = {int(pi): k for k, pi in enumerate(keep)}
    else:
        keep = list(range(n_parent))
        parent_to_sdf = {i: i for i in range(n_parent)}

    try:
        Chem.SanitizeMol(ordered)
    except Exception as exc:                 # a retained fragment may carry an open valence
        Chem.SanitizeMol(ordered, Chem.SanitizeFlags.SANITIZE_ALL
                         ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        ordered.UpdatePropertyCache(strict=False)
        _ = exc

    os.makedirs(os.path.dirname(os.path.abspath(out_sdf)), exist_ok=True)
    w = Chem.SDWriter(out_sdf)
    w.write(ordered)
    w.close()

    # ---- the check, not the assumption: read it back the way the method will
    back = next(iter(Chem.SDMolSupplier(out_sdf, removeHs=True, sanitize=False)), None)
    if back is None:
        raise FrameError(f"{out_sdf} cannot be re-read with removeHs=True, which is how upstream "
                         "reads it")
    want = [parent.GetAtomWithIdx(i).GetAtomicNum() for i in keep]
    got = [a.GetAtomicNum() for a in back.GetAtoms() if a.GetAtomicNum() != 1]
    survives = (want == got)
    if not survives:
        raise FrameError(
            "heavy-atom order did not survive the SDF write and the hydrogen strip: wanted "
            f"elements {want[:12]}... got {got[:12]}.... An anchor index into this file would "
            "point at a different atom than the one enumerated.")
    return {
        "parent_to_sdf": [parent_to_sdf[i] for i in sorted(parent_to_sdf)],
        "parent_atom_indices": keep,
        "n_heavy_atoms": len(keep),
        "n_parent_heavy_atoms": n_parent,
        "heavy_atom_order_survives_h_strip": survives,
        "source_sdf": source_sdf,
        "checked_by": "re-read with removeHs=True and compared element sequence to the parent",
    }


# =============================================================================================
# What actually varies -- reviewer item 8
# =============================================================================================

def input_signature(command: Sequence[str], bundle: dict) -> str:
    """A hash of everything the upstream process will actually see.

    The command tokens plus the BYTES of every molecular input file the bundle names. This is the
    object reviewer item 8 is about: `delete+enumerated_anchors` claimed the anchor varied, and
    this signature was identical for every anchor. A policy named in a scored id must move this
    number, and `test_8_delete_changes_its_molecular_input_when_the_anchor_changes` holds every
    adapter to that.
    """
    h = hashlib.sha256()
    for tok in command:
        h.update(b"\x00")
        h.update(str(tok).encode())
    for key in ("frag_path", "ligand_filename", "surf_path", "protein_filename"):
        path = bundle.get(key)
        h.update(b"\x01")
        h.update(str(key).encode())
        if path and os.path.exists(path):
            with open(path, "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()[:32]


# =============================================================================================
# Anchor policy -- ours, not the methods'
# =============================================================================================

ANCHOR_POLICY_DISCLOSURE = (
    "anchor supplied by the harness (enumerated terminal exit vectors), not chosen by the method; "
    "scored output belongs to '<method> + enumerated anchors'"
)

#: One disclosure per policy. A single shared string was part of how item 8 went unnoticed: the
#: `delete` rows carried a sentence about enumerated anchors while no anchor was enumerated.
POLICY_DISCLOSURES = {
    "enumerated_anchors": ANCHOR_POLICY_DISCLOSURE,
    "enumerated_deletions": (
        "the harness chose WHICH TERMINAL SUBSTITUENT TO DELETE and supplied the retained fragment; "
        "the method regrew from that fragment's open valence, which is its native policy. The "
        "CHOICE OF DELETION is ours and is part of the answer, so scored output belongs to "
        "'<method> + enumerated deletions', not to the published method"
    ),
    "native_fragment": (
        "no anchor and no deletion were chosen by the harness: the parent was supplied whole and "
        "the method grew wherever it chose. This is the method's NATIVE policy. It is still not "
        "the published setting, because the paper supplies a retained fragment carved from a "
        "crystallographic ligand, so scored output belongs to '<method> + native fragment'"
    ),
    "source_record_anchor": (
        "anchor taken from the source record rather than enumerated by the harness; this is a "
        "DIFFERENT SYSTEM from the enumerated-anchor one and must not be pooled with it"
    ),
}


def policy_disclosure(policy_id: str) -> str:
    try:
        return POLICY_DISCLOSURES[policy_id]
    except KeyError:
        raise ValueError(
            f"policy {policy_id!r} has no disclosure. A scored id may not name a policy whose "
            f"meaning is undeclared; add it to POLICY_DISCLOSURES deliberately. Known: "
            f"{sorted(POLICY_DISCLOSURES)}") from None


#: Policies whose NAME asserts that something is enumerated. An adapter running one of these must
#: produce a different command or different input bytes for a different choice; see
#: ``input_signature`` and reviewer item 8.
ENUMERATING_POLICIES = frozenset({"enumerated_anchors", "enumerated_deletions"})


def enumerate_anchors(smiles: str, max_anchors: int = 8) -> List[int]:
    """Candidate anchor atom indices on the parent, deterministically ordered.

    An anchor is a heavy atom bearing at least one hydrogen -- somewhere new chemistry could grow.
    Ring-fusion atoms and fully substituted centres are excluded because growing there is not a
    decoration, and the methods were not trained on it.

    Returned in ascending atom-index order. Ascending INDEX, not descending degree or any other
    chemical preference, because a preference would be a second undeclared policy layered on the
    first: the harness is already choosing where to grow, and it should not also be choosing well.
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    out = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        if atom.GetTotalNumHs() < 1:
            continue
        out.append(atom.GetIdx())
    return out[:max_anchors]


def enumerate_deletable_substituents(smiles: str, max_choices: int = 8,
                                     ) -> List[Tuple[int, Tuple[int, ...]]]:
    """Terminal substituents that can be deleted, with the atom the regrowth hangs off.

    THIS, NOT A PER-ATOM ANCHOR, IS DELETE'S ONLY LEVER. Delete takes no anchor argument; it takes
    a retained fragment and regrows from its open valence, so the harness's choice is WHICH BRANCH
    TO REMOVE. Returns ``(anchor_parent_idx, removed_parent_idxs)`` pairs: ``anchor_parent_idx`` is
    the atom that stays and carries the open valence, ``removed_parent_idxs`` is the branch cut
    away.

    Only acyclic single bonds are cut, and only where one side is the smaller fragment: cutting a
    ring bond is a ring-opening rather than a decoration, and cutting a molecule in half leaves no
    recognisable parent to regrow onto. Ordered by (anchor index, first removed index), ascending,
    for the same reason ``enumerate_anchors`` is: the harness is already choosing where to grow and
    must not also choose well, or the policy becomes a second undeclared model.
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    n = mol.GetNumAtoms()
    out: List[Tuple[int, Tuple[int, ...]]] = []
    for bond in mol.GetBonds():
        if bond.IsInRing():
            continue
        if bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        try:
            broken = Chem.FragmentOnBonds(mol, [bond.GetIdx()], addDummies=False)
            # asMols=False returns the atom-index tuples directly; `fragsMolAtomMapping` is only
            # populated for asMols=True, and passing it here silently left the list empty, which
            # is how the first attempt at this function enumerated nothing at all.
            frag_map = Chem.GetMolFrags(broken, asMols=False)
        except Exception:
            continue
        if len(frag_map) != 2:
            continue
        a, b = frag_map
        kept, removed = (a, b) if len(a) >= len(b) else (b, a)
        if len(removed) == 0 or len(kept) < 2:
            continue
        # the retained fragment must still be the recognisable parent, not half of it
        if len(removed) * 2 > n:
            continue
        anchor = i if i in kept else j
        out.append((int(anchor), tuple(int(x) for x in sorted(removed))))
    out.sort(key=lambda t: (t[0], t[1]))
    # ONE ANCHOR, ONE DELETION. A branching atom can carry more than one removable branch
    # (`Cc1ccc(C(=O)Nc2ccccc2)cc1` offers two at atom 5), and `anchor_atom_idx` is how a caller
    # names a choice, so the map from anchor to deletion has to be a function or two distinct
    # enumerated choices silently become one. The survivor is the FIRST in the ascending
    # (anchor, removed-indices) order already declared above -- index order, not a chemical
    # preference, for the reason given in the docstring. The alternatives are reachable by
    # passing `deleted_atom_indices` explicitly, and are not silently scored as the chosen one.
    seen_removed, seen_anchor, uniq = set(), set(), []
    for anchor, removed in out:
        if removed in seen_removed or anchor in seen_anchor:
            continue
        seen_removed.add(removed)
        seen_anchor.add(anchor)
        uniq.append((anchor, removed))
    return uniq[:max_choices]


def embed_3d(smiles: str, out_sdf: str, *, seed: int = 20261224) -> Tuple[bool, str]:
    """Write a single ETKDG conformer of ``smiles`` to ``out_sdf``, IN AN ARBITRARY FRAME.

    One conformer from a fixed seed, not the best of many: picking a conformer by energy would make
    the structural baselines' input depend on a search this harness never declared.

    NOT FOR DELETE OR DIFFLEOP, AND NO LONGER USED BY EITHER. This function was the whole of
    reviewer item 9: RDKit embeds about the origin, both methods build their protein-ligand
    representation from 3D coordinates, and a pocket is in its crystal frame tens to hundreds of
    angstroms away, so the ligand occupied no pocket at all and the output looked like chemistry
    without being any. The adapters now take the parent's coordinates from the verified complex
    (``StructureAssets.parent_ligand_sdf``) and check occupancy before returning a bundle. This is
    kept because a frameless conformer is still the right input for a method that needs no pocket,
    and because the tests use it to prove the occupancy check can fail.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False, "parent_unparseable"
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        return False, "embedding_failed"
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=400)
    except Exception:
        pass                       # an unoptimised conformer is still a conformer; recorded by caller
    os.makedirs(os.path.dirname(os.path.abspath(out_sdf)), exist_ok=True)
    w = Chem.SDWriter(out_sdf)
    w.write(mol)
    w.close()
    return True, ""


# =============================================================================================
# Base adapter
# =============================================================================================

class StructureBaselineAdapter:
    """Shared contract: applicability, input construction, command, output parsing.

    ``run`` is deliberately not implemented. An adapter that silently fell back to returning
    nothing when no GPU was present would make "the model generated no molecules" and "the model
    was never executed" the same row in a results table.
    """

    #: The upstream method, for the registry and the literature row. NOT the scored identity.
    base_id: str = ""
    #: How the anchor was obtained. Part of the scored identity because it is part of what the
    #: method IS here: supplying an anchor supplies part of the answer, so a run with harness
    #: anchors and a run with the paper's own retained fragment are two different systems.
    anchor_policy_id: str = "enumerated_anchors"
    repo: RepoProvenance
    checkpoints: Sequence[CheckpointProvenance] = ()
    requires_gpu: bool = True

    @property
    def anchor_policy_claims_enumeration(self) -> bool:
        """Does this adapter's SCORED ID assert that something is enumerated?

        If it does, a different choice must change the command or the input bytes. That is
        checkable rather than merely documented, and it is the invariant reviewer item 8 reduces
        to: an id may not advertise a capability the code does not have.
        """
        return self.anchor_policy_id in ENUMERATING_POLICIES

    @property
    def policy_disclosure(self) -> str:
        """The sentence that travels with every candidate under THIS policy."""
        return policy_disclosure(self.anchor_policy_id)

    def enumerate_policy_choices(self, parent_smiles: str) -> List[int]:
        """The choices this adapter's policy offers, as values accepted by ``anchor_atom_idx``.

        Defined per policy rather than globally, because `enumerated_anchors` (Diffleop: an atom
        index the method receives) and `enumerated_deletions` (Delete: which branch is removed)
        enumerate different things and only happen to be labelled with an atom index.
        """
        raise NotImplementedError

    @property
    def id(self) -> str:
        """The SCORED identity: upstream method plus the input policy this harness imposed.

        Composed, never hand-typed. `base-lm` made the disclosure unloseable in the manifest, but a
        reader scans `method_id` first and the manifest second, so the qualifier belongs in the id
        itself. Deriving it from `anchor_policy_id` means the id and the disclosure cannot drift:
        change the policy and the id changes with it, which is exactly what should happen, because
        an adapter given real anchors from the source record is no longer this system.
        """
        return f"{self.base_id}+{self.anchor_policy_id}" if self.anchor_policy_id else self.base_id

    def applicability(self, query, assets: StructureAssets) -> Applicability:
        raise NotImplementedError

    def build_inputs(self, query, assets: StructureAssets, workdir: str) -> dict:
        raise NotImplementedError

    def command(self, bundle: dict) -> List[str]:
        raise NotImplementedError

    def parse_outputs(self, outdir: str, *, anchor_atom_idx: Optional[int] = None,
                      ) -> List[GeneratedMolecule]:
        """Collect candidates from whatever SDF files the run left behind.

        Found by RECURSIVE GLOB, never by reconstructing the filename the script was expected to
        write. Delete builds its combined filename as ``frag_fn[:-3] + '_' + ckpt_name + '.sdf'``,
        which leaves a trailing dot ('2VT4_frag._delete.sdf'); it writes its per-molecule files into
        a directory named after the CHECKPOINT while accepting a ``--SDF_dirname`` argument it then
        ignores; and the whole write block sits inside a bare ``except:`` that prints and continues.
        A parser that predicted the path would report zero molecules for a successful run, and a
        silent write failure would be indistinguishable from a model that generated nothing.
        """
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")

        files = sorted(glob.glob(os.path.join(outdir, "**", "*.sdf"), recursive=True))
        out: List[GeneratedMolecule] = []
        seen = set()
        for path in files:
            try:
                supp = Chem.SDMolSupplier(path, sanitize=True)
            except Exception:
                continue
            for i, mol in enumerate(supp):
                if mol is None:
                    # A molecule the generator wrote and RDKit cannot read is a RESULT, not a gap:
                    # recorded so the denominator keeps it.
                    out.append(GeneratedMolecule(
                        smiles="", source_file=path, index=i, method=self.id,
                        anchor_atom_idx=anchor_atom_idx,
                        policy_disclosure=self.policy_disclosure,
                        note="unparseable_record"))
                    continue
                try:
                    smi = Chem.MolToSmiles(mol, isomericSmiles=True)
                except Exception:
                    smi = ""
                if not smi:
                    out.append(GeneratedMolecule(
                        smiles="", source_file=path, index=i, method=self.id,
                        anchor_atom_idx=anchor_atom_idx,
                        policy_disclosure=self.policy_disclosure,
                        note="unserialisable_record"))
                    continue
                # Delete writes every molecule TWICE -- once into the combined SDF and once into a
                # per-molecule file. Deduplicated here by structure, or the method's output count
                # is double its generation count.
                if smi in seen:
                    continue
                seen.add(smi)
                out.append(GeneratedMolecule(
                    smiles=smi, source_file=path, index=i, method=self.id,
                    anchor_atom_idx=anchor_atom_idx,
                    policy_disclosure=self.policy_disclosure))
        return out

    def run(self, bundle: dict, *, runner: Optional[Callable[[List[str]], int]] = None) -> int:
        """Execute, only through an injected runner.

        The seam exists so the interface can be tested on CPU without the sentence "we ran Delete"
        ever becoming true by accident.
        """
        if runner is None:
            raise RuntimeError(
                f"{self.id}: no runner supplied. This adapter does not execute inference itself; "
                f"{self.id} requires a GPU and an upstream environment. Interface and parsing are "
                "testable on CPU; the method is not.")
        return runner(self.command(bundle))

    def provenance(self) -> dict:
        return {
            "id": self.id,
            "base_id": self.base_id,
            "anchor_policy_id": self.anchor_policy_id,
            "repo": dict(self.repo.__dict__),
            "checkpoints": [c.as_dict() for c in self.checkpoints],
            "staging_dir": CHECKPOINT_STAGING,
            "requires_gpu": self.requires_gpu,
            "anchor_policy": self.policy_disclosure,
            "anchor_policy_claims_enumeration": self.anchor_policy_claims_enumeration,
            "requires_pocket_frame": True,
            "frame_thresholds": {
                "max_centroid_distance_A": MAX_CENTROID_DISTANCE_A,
                "max_contact_distance_A": MAX_CONTACT_DISTANCE_A,
                "min_contact_distance_A": MIN_CONTACT_DISTANCE_A,
            },
        }


# =============================================================================================
# Delete
# =============================================================================================

class DeleteAdapter(StructureBaselineAdapter):
    """OdinZhang/Delete -- deletion-and-regrowth in a pocket surface.

    The binding constraint is not the GPU, it is the `.ply`. Delete does not read a PDB: it reads a
    MaSIF surface mesh, produced by MSMS, APBS, pdb2pqr and pymesh2. None of those is a pip
    dependency and pymesh2 is conda-only. A pocket PDB alone does not make a query applicable to
    Delete, which is why ``pocket_ply`` is a separate field rather than something derived from
    ``pocket_pdb`` on demand. The pocket PDB is ALSO required, as the frame of record: the mesh
    carries vertices rather than atoms, and the occupancy check against real atoms is the stricter
    of the two.

    ANCHOR POLICY. Delete takes no anchor argument -- verified against `delete.py` at ba576938,
    whose complete argparse surface is listed in the module docstring. The policy therefore names
    what actually varies:

      * ``enumerated_deletions`` (default) -- the choice is WHICH TERMINAL SUBSTITUENT IS DELETED,
        and the retained fragment is what reaches `--frag_path`. A different choice is a different
        molecular input.
      * ``native_fragment`` -- the parent goes over whole, Delete regrows where it likes, and no
        anchor is recorded.

    ``enumerated_anchors`` is REFUSED by name. It described a per-atom anchor this method cannot
    be given, and under it the chosen anchor changed neither the command nor the input (reviewer
    item 8).
    """

    base_id = "delete"
    repo = DELETE_REPO
    checkpoints = DELETE_CHECKPOINTS
    requires_gpu = True

    VALID_POLICIES = ("enumerated_deletions", "native_fragment", "source_record_anchor")

    def __init__(self, anchor_policy_id: str = "enumerated_deletions"):
        if anchor_policy_id == "enumerated_anchors":
            raise ValueError(
                "delete: 'enumerated_anchors' claims a per-atom growth anchor, and Delete has no "
                "anchor argument at all -- its argparse surface is config/device/check_point/"
                "outdir/suboutdir/SDF_dirname/sdf_filename/surf_path/frag_path/ligand_file/"
                "protein_file (OdinZhang/Delete@ba576938). Under that id the chosen anchor changed "
                "neither the command nor the molecular input, so the id overstated what varied. "
                "Use 'enumerated_deletions' (the choice is which substituent is deleted; the "
                "retained fragment reaches --frag_path) or 'native_fragment' (the parent goes over "
                "whole and no anchor is claimed).")
        if anchor_policy_id not in self.VALID_POLICIES:
            raise ValueError(f"delete: anchor_policy_id must be one of {self.VALID_POLICIES}")
        self.anchor_policy_id = anchor_policy_id

    # ---- what varies -------------------------------------------------------------------

    def enumerate_policy_choices(self, parent_smiles: str) -> List[int]:
        """Anchor atoms, each standing for the deletion of the branch hanging off it."""
        if self.anchor_policy_id != "enumerated_deletions":
            return []
        return [anchor for anchor, _ in enumerate_deletable_substituents(parent_smiles)]

    def _deletion_for(self, parent_smiles: str, anchor: Optional[int]) -> Tuple[int, Tuple[int, ...]]:
        choices = enumerate_deletable_substituents(parent_smiles)
        if not choices:
            raise ValueError("delete: no deletable terminal substituent on this parent")
        if anchor is None:
            return choices[0]
        for a, removed in choices:
            if a == anchor:
                return a, removed
        raise ValueError(
            f"delete: anchor {anchor} is not an enumerated deletion anchor "
            f"{[a for a, _ in choices]}")

    # ---- applicability -----------------------------------------------------------------

    def applicability(self, query, assets: StructureAssets) -> Applicability:
        missing, notes = [], []
        parent = getattr(query, "parent_smiles", None)
        if not parent:
            missing.append("parent_smiles")
        if not assets.exists("pocket_ply"):
            missing.append("pocket_ply (MaSIF surface mesh; MSMS+APBS+pdb2pqr+pymesh2 toolchain)")
        if not assets.exists("pocket_pdb"):
            missing.append("pocket_pdb (the frame of record the surface mesh was built from)")
        if not assets.exists("parent_ligand_sdf"):
            missing.append(
                "parent_ligand_sdf (the parent's coordinates in the pocket's frame, from the "
                "verified complex). Without it there is no frame; an ETKDG conformer is embedded "
                "about the origin and occupies no pocket -- reviewer item 9")
        if parent and self.anchor_policy_id == "enumerated_deletions" \
                and not enumerate_deletable_substituents(parent):
            missing.append("no deletable terminal substituent: nothing to delete and regrow")
        notes.append(self.policy_disclosure)
        notes.append("the conformer is the VERIFIED COMPLEX's ligand, in the pocket frame, as the "
                     "paper uses; occupancy is measured before inference")
        return Applicability(ok=not missing, missing=missing, notes=notes)

    # ---- inputs ------------------------------------------------------------------------

    def build_inputs(self, query, assets: StructureAssets, workdir: str,
                     *, anchor_atom_idx: Optional[int] = None,
                     checkpoint_path: Optional[str] = None) -> dict:
        app = self.applicability(query, assets)
        if not app.ok:
            raise ValueError(f"delete: query not applicable: {app.missing}")

        os.makedirs(workdir, exist_ok=True)
        frag_sdf = os.path.join(workdir, f"{query.query_id}_frag.sdf")

        if self.anchor_policy_id == "native_fragment":
            anchor: Optional[int] = None
            removed: Tuple[int, ...] = ()
            mapping = write_in_parent_atom_order(
                query.parent_smiles, assets.parent_ligand_sdf, frag_sdf)
        else:
            anchor, removed = self._deletion_for(query.parent_smiles, anchor_atom_idx)
            from rdkit import Chem
            n = Chem.MolFromSmiles(query.parent_smiles).GetNumAtoms()
            keep = [i for i in range(n) if i not in set(removed)]
            mapping = write_in_parent_atom_order(
                query.parent_smiles, assets.parent_ligand_sdf, frag_sdf, keep_atoms=keep)

        occ = verify_pocket_occupancy(frag_sdf, assets.pocket_pdb, pocket_ply=assets.pocket_ply)
        if not occ.ok:
            raise FrameError(
                f"delete/{query.query_id}: the retained fragment does not occupy the pocket, so "
                f"no inference will be run: {'; '.join(occ.failures)}. Measured {occ.as_dict()}")
        mesh = verify_pocket_occupancy(frag_sdf, None, pocket_ply=assets.pocket_ply)

        return {
            "method": self.id,
            "query_id": query.query_id,
            "frag_path": frag_sdf,
            "surf_path": assets.pocket_ply,
            "pocket_pdb": assets.pocket_pdb,
            "check_point": checkpoint_path or os.path.join(CHECKPOINT_STAGING, "delete", "delete.pt"),
            "outdir": os.path.join(workdir, "outputs"),
            "suboutdir": query.query_id,
            "anchor_atom_idx": anchor,
            "deleted_atom_indices": list(removed),
            "anchor_policy": self.policy_disclosure,
            "anchor_policy_id": self.anchor_policy_id,
            "atom_mapping": mapping,
            "occupancy": occ.as_dict(),
            # Recorded separately: an unreadable mesh is a MISSING check, not a passed one, and
            # a mesh built from a different structure than pocket_pdb would show up here.
            "occupancy_vs_surface_mesh": mesh.as_dict(),
        }

    def command(self, bundle: dict) -> List[str]:
        return [
            "python", "-u", "delete.py",
            "--surf_path", bundle["surf_path"],
            "--frag_path", bundle["frag_path"],
            # Passed explicitly: the script's default './ckpt/val_53.pt' does not exist in a fresh
            # clone, and torch.load's failure on it names the path and nothing else.
            "--check_point", bundle["check_point"],
            "--outdir", bundle["outdir"],
            "--suboutdir", bundle["suboutdir"],
            "--device", "cuda",
        ]


# =============================================================================================
# Diffleop
# =============================================================================================

class DiffleopAdapter(StructureBaselineAdapter):
    """biomed-AI/Diffleop -- affinity-guided diffusion for decoration and linking.

    Two checkpoints, two tasks, and they are not interchangeable: ``dec`` decorates a scaffold,
    ``linker`` joins fragments. The files are byte-identical in SIZE, so the mode must be carried
    explicitly rather than inferred from whatever got staged.

    Unlike Delete, Diffleop's anchor DOES reach the model: upstream places twenty masked atoms at
    `retain_pos[anchor_id_given_1]` and sets `anchor_feature[anchor_id_given_1] = 1`
    (`utils/data_leop.py::parse_sdf_file_leo_for_case` at 186aa0a5). That index is read from the
    supplied SDF with `removeHs=True`, which is why ``write_in_parent_atom_order`` constructs and
    then re-checks the heavy-atom order instead of assuming it survives.
    """

    base_id = "diffleop"
    repo = DIFFLEOP_REPO
    checkpoints = DIFFLEOP_CHECKPOINTS
    requires_gpu = True

    VALID_TYPES = ("dec", "linker")
    VALID_POLICIES = ("enumerated_anchors", "source_record_anchor")

    def __init__(self, task_type: str = "dec", anchor_policy_id: str = "enumerated_anchors"):
        if task_type not in self.VALID_TYPES:
            raise ValueError(f"diffleop task_type must be one of {self.VALID_TYPES}")
        if anchor_policy_id not in self.VALID_POLICIES:
            raise ValueError(f"diffleop: anchor_policy_id must be one of {self.VALID_POLICIES}")
        self.task_type = task_type
        self.anchor_policy_id = anchor_policy_id

    def enumerate_policy_choices(self, parent_smiles: str) -> List[int]:
        if self.anchor_policy_id != "enumerated_anchors":
            return []
        return enumerate_anchors(parent_smiles)

    def applicability(self, query, assets: StructureAssets) -> Applicability:
        missing, notes = [], []
        parent = getattr(query, "parent_smiles", None)
        if not parent:
            missing.append("parent_smiles")
        if not assets.exists("pocket_pdb"):
            missing.append("pocket_pdb")
        if not assets.exists("parent_ligand_sdf"):
            missing.append(
                "parent_ligand_sdf (the parent's coordinates in the pocket's frame, from the "
                "verified complex). Diffleop builds its protein-ligand graph from 3D coordinates, "
                "so a ligand in another frame has no pocket neighbours -- reviewer item 9")
        if parent and not enumerate_anchors(parent):
            missing.append("no anchor atom: every heavy atom is fully substituted")
        if self.task_type == "linker":
            notes.append("linker mode expects TWO fragments to join; a single parent is a "
                         "decoration query and belongs to the 'dec' checkpoint")
        notes.append(self.policy_disclosure)
        notes.append("the conformer is the VERIFIED COMPLEX's ligand, in the pocket frame, as the "
                     "paper uses; occupancy is measured before inference")
        return Applicability(ok=not missing, missing=missing, notes=notes)

    def build_inputs(self, query, assets: StructureAssets, workdir: str,
                     *, anchor_atom_idx: Optional[int] = None,
                     config_path: str = "configs/sampling_dec_for_case.yml",
                     checkpoint_path: Optional[str] = None) -> dict:
        app = self.applicability(query, assets)
        if not app.ok:
            raise ValueError(f"diffleop: query not applicable: {app.missing}")
        anchors = enumerate_anchors(query.parent_smiles)
        anchor = anchor_atom_idx if anchor_atom_idx is not None else anchors[0]
        if anchor not in anchors:
            raise ValueError(f"diffleop: anchor {anchor} is not an enumerated anchor {anchors}")

        os.makedirs(workdir, exist_ok=True)
        lig_sdf = os.path.join(workdir, f"{query.query_id}_retain.sdf")
        mapping = write_in_parent_atom_order(
            query.parent_smiles, assets.parent_ligand_sdf, lig_sdf)

        occ = verify_pocket_occupancy(lig_sdf, assets.pocket_pdb)
        if not occ.ok:
            raise FrameError(
                f"diffleop/{query.query_id}: the ligand does not occupy the pocket, so no "
                f"inference will be run: {'; '.join(occ.failures)}. Measured {occ.as_dict()}")

        # The anchor is an index into the molecule upstream parses with removeHs=True. The written
        # SDF is in parent heavy-atom order and that has been re-checked, so the parent index is
        # the index upstream will use -- stated here as a mapping lookup rather than an identity
        # taken on trust, because an off-by-one grows the molecule at the wrong atom silently.
        sdf_anchor = mapping["parent_to_sdf"][anchor]
        if not 0 <= sdf_anchor < mapping["n_heavy_atoms"]:
            raise FrameError(
                f"diffleop: anchor {anchor} maps to SDF index {sdf_anchor}, outside the "
                f"{mapping['n_heavy_atoms']} heavy atoms upstream will read")

        ckpt_name = "diffleop_dec.pt" if self.task_type == "dec" else "diffleop_linker.pt"
        ckpt = checkpoint_path or os.path.join(CHECKPOINT_STAGING, "diffleop", ckpt_name)
        outdir_root = os.path.join(workdir, "outputs")
        config_name = os.path.splitext(os.path.basename(config_path))[0]
        return {
            "method": self.id,
            "query_id": query.query_id,
            "config": config_path,
            "type": self.task_type,
            "protein_filename": assets.pocket_pdb,
            "ligand_filename": lig_sdf,
            "data_id": 1,
            "anchor_id_given_1": sdf_anchor,
            "check_point": ckpt,
            #: What `--outdir` receives. Upstream then writes to
            #: `<outdir>/<config_name>_<data_id:03d>/sdf/<idx>/<i>.sdf`, and `parse_outputs` globs
            #: recursively, so `outdir` below is where the molecules land and `outdir_root` is
            #: what the command must be given. They were conflated before, and `--outdir` was not
            #: passed at all, so upstream wrote to './outputs' in its own working directory.
            "outdir_root": outdir_root,
            "outdir": os.path.join(outdir_root, "%s_%03d" % (config_name, 1), "sdf"),
            "anchor_atom_idx": anchor,
            "anchor_policy": self.policy_disclosure,
            "anchor_policy_id": self.anchor_policy_id,
            "atom_mapping": mapping,
            "occupancy": occ.as_dict(),
        }

    def command(self, bundle: dict) -> List[str]:
        return [
            "python", "-W", "ignore", "scripts/sample_for_case.py", bundle["config"],
            "-i", str(bundle["data_id"]),
            "--device", "cuda:0",
            "--type", bundle["type"],
            # REVIEWER ITEM 10. Upstream reads
            #   ckpt_path = args.ckpt_path if args.ckpt_path is not None else config.model.checkpoint
            # and `configs/sampling_dec_for_case.yml` sets `model.checkpoint: ./ckpt/diffleop_dec.pt`.
            # Without this flag the run loads the authors' relative path while the provenance
            # claims our checksummed staged file -- the method would be measured on weights nobody
            # recorded. Named explicitly, and asserted by test_10_*.
            "--ckpt_path", bundle["check_point"],
            # Same family: `--outdir` defaults to './outputs' relative to the upstream working
            # directory, so the parser would glob an empty tree for a successful run.
            "--outdir", bundle["outdir_root"],
            "--protein_filename", bundle["protein_filename"],
            "--ligand_filename", bundle["ligand_filename"],
            "--anchor_id_given_1", str(bundle["anchor_id_given_1"]),
        ]


#: Keyed by UPSTREAM id, because that is how a caller names a method. The scored id each one
#: produces is `<base>+<anchor_policy_id>`; see StructureBaselineAdapter.id.
ADAPTERS = {
    "delete": DeleteAdapter,
    "diffleop": DiffleopAdapter,
}


def provenance_report() -> dict:
    """Everything needed to retrieve these weights without trusting this repository."""
    return {
        "verified_on": "2026-12-24",
        "method": "GitHub API for repo metadata and revisions; Zenodo REST API for checkpoint "
                  "files, sizes and checksums. Sizes and md5s are the archives' own.",
        "delete": DeleteAdapter().provenance(),
        "diffleop": DiffleopAdapter().provenance(),
        "untested": ("No inference has been run. Neither checkpoint has been loaded and neither "
                     "model has produced a molecule. Input construction, applicability, command "
                     "construction and output parsing are tested on CPU against fixtures."),
    }
