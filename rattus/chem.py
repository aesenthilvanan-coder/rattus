"""Molecular representation: SMILES -> graph -> descriptors -> fingerprints.

Self-contained (no RDKit dependency) so that the organism model has no external
chemistry service in its critical path.  What is implemented here is a working
subset of standard cheminformatics:

* SMILES parser covering atoms, bracket atoms, charges, bonds, branches, ring
  closures and lower-case aromaticity,
* implicit-hydrogen assignment from organic-subset valences,
* ring perception by cycle basis over a spanning forest,
* Wildman-Crippen-style atom-typed logP and Ertl-style TPSA,
* Lipinski/Veber descriptors, basic-centre detection (the pharmacophore
  feature that matters most for aminergic GPCR recognition),
* hashed circular (Morgan/ECFP-like) fingerprints with Tanimoto similarity.

Descriptor methods are approximations of published schemes; the molecular
engine calibrates them against a reference set at load time and reports the
residual error rather than assuming they are exact.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

ORGANIC_SUBSET = {"B", "C", "N", "O", "P", "S", "F", "Cl", "Br", "I"}

DEFAULT_VALENCE = {
    "B": 3, "C": 4, "N": 3, "O": 2, "P": 3, "S": 2,
    "F": 1, "Cl": 1, "Br": 1, "I": 1, "H": 1,
}

ATOMIC_MASS = {
    "H": 1.008, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998,
    "Na": 22.990, "Mg": 24.305, "Si": 28.085, "P": 30.974, "S": 32.06,
    "Cl": 35.45, "K": 39.098, "Ca": 40.078, "Br": 79.904, "I": 126.904,
}

_ATOM_RE = re.compile(
    r"""
    (?P<bracket>\[
        (?P<iso>\d+)?
        (?P<sym>[A-Za-z][a-z]?|\*)
        (?P<chiral>@{1,2}(?:TH|AL|SP|TB|OH)?\d*)?
        (?P<hcount>H\d*)?
        (?P<charge>(?:\+{1,4}|-{1,4}|\+\d+|-\d+))?
        (?::(?P<cls>\d+))?
    \])
    | (?P<org>Cl|Br|[BCNOPSFI]|[bcnopsfi])
    """,
    re.VERBOSE,
)

BOND_ORDER = {"-": 1.0, "=": 2.0, "#": 3.0, "$": 4.0, ":": 1.5, "/": 1.0, "\\": 1.0}


class SmilesError(ValueError):
    pass


@dataclass
class Atom:
    idx: int
    symbol: str
    aromatic: bool = False
    charge: int = 0
    explicit_h: int | None = None
    implicit_h: int = 0
    in_ring: bool = False
    ring_sizes: list[int] = field(default_factory=list)

    @property
    def total_h(self) -> int:
        return (self.explicit_h if self.explicit_h is not None else self.implicit_h)

    @property
    def mass(self) -> float:
        return ATOMIC_MASS.get(self.symbol, 0.0) + 1.008 * self.total_h


@dataclass
class Bond:
    a: int
    b: int
    order: float
    aromatic: bool = False
    in_ring: bool = False


class Molecule:
    """A molecular graph with perceived rings and hydrogens."""

    def __init__(self, atoms: list[Atom], bonds: list[Bond], smiles: str = ""):
        self.atoms = atoms
        self.bonds = bonds
        self.smiles = smiles
        self.adj: list[list[tuple[int, Bond]]] = [[] for _ in atoms]
        for bd in bonds:
            self.adj[bd.a].append((bd.b, bd))
            self.adj[bd.b].append((bd.a, bd))
        self._perceive_rings()
        self._assign_hydrogens()

    # ---- construction ---------------------------------------------------
    @classmethod
    def from_smiles(cls, smiles: str) -> "Molecule":
        return parse_smiles(smiles)

    # ---- perception -----------------------------------------------------
    def _perceive_rings(self) -> None:
        n = len(self.atoms)
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        ring_bonds: list[Bond] = []
        for bd in self.bonds:
            ra, rb = find(bd.a), find(bd.b)
            if ra == rb:
                ring_bonds.append(bd)
            else:
                parent[ra] = rb
        # For each ring-closing bond, the shortest path between its ends in the
        # rest of the graph gives a ring; this is the standard smallest-set
        # approximation and is sufficient for descriptor work.
        self.rings: list[list[int]] = []
        for bd in ring_bonds:
            path = self._shortest_path(bd.a, bd.b, exclude=bd)
            if path:
                self.rings.append(path)
        for ring in self.rings:
            size = len(ring)
            for i in ring:
                self.atoms[i].ring_sizes.append(size)

        # Ring membership is decided by pruning terminal atoms until none are
        # left: whatever survives is the cyclic core, by definition.  Taking it
        # from the smallest-set-of-rings paths instead misses atoms whose ring
        # happened not to be the shortest path chosen for any ring-closing
        # bond, which for a fused bicyclic depends on the order the SMILES was
        # written in rather than on the molecule.
        degree = [len(self.adj[i]) for i in range(n)]
        alive = [True] * n
        changed = True
        while changed:
            changed = False
            for i in range(n):
                if alive[i] and degree[i] <= 1:
                    alive[i] = False
                    changed = True
                    for v, _ in self.adj[i]:
                        if alive[v]:
                            degree[v] -= 1
        for i in range(n):
            self.atoms[i].in_ring = alive[i]
        # A *bond* is cyclic iff it is not a bridge, which is not the same as
        # joining two cyclic atoms: biphenyl's central bond joins two ring
        # atoms and is freely rotatable.  Deleting the bond and asking whether
        # its ends are still connected is the definition.
        for b in self.bonds:
            b.in_ring = (alive[b.a] and alive[b.b]
                         and bool(self._shortest_path(b.a, b.b, exclude=b)))

    def _shortest_path(self, src: int, dst: int, exclude: Bond | None = None) -> list[int]:
        from collections import deque

        prev = {src: -1}
        q = deque([src])
        while q:
            u = q.popleft()
            if u == dst:
                break
            for v, bd in self.adj[u]:
                if bd is exclude or v in prev:
                    continue
                prev[v] = u
                q.append(v)
        if dst not in prev:
            return []
        path = [dst]
        while path[-1] != src:
            path.append(prev[path[-1]])
        return path

    def _assign_hydrogens(self) -> None:
        for at in self.atoms:
            if at.explicit_h is not None:
                continue
            if at.symbol not in DEFAULT_VALENCE:
                at.implicit_h = 0
                continue
            order_sum = 0.0
            for _, bd in self.adj[at.idx]:
                order_sum += bd.order
            val = DEFAULT_VALENCE[at.symbol]
            if at.symbol == "N" and at.charge == 1:
                val = 4
            elif at.symbol == "N" and at.charge == -1:
                val = 2
            elif at.symbol == "O" and at.charge == -1:
                val = 1
            elif at.symbol == "O" and at.charge == 1:
                val = 3
            elif at.symbol in ("S", "P"):
                # expand valence when the bond order sum demands it
                for cand in (DEFAULT_VALENCE[at.symbol], 4, 6):
                    if cand >= order_sum:
                        val = cand
                        break
            if at.aromatic:
                # aromatic ring atoms contribute ~1.5 per aromatic bond; count
                # the Kekule-equivalent instead
                arom_bonds = sum(1 for _, bd in self.adj[at.idx] if bd.aromatic)
                other = sum(bd.order for _, bd in self.adj[at.idx] if not bd.aromatic)
                order_sum = arom_bonds + 1 + other if arom_bonds >= 2 else order_sum
                if at.symbol == "N" and arom_bonds >= 2 and at.charge == 0:
                    order_sum = 3  # pyridine-type N carries no H
            at.implicit_h = max(0, int(round(val - order_sum)))

    # ---- queries --------------------------------------------------------
    def neighbors(self, i: int) -> list[int]:
        return [v for v, _ in self.adj[i]]

    def bond_between(self, i: int, j: int) -> Bond | None:
        for v, bd in self.adj[i]:
            if v == j:
                return bd
        return None

    def heavy_atoms(self) -> int:
        return len(self.atoms)

    def aromatic_rings(self) -> list[list[int]]:
        out = []
        for ring in self.rings:
            if all(self.atoms[i].aromatic for i in ring):
                out.append(ring)
        return out

    def degree(self, i: int) -> int:
        return len(self.adj[i])

    def has_double_to(self, i: int, sym: str) -> bool:
        return any(
            bd.order >= 2 and self.atoms[v].symbol == sym for v, bd in self.adj[i]
        )

    def __len__(self) -> int:
        return len(self.atoms)

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Molecule {self.smiles!r} atoms={len(self.atoms)} rings={len(self.rings)}>"


def parse_smiles(smiles: str) -> Molecule:
    s = smiles.strip()
    if not s:
        raise SmilesError("empty SMILES")
    if "." in s:
        # take the largest component (salt stripping)
        parts = sorted(s.split("."), key=len, reverse=True)
        s = parts[0]
    atoms: list[Atom] = []
    bonds: list[Bond] = []
    stack: list[int] = []
    ring_open: dict[int, tuple[int, float | None]] = {}
    prev: int | None = None
    pending_bond: float | None = None
    pending_aromatic = False
    i = 0
    n = len(s)

    def add_bond(a: int, b: int, order: float | None, aromatic: bool) -> None:
        if order is None:
            aro = atoms[a].aromatic and atoms[b].aromatic
            order = 1.5 if aro else 1.0
            aromatic = aro
        bonds.append(Bond(a, b, order, aromatic=aromatic or order == 1.5))

    while i < n:
        c = s[i]
        if c in "-=#$:/\\":
            pending_bond = BOND_ORDER[c]
            pending_aromatic = c == ":"
            i += 1
            continue
        if c == "(":
            if prev is None:
                raise SmilesError("branch opened before any atom")
            stack.append(prev)
            i += 1
            continue
        if c == ")":
            if not stack:
                raise SmilesError("unbalanced ')'")
            prev = stack.pop()
            i += 1
            continue
        if c == "%":
            m = re.match(r"%(\d{2})", s[i:])
            if not m:
                raise SmilesError("bad %nn ring bond")
            rnum = int(m.group(1))
            i += len(m.group(0))
            prev = _close_ring(atoms, bonds, ring_open, rnum, prev, pending_bond, add_bond)
            pending_bond, pending_aromatic = None, False
            continue
        if c.isdigit():
            rnum = int(c)
            i += 1
            prev = _close_ring(atoms, bonds, ring_open, rnum, prev, pending_bond, add_bond)
            pending_bond, pending_aromatic = None, False
            continue
        m = _ATOM_RE.match(s, i)
        if not m:
            raise SmilesError(f"cannot parse {s[i:i+10]!r} at position {i} of {smiles!r}")
        i = m.end()
        if m.group("org"):
            sym_raw = m.group("org")
            sym = sym_raw.capitalize() if len(sym_raw) > 1 else sym_raw
            aromatic = sym_raw[0].islower()
            at = Atom(len(atoms), sym.upper() if len(sym) == 1 else sym, aromatic=aromatic)
            at.symbol = sym.capitalize() if len(sym) == 2 else sym.upper()
        else:
            sym = m.group("sym")
            aromatic = sym[0].islower() and sym not in ("Cl", "Br")
            symbol = sym.capitalize() if len(sym) == 2 else sym.upper()
            hc = m.group("hcount")
            explicit_h = 0
            if hc:
                explicit_h = int(hc[1:]) if len(hc) > 1 else 1
            chg = m.group("charge")
            charge = 0
            if chg:
                if chg[0] == "+":
                    charge = int(chg[1:]) if chg[1:].isdigit() else len(chg)
                else:
                    charge = -(int(chg[1:]) if chg[1:].isdigit() else len(chg))
            at = Atom(len(atoms), symbol, aromatic=aromatic, charge=charge,
                      explicit_h=explicit_h)
        atoms.append(at)
        if prev is not None:
            add_bond(prev, at.idx, pending_bond, pending_aromatic)
        prev = at.idx
        pending_bond, pending_aromatic = None, False

    if ring_open:
        raise SmilesError(f"unclosed ring bond(s): {sorted(ring_open)}")
    if stack:
        raise SmilesError("unbalanced '('")
    return Molecule(atoms, bonds, smiles=smiles)


def _close_ring(atoms, bonds, ring_open, rnum, prev, pending_bond, add_bond):
    if prev is None:
        raise SmilesError("ring bond before any atom")
    if rnum in ring_open:
        other, order = ring_open.pop(rnum)
        add_bond(other, prev, pending_bond or order, False)
    else:
        ring_open[rnum] = (prev, pending_bond)
    return prev


# ---------------------------------------------------------------------------
# descriptors
# ---------------------------------------------------------------------------

# Reduced Wildman-Crippen atom-type logP contributions.  Types are collapsed
# relative to the published 68-type scheme; the molecular engine applies a
# fitted affine correction on top (see MolecularEngine.calibrate).
_CRIPPEN = {
    "C.sp3": 0.1441, "C.sp3.het": -0.2035, "C.sp2": 0.1551, "C.sp2.het": -0.2783,
    "C.ar": 0.1581, "C.ar.het": 0.2955, "C.carbonyl": -0.0967, "C.nitrile": 0.0017,
    "N.prim": -1.019, "N.sec": -0.7096, "N.tert": -1.027, "N.quart": -0.5188,
    "N.ar": -0.3239, "N.amide": -0.4458, "N.nitro": 0.2887, "N.cation": -1.950,
    "O.hydroxyl": -0.2893, "O.ether": 0.1552, "O.carbonyl": -0.3339,
    "O.acid": -0.1526, "O.ar": 0.1129, "O.anion": -1.326,
    "S.thioether": 0.6482, "S.aromatic": 0.6237, "S.oxide": -0.0024,
    "P": 0.8612, "F": 0.4202, "Cl": 0.6895, "Br": 0.8456, "I": 0.8857,
    "H.C": 0.1230, "H.het": -0.2677, "H.acid": 0.2980, "other": 0.0,
}

# Ertl topological polar surface area contributions (A^2) by atom environment.
_TPSA = {
    "N.prim": 26.02, "N.sec": 12.03, "N.tert": 3.24, "N.quart": 0.0,
    "N.ar": 12.89, "N.ar.h": 15.79, "N.amide": 12.03, "N.nitro": 11.68,
    "N.cation": 4.36, "N.nitrile": 23.79,
    "O.hydroxyl": 20.23, "O.ether": 9.23, "O.carbonyl": 17.07,
    "O.acid": 20.23, "O.ar": 13.14, "O.anion": 23.06,
    "S.thioether": 25.30, "S.aromatic": 28.24, "S.oxide": 32.09,
    "P": 13.59,
}

# pKa heuristics for ionisable centres (for fraction-ionised at pH 7.4).
_BASIC_PKA = {"amine.prim": 10.6, "amine.sec": 10.8, "amine.tert": 9.8,
              "amine.aryl": 4.6, "pyridine": 5.2, "imidazole": 6.9,
              "guanidine": 12.5, "amidine": 11.0, "aryl_amidine": 7.0,
              "imine": 5.0}
_ACID_PKA = {"carboxylic": 4.2, "phenol": 9.9, "sulfonamide": 10.1,
             "tetrazole": 4.9, "sulfonic": -1.0}


def _c_type(mol: Molecule, a: Atom) -> str:
    het = any(mol.atoms[v].symbol in ("N", "O", "S", "P", "F", "Cl", "Br", "I")
              for v in mol.neighbors(a.idx))
    if a.aromatic:
        return "C.ar.het" if het else "C.ar"
    if any(bd.order >= 3 for _, bd in mol.adj[a.idx]):
        return "C.nitrile"
    if mol.has_double_to(a.idx, "O") or mol.has_double_to(a.idx, "S"):
        return "C.carbonyl"
    if any(bd.order == 2 for _, bd in mol.adj[a.idx]):
        return "C.sp2.het" if het else "C.sp2"
    return "C.sp3.het" if het else "C.sp3"


def _n_type(mol: Molecule, a: Atom) -> str:
    nbrs = mol.neighbors(a.idx)
    heavy = len(nbrs)
    if a.charge > 0:
        return "N.cation" if heavy >= 4 or a.total_h else "N.quart"
    if a.aromatic:
        return "N.ar.h" if a.total_h else "N.ar"
    if any(bd.order >= 3 for _, bd in mol.adj[a.idx]):
        return "N.nitrile"
    # nitro
    o_doubles = sum(1 for v in nbrs if mol.atoms[v].symbol == "O")
    if o_doubles >= 2:
        return "N.nitro"
    # amide / sulfonamide: N attached to C=O or S=O
    for v in nbrs:
        nb = mol.atoms[v]
        if nb.symbol == "C" and mol.has_double_to(v, "O"):
            return "N.amide"
        if nb.symbol == "S" and mol.has_double_to(v, "O"):
            return "N.amide"
    if heavy >= 3:
        return "N.tert"
    if heavy == 2:
        return "N.sec"
    return "N.prim"


def _o_type(mol: Molecule, a: Atom) -> str:
    if a.charge < 0:
        return "O.anion"
    if a.aromatic:
        return "O.ar"
    nbrs = mol.neighbors(a.idx)
    for _, bd in mol.adj[a.idx]:
        if bd.order >= 2:
            return "O.carbonyl"
    if a.total_h:
        for v in nbrs:
            if mol.atoms[v].symbol == "C" and mol.has_double_to(v, "O"):
                return "O.acid"
        return "O.hydroxyl"
    return "O.ether"


def _s_type(mol: Molecule, a: Atom) -> str:
    if a.aromatic:
        return "S.aromatic"
    if mol.has_double_to(a.idx, "O"):
        return "S.oxide"
    return "S.thioether"


def tpsa_contribution(mol: Molecule, a: Atom) -> float:
    """Ertl-style polar surface contribution, resolved by degree and H count.

    Degree matters: a tertiary aromatic nitrogen contributes 4.41 A^2 while an
    unsubstituted pyridine nitrogen contributes 12.89, and collapsing the two
    inflates the polar surface of methylated heterocycles.
    """
    h = a.total_h
    deg = mol.degree(a.idx)
    sym = a.symbol
    if sym == "N":
        if a.charge > 0:
            return {0: 0.0, 1: 4.44, 2: 13.97, 3: 23.85, 4: 27.64}.get(h, 0.0)
        if a.aromatic:
            if h >= 1:
                return 15.79
            return 4.41 if deg >= 3 else 12.89
        if h == 0:
            return 3.24 if deg >= 3 else (12.36 if deg == 2 else 23.79)
        if h == 1:
            return 12.03 if deg >= 2 else 23.85
        return 26.02
    if sym == "O":
        if a.charge < 0:
            return 23.06
        if a.aromatic:
            return 13.14
        if h >= 1:
            return 20.23
        return 17.07 if any(bd.order >= 2 for _, bd in mol.adj[a.idx]) else 9.23
    if sym == "S":
        if a.aromatic:
            return 28.24
        n_dbl = sum(1 for _, bd in mol.adj[a.idx] if bd.order >= 2)
        if n_dbl >= 2:
            return 8.38
        if n_dbl == 1:
            return 32.09
        return 38.80 if h else 25.30
    if sym == "P":
        return 13.59 if any(bd.order >= 2 for _, bd in mol.adj[a.idx]) else 13.59
    return 0.0


def atom_types(mol: Molecule) -> list[str]:
    out = []
    for a in mol.atoms:
        if a.symbol == "C":
            out.append(_c_type(mol, a))
        elif a.symbol == "N":
            t = _n_type(mol, a)
            out.append(t)
        elif a.symbol == "O":
            out.append(_o_type(mol, a))
        elif a.symbol == "S":
            out.append(_s_type(mol, a))
        elif a.symbol in ("F", "Cl", "Br", "I", "P"):
            out.append(a.symbol)
        else:
            out.append("other")
    return out


def basic_centres(mol: Molecule) -> list[tuple[int, str, float]]:
    """Ionisable basic nitrogens with an assigned pKa.

    The protonatable amine is the recognition anchor for monoamine receptors
    and transporters, so it is detected explicitly rather than left implicit
    in a fingerprint.
    """
    out = []
    for a in mol.atoms:
        if a.symbol != "N":
            continue
        t = _n_type(mol, a)
        if t in ("N.amide", "N.nitro", "N.nitrile"):
            continue
        nbrs = mol.neighbors(a.idx)
        aryl = any(mol.atoms[v].aromatic for v in nbrs)
        # an sp2 imine nitrogen is weakly basic, unlike an sp3 amine
        imine = (not a.aromatic) and any(
            bd.order >= 2 and mol.atoms[v].symbol == "C" for v, bd in mol.adj[a.idx]
        )
        if imine:
            n_on_c = 0
            for v, bd in mol.adj[a.idx]:
                if bd.order >= 2 and mol.atoms[v].symbol == "C":
                    n_on_c = sum(1 for w in mol.neighbors(v) if mol.atoms[w].symbol == "N")
            if n_on_c < 2:
                out.append((a.idx, "imine", _BASIC_PKA["imine"]))
                continue
        if a.aromatic:
            size = a.ring_sizes[0] if a.ring_sizes else 6
            if a.total_h:
                continue  # pyrrole-type: not basic
            key = "imidazole" if size == 5 else "pyridine"
        elif t == "N.tert":
            key = "amine.aryl" if aryl else "amine.tert"
        elif t == "N.sec":
            key = "amine.aryl" if aryl else "amine.sec"
        elif t in ("N.prim",):
            key = "amine.aryl" if aryl else "amine.prim"
        elif t in ("N.cation", "N.quart"):
            key = "amine.tert"
        else:
            continue
        # guanidine / amidine override.  Conjugation to an aromatic system
        # removes most of the basicity gain, so an N-aryl amidine is treated as
        # weakly basic rather than as a free amidine.
        for v in nbrs:
            if mol.atoms[v].symbol == "C":
                n_count = sum(1 for w in mol.neighbors(v) if mol.atoms[w].symbol == "N")
                conj = any(mol.atoms[w].aromatic for w in mol.neighbors(v))
                if n_count >= 3 and mol.has_double_to(v, "N"):
                    key = "aryl_amidine" if conj else "guanidine"
                elif n_count >= 2 and mol.has_double_to(v, "N"):
                    key = "aryl_amidine" if conj else "amidine"
        out.append((a.idx, key, _BASIC_PKA[key]))
    return out


def acidic_centres(mol: Molecule) -> list[tuple[int, str, float]]:
    out = []
    for a in mol.atoms:
        if a.symbol == "O" and a.total_h:
            t = _o_type(mol, a)
            if t == "O.acid":
                out.append((a.idx, "carboxylic", _ACID_PKA["carboxylic"]))
            elif any(mol.atoms[v].aromatic for v in mol.neighbors(a.idx)):
                out.append((a.idx, "phenol", _ACID_PKA["phenol"]))
        if a.symbol == "N" and a.total_h and _n_type(mol, a) == "N.amide":
            for v in mol.neighbors(a.idx):
                if mol.atoms[v].symbol == "S":
                    out.append((a.idx, "sulfonamide", _ACID_PKA["sulfonamide"]))
                    break
    return out


def rotatable_bonds(mol: Molecule) -> int:
    count = 0
    for bd in mol.bonds:
        if bd.order != 1.0 or bd.in_ring or bd.aromatic:
            continue
        a, b = mol.atoms[bd.a], mol.atoms[bd.b]
        if mol.degree(a.idx) < 2 or mol.degree(b.idx) < 2:
            continue
        # exclude amide C-N
        if {a.symbol, b.symbol} == {"C", "N"}:
            c = a if a.symbol == "C" else b
            if mol.has_double_to(c.idx, "O"):
                continue
        count += 1
    return count


@dataclass
class Descriptors:
    smiles: str
    mw: float
    heavy_atoms: int
    logp_raw: float
    tpsa: float
    hbd: int
    hba: int
    rotb: int
    rings: int
    aromatic_rings: int
    formal_charge: int
    fraction_csp3: float
    n_basic: int
    strongest_base_pka: float | None
    strongest_acid_pka: float | None
    halogens: int
    mr: float  # molar refractivity surrogate

    def as_dict(self) -> dict[str, float]:
        d = {k: v for k, v in self.__dict__.items() if k != "smiles"}
        d["strongest_base_pka"] = self.strongest_base_pka or 0.0
        d["strongest_acid_pka"] = self.strongest_acid_pka or 14.0
        return d


def descriptors(mol: Molecule) -> Descriptors:
    types = atom_types(mol)
    logp = 0.0
    tpsa = 0.0
    mw = 0.0
    hbd = 0
    hba = 0
    halogens = 0
    csp3 = 0
    carbons = 0
    mr = 0.0
    for a, t in zip(mol.atoms, types):
        logp += _CRIPPEN.get(t, 0.0)
        mw += a.mass
        mr += 2.5 * ATOMIC_MASS.get(a.symbol, 12.0) / 12.0
        if a.symbol == "C":
            carbons += 1
            if t.startswith("C.sp3"):
                csp3 += 1
        if a.symbol in ("F", "Cl", "Br", "I"):
            halogens += 1
        tpsa += tpsa_contribution(mol, a)
        nh = a.total_h
        if nh:
            if a.symbol in ("N", "O", "S"):
                hbd += nh
                logp += nh * (_CRIPPEN["H.acid"] if t in ("O.acid",) else _CRIPPEN["H.het"])
            else:
                logp += nh * _CRIPPEN["H.C"]
        if a.symbol in ("N", "O") and t not in ("N.amide", "N.nitro", "N.quart"):
            hba += 1
    bases = basic_centres(mol)
    acids = acidic_centres(mol)
    return Descriptors(
        smiles=mol.smiles,
        mw=mw,
        heavy_atoms=len(mol.atoms),
        logp_raw=logp,
        tpsa=tpsa,
        hbd=hbd,
        hba=hba,
        rotb=rotatable_bonds(mol),
        rings=len(mol.rings),
        aromatic_rings=len(mol.aromatic_rings()),
        formal_charge=sum(a.charge for a in mol.atoms),
        fraction_csp3=(csp3 / carbons) if carbons else 0.0,
        n_basic=len(bases),
        strongest_base_pka=max((p for _, _, p in bases), default=None),
        strongest_acid_pka=min((p for _, _, p in acids), default=None),
        halogens=halogens,
        mr=mr,
    )


# ---------------------------------------------------------------------------
# fingerprints
# ---------------------------------------------------------------------------

FP_BITS = 2048


def morgan_fingerprint(mol: Molecule, radius: int = 2, bits: int = FP_BITS) -> np.ndarray:
    """Hashed circular fingerprint (ECFP-style) as a uint8 bit vector."""
    types = atom_types(mol)
    ids = []
    for a, t in zip(mol.atoms, types):
        inv = (a.symbol, mol.degree(a.idx), a.total_h, a.charge, a.aromatic,
               a.in_ring, t)
        ids.append(hash(inv) & 0xFFFFFFFF)
    fp = np.zeros(bits, dtype=np.uint8)
    for i in ids:
        fp[i % bits] = 1
    cur = ids
    for _ in range(radius):
        nxt = []
        for a in mol.atoms:
            env = sorted((int(bd.order * 2), cur[v]) for v, bd in mol.adj[a.idx])
            h = hash((cur[a.idx], tuple(env))) & 0xFFFFFFFF
            nxt.append(h)
            fp[h % bits] = 1
        cur = nxt
    return fp


def tanimoto(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.bitwise_and(a, b).sum())
    union = int(np.bitwise_or(a, b).sum())
    return inter / union if union else 0.0


def fraction_ionised_base(pka: float | None, ph: float = 7.4) -> float:
    if pka is None:
        return 0.0
    return 1.0 / (1.0 + 10 ** (ph - pka))


def fraction_neutral(desc: Descriptors, ph: float = 7.4) -> float:
    """Fraction of molecules uncharged at a given pH (governs membrane flux)."""
    fb = fraction_ionised_base(desc.strongest_base_pka, ph)
    fa = 0.0
    if desc.strongest_acid_pka is not None:
        fa = 1.0 / (1.0 + 10 ** (desc.strongest_acid_pka - ph))
    return max(1e-6, (1 - fb) * (1 - fa))


@dataclass
class Compound:
    """A registered intervention molecule with everything downstream needs."""

    name: str
    smiles: str
    mol: Molecule
    desc: Descriptors
    fp: np.ndarray
    logp: float          # calibrated
    logd74: float        # pH 7.4 distribution coefficient
    compound_id: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def mw(self) -> float:
        return self.desc.mw

    def summary(self) -> dict:
        return {
            "name": self.name,
            "compound_id": self.compound_id,
            "smiles": self.smiles,
            "mw": round(self.desc.mw, 2),
            "logP": round(self.logp, 2),
            "logD_7.4": round(self.logd74, 2),
            "tpsa": round(self.desc.tpsa, 1),
            "hbd": self.desc.hbd,
            "hba": self.desc.hba,
            "rot_bonds": self.desc.rotb,
            "aromatic_rings": self.desc.aromatic_rings,
            "basic_centres": self.desc.n_basic,
            "strongest_base_pKa": self.desc.strongest_base_pka,
            "fraction_neutral_pH7.4": round(fraction_neutral(self.desc), 4),
        }


def make_compound(name: str, smiles: str, *, logp_slope: float = 1.0,
                  logp_intercept: float = 0.0, meta: dict | None = None) -> Compound:
    mol = parse_smiles(smiles)
    d = descriptors(mol)
    logp = logp_slope * d.logp_raw + logp_intercept
    fn = fraction_neutral(d)
    logd = logp + math.log10(max(fn, 1e-6))
    return Compound(
        name=name, smiles=smiles, mol=mol, desc=d,
        fp=morgan_fingerprint(mol), logp=logp, logd74=logd, meta=dict(meta or {}),
    )
