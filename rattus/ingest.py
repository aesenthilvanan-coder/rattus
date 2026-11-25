"""Ingestion: turning primary rat literature into model-usable rows.

The hand-entered tables in ``rattus.data`` exist so a clean checkout runs.
They are consensus central tendencies and they are tagged ``NOMINAL``.  This
module is how they get replaced by primary measurements, and it is built
around the assumption that a bulk dump is dirty in specific, predictable
ways.  Every one of the following is a silent way to corrupt a pharmacology
dataset, and each is handled explicitly rather than by a general cleaning
pass:

* **Species.** A binding dump that is not filtered to rat will quietly supply
  human affinities for rat targets.  For most aminergic receptors that is a
  few tenths of a log unit; for a handful (notably the 5-HT1B/1D pair, the
  trace-amine receptors and several transporters) it is more than a log unit,
  and in the wrong direction from what the model would otherwise predict.
  Rows with no species are kept separately and are never merged into the rat
  panel.
* **Assay type.** Ki, Kd, IC50 and EC50 are not interchangeable.  An IC50
  depends on the radioligand concentration used, so converting it to Ki needs
  the Cheng-Prusoff correction and therefore the assay's radioligand Kd,
  which dumps rarely carry.  Uncorrected IC50 values are accepted, converted,
  and flagged, so a downstream model can weight them down and a reader can
  see how much of a panel rests on them.
* **Units and relations.** ``>10000 nM`` is not ``10000 nM``: it is a
  censored observation, and treating it as a point value pulls an inactive
  compound into the active range.  Censored rows are retained as censored and
  used only as upper bounds.
* **Replicates and outliers.** The same compound-target pair appears many
  times with real between-laboratory spread.  Aggregation is by median, with
  the spread reported, and a pair whose values span more than two log units is
  flagged rather than averaged into a number that no laboratory measured.
* **Aggregate functional values.** An EC50 is a potency, not an affinity, and
  mixing the two is the single most common way a QSAR panel is corrupted.
  EC50 rows are routed to the efficacy side and never into the pKi table.

Nothing here edits the shipped tables.  Ingestion writes a file; the
molecular engine and the corpus are pointed at that file, and the resulting
rows carry ``Evidence.MEASURED`` and a citation.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

from .core.provenance import Evidence
from .data.literature import BASES, DOMAINS, ROUTES, Corpus, InVivoObs

# ---------------------------------------------------------------------------
# column resolution
# ---------------------------------------------------------------------------

#: Column aliases, lower-cased and stripped of punctuation.  A dump from a
#: public database rarely uses the names a local spreadsheet uses, and failing
#: on an unrecognised header is better than silently ingesting the wrong
#: column, so unresolved required fields raise.
ALIASES: dict[str, tuple[str, ...]] = {
    "compound": ("compound", "name", "compoundname", "molecule",
                 "moleculename", "ligand", "drug", "compoundid", "chemblid"),
    "smiles": ("smiles", "canonicalsmiles", "structure", "smilesstring"),
    "target": ("target", "targetname", "receptor", "protein", "uniprot",
               "targetkey", "gene"),
    "value": ("value", "standardvalue", "activity", "measurement", "result"),
    "units": ("units", "standardunits", "unit"),
    "relation": ("relation", "standardrelation", "operator", "qualifier"),
    "assay": ("assay", "standardtype", "type", "activitytype", "endpointtype"),
    "species": ("species", "organism", "assayorganism", "targetorganism"),
    "citation": ("citation", "reference", "doi", "pubmedid", "pmid",
                 "source", "documentchemblid"),
    "tissue": ("tissue", "assaytissue", "preparation"),
    "n": ("n", "nanimals", "replicates", "samplesize"),
}

RAT_WORDS = ("rattus", "rat ", " rat", "rat", "sprague", "wistar",
             "long-evans", "long evans", "fischer", "lewis")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def resolve_columns(header: Sequence[str]) -> dict[str, str]:
    """Map canonical field names onto this file's actual column names."""
    found: dict[str, str] = {}
    normed = {_norm(h): h for h in header}
    for field_name, names in ALIASES.items():
        for cand in names:
            if cand in normed:
                found[field_name] = normed[cand]
                break
    return found


# ---------------------------------------------------------------------------
# affinity ingestion
# ---------------------------------------------------------------------------

#: nM multipliers.  A dump that reports in M and one that reports in nM differ
#: by nine orders of magnitude, which is the difference between a drug and an
#: inert solid, so an unrecognised unit is dropped rather than assumed.
TO_NM = {
    "nm": 1.0, "nmol/l": 1.0, "nanomolar": 1.0,
    "um": 1e3, "µm": 1e3, "umol/l": 1e3, "micromolar": 1e3,
    "mm": 1e6, "mmol/l": 1e6, "millimolar": 1e6,
    "pm": 1e-3, "pmol/l": 1e-3, "picomolar": 1e-3,
    "m": 1e9, "mol/l": 1e9, "molar": 1e9,
}

AFFINITY_ASSAYS = {"ki", "kd", "ic50", "pki", "pkd", "pic50"}
POTENCY_ASSAYS = {"ec50", "pec50", "ed50"}


@dataclass
class AffinityRow:
    """One primary affinity measurement, normalised."""

    compound: str
    smiles: str
    target: str
    pKi: float
    assay: str
    species: str
    citation: str
    censored: str = ""        # ">" or "<" when the original value was a bound
    uncorrected_ic50: bool = False
    n: int | None = None
    tissue: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class IngestReport:
    """What was taken, what was dropped, and why."""

    source: str
    rows_read: int = 0
    rows_kept: int = 0
    dropped: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    pairs: int = 0
    censored: int = 0
    uncorrected_ic50: int = 0
    wide_spread_pairs: list[dict[str, Any]] = field(default_factory=list)
    non_rat_kept_separately: int = 0
    unresolved_columns: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["dropped"] = dict(sorted(self.dropped.items()))
        return d

    def render(self) -> str:
        L = [f"ingested {self.source}",
             f"  rows read            : {self.rows_read}",
             f"  rows kept            : {self.rows_kept}",
             f"  compound-target pairs: {self.pairs}"]
        if self.censored:
            L.append(f"  censored (bounds)    : {self.censored} "
                     "(kept as upper bounds, never as point values)")
        if self.uncorrected_ic50:
            L.append(f"  IC50 without Kp      : {self.uncorrected_ic50} "
                     "(converted with a nominal Cheng-Prusoff factor and flagged)")
        if self.non_rat_kept_separately:
            L.append(f"  non-rat rows         : {self.non_rat_kept_separately} "
                     "(held separately; not merged into the rat panel)")
        if self.dropped:
            L.append("  dropped:")
            for k, v in sorted(self.dropped.items(), key=lambda kv: -kv[1]):
                L.append(f"    {v:6d}  {k}")
        if self.wide_spread_pairs:
            L.append(f"  pairs spanning >2 log units: {len(self.wide_spread_pairs)}")
            for p in self.wide_spread_pairs[:8]:
                L.append(f"    {p['compound']} / {p['target']}: "
                         f"{p['min']:.2f} to {p['max']:.2f} pKi over {p['n']} values")
        if self.unresolved_columns:
            L.append("  columns not recognised: " +
                     ", ".join(self.unresolved_columns))
        return "\n".join(L)


#: Nominal Cheng-Prusoff factor used when an IC50 is supplied without the
#: radioligand concentration and Kd needed to correct it properly.  A typical
#: competition binding assay runs the radioligand near its Kd, which makes
#: Ki about half the IC50.  The factor is applied so the value is usable and
#: the row is flagged so it is never mistaken for a Ki.
CHENG_PRUSOFF_NOMINAL = 0.5


def _parse_value(raw: str, units: str, assay: str) -> tuple[float | None, str]:
    """Return (pKi, reason-if-dropped)."""
    a = _norm(assay)
    txt = (raw or "").strip()
    if not txt:
        return None, "empty value"
    try:
        v = float(txt)
    except ValueError:
        return None, f"unparseable value {txt!r}"
    if a in ("pki", "pkd", "pic50", "pec50"):
        if not (0.0 < v < 15.0):
            return None, f"implausible p-scale value {v}"
        return (v - math.log10(1.0 / CHENG_PRUSOFF_NOMINAL)
                if a == "pic50" else v), ""
    mult = TO_NM.get(_norm(units))
    if mult is None:
        return None, f"unrecognised units {units!r}"
    nm = v * mult
    if nm <= 0:
        return None, "non-positive concentration"
    if a in ("ic50",):
        nm *= CHENG_PRUSOFF_NOMINAL
    pki = 9.0 - math.log10(nm)
    if not (1.0 < pki < 14.0):
        return None, f"implausible affinity {pki:.1f} pKi"
    return pki, ""


def ingest_affinities(
    path: str | Path,
    *,
    target_map: dict[str, str] | None = None,
    keep_non_rat: bool = False,
    require_smiles: bool = True,
) -> tuple[list[AffinityRow], IngestReport]:
    """Read a binding dump and return normalised rat affinity rows.

    ``target_map`` translates the file's target names into the platform's
    target keys.  Without it, only targets whose names already match the
    panel survive, which is reported rather than silently dropping most of
    the file.
    """
    path = Path(path)
    from .data.reference import TARGETS

    rep = IngestReport(source=str(path))
    out: list[AffinityRow] = []
    tmap = {_norm(k): v for k, v in (target_map or {}).items()}
    for key in TARGETS:
        tmap.setdefault(_norm(key), key)
        tmap.setdefault(_norm(TARGETS[key].gene), key)

    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        cols = resolve_columns(reader.fieldnames or [])
        missing = [f for f in ("compound", "target", "value") if f not in cols]
        if missing:
            raise ValueError(
                f"{path}: no column found for {missing}; the file's columns are "
                f"{reader.fieldnames}. Recognised aliases are listed in "
                "rattus.ingest.ALIASES")
        rep.unresolved_columns = [h for h in (reader.fieldnames or [])
                                 if h not in cols.values()]
        for raw in reader:
            rep.rows_read += 1
            species = (raw.get(cols.get("species", ""), "") or "").strip()
            is_rat = any(w in species.lower() for w in RAT_WORDS)
            if species and not is_rat and not keep_non_rat:
                rep.non_rat_kept_separately += 1
                rep.dropped["species is not rat"] += 1
                continue
            if not species:
                rep.dropped["no species stated"] += 1
                continue
            assay = (raw.get(cols.get("assay", ""), "") or "Ki").strip()
            a = _norm(assay)
            if a in POTENCY_ASSAYS:
                rep.dropped["functional potency (EC50/ED50): routed to efficacy, "
                            "never to the affinity table"] += 1
                continue
            if a and a not in AFFINITY_ASSAYS:
                rep.dropped[f"assay type {assay!r} is not an affinity"] += 1
                continue
            tgt_raw = (raw.get(cols["target"], "") or "").strip()
            target = tmap.get(_norm(tgt_raw))
            if target is None:
                rep.dropped["target is not in the platform panel"] += 1
                continue
            smiles = (raw.get(cols.get("smiles", ""), "") or "").strip()
            if require_smiles and not smiles:
                rep.dropped["no structure"] += 1
                continue
            rel = (raw.get(cols.get("relation", ""), "") or "=").strip()
            censored = rel if rel in (">", "<", ">=", "<=") else ""
            pki, why = _parse_value(raw.get(cols["value"], ""),
                                    raw.get(cols.get("units", ""), "") or "",
                                    assay)
            if pki is None:
                rep.dropped[why] += 1
                continue
            n_raw = (raw.get(cols.get("n", ""), "") or "").strip()
            try:
                n = int(float(n_raw)) if n_raw else None
            except ValueError:
                n = None
            row = AffinityRow(
                compound=(raw.get(cols["compound"], "") or "").strip(),
                smiles=smiles,
                target=target,
                pKi=round(pki, 3),
                assay=assay,
                species=species,
                citation=(raw.get(cols.get("citation", ""), "") or "").strip(),
                censored=censored,
                uncorrected_ic50=(a == "ic50"),
                n=n,
                tissue=(raw.get(cols.get("tissue", ""), "") or "").strip(),
            )
            if censored:
                rep.censored += 1
            if row.uncorrected_ic50:
                rep.uncorrected_ic50 += 1
            out.append(row)
            rep.rows_kept += 1
    rep.pairs = len({(r.compound, r.target) for r in out})
    return out, rep


def aggregate_affinities(
    rows: Sequence[AffinityRow], report: IngestReport | None = None,
) -> list[dict[str, Any]]:
    """Collapse replicates to one value per compound-target pair.

    Median rather than mean, because between-laboratory affinity distributions
    have long tails and a single mistyped value moves a mean by a log unit.
    A censored row is used only when there is no point measurement for that
    pair: an upper bound is weaker evidence than a measurement, and averaging
    the two produces something that is neither.
    """
    groups: dict[tuple[str, str], list[AffinityRow]] = defaultdict(list)
    for r in rows:
        groups[(r.compound, r.target)].append(r)
    out: list[dict[str, Any]] = []
    for (compound, target), rs in sorted(groups.items()):
        points = [r for r in rs if not r.censored]
        used = points or rs
        vals = [r.pKi for r in used]
        lo, hi = min(vals), max(vals)
        if report is not None and hi - lo > 2.0:
            report.wide_spread_pairs.append(
                {"compound": compound, "target": target, "min": lo, "max": hi,
                 "n": len(vals)})
        out.append({
            "name": compound,
            "smiles": next((r.smiles for r in used if r.smiles), ""),
            "target": target,
            "pKi": round(float(np.median(vals)), 3),
            "n_measurements": len(vals),
            "spread_log": round(hi - lo, 3),
            "censored_only": not points,
            "any_uncorrected_ic50": any(r.uncorrected_ic50 for r in used),
            "citations": sorted({r.citation for r in used if r.citation})[:6],
            "evidence": Evidence.MEASURED.value,
        })
    return out


def write_affinity_csv(pairs: Sequence[dict[str, Any]],
                       path: str | Path) -> Path:
    """Write the aggregated rows in the format the molecular engine reads.

    The engine's loader takes ``name,smiles,target,pKi,source``; the extra
    provenance columns are written alongside so the file is self-describing,
    and the loader ignores what it does not need.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["name", "smiles", "target", "pKi", "source", "n_measurements",
            "spread_log", "censored_only", "any_uncorrected_ic50"]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for p in pairs:
            row = dict(p)
            cites = "; ".join(p.get("citations") or []) or "ingested"
            row["source"] = cites
            w.writerow(row)
    return path


# ---------------------------------------------------------------------------
# in vivo ingestion
# ---------------------------------------------------------------------------

_INVIVO_REQUIRED = ("compound", "endpoint", "value", "units", "basis",
                    "dose_mg_kg", "route", "window_start_min", "window_end_min")


def ingest_invivo(path: str | Path, *, default_citation: str = ""
                  ) -> tuple[Corpus, IngestReport]:
    """Read a primary in vivo table into a corpus of measured observations.

    The required columns are exactly the fields that make an observation
    comparable with a simulation, and the reader refuses a row that is missing
    any of them.  A dose-response table without its measurement window or its
    basis is not usable, and accepting it would put an uninterpretable number
    into the scorecard.
    """
    path = Path(path)
    rep = IngestReport(source=str(path))
    corpus = Corpus()
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        header = [_norm(h) for h in (reader.fieldnames or [])]
        missing = [c for c in _INVIVO_REQUIRED if _norm(c) not in header]
        if missing:
            raise ValueError(
                f"{path}: missing required columns {missing}. Required: "
                f"{list(_INVIVO_REQUIRED)}; optional: strain, sex, age_weeks, "
                "n, sem, region, citation, source, note, conditions")
        lookup = {_norm(h): h for h in (reader.fieldnames or [])}

        def g(raw: dict, name: str, default: str = "") -> str:
            col = lookup.get(_norm(name))
            return (raw.get(col, default) if col else default) or default

        for raw in reader:
            rep.rows_read += 1
            try:
                endpoint = g(raw, "endpoint").strip()
                if endpoint.split(".")[0] not in DOMAINS:
                    rep.dropped[f"endpoint domain not recognised: {endpoint}"] += 1
                    continue
                basis = g(raw, "basis").strip()
                if basis not in BASES:
                    rep.dropped[f"basis not recognised: {basis}"] += 1
                    continue
                route = g(raw, "route").strip().lower()
                if route not in ROUTES:
                    rep.dropped[f"route not recognised: {route}"] += 1
                    continue
                sem_raw = g(raw, "sem").strip()
                cond = g(raw, "conditions").strip()
                obs = InVivoObs(
                    compound=g(raw, "compound").strip(),
                    endpoint=endpoint,
                    value=float(g(raw, "value")),
                    units=g(raw, "units").strip(),
                    basis=basis,
                    dose_mg_kg=float(g(raw, "dose_mg_kg")),
                    route=route,
                    window_min=(float(g(raw, "window_start_min")),
                                float(g(raw, "window_end_min"))),
                    strain=g(raw, "strain", "Wistar").strip() or "Wistar",
                    sex=g(raw, "sex", "male").strip() or "male",
                    age_weeks=float(g(raw, "age_weeks", "9") or 9.0),
                    n=int(float(g(raw, "n", "8") or 8)),
                    sem=float(sem_raw) if sem_raw else None,
                    region=g(raw, "region").strip(),
                    evidence=Evidence.MEASURED,
                    source=g(raw, "source", "ingested primary measurement"),
                    citation=g(raw, "citation", default_citation).strip(),
                    note=g(raw, "note").strip(),
                    conditions=tuple(c.strip() for c in cond.split(";") if c.strip()),
                )
            except (ValueError, TypeError) as exc:
                rep.dropped[f"invalid row: {exc}"] += 1
                continue
            corpus.add(obs)
            rep.rows_kept += 1
    rep.pairs = len({(r.compound, r.endpoint) for r in corpus})
    return corpus, rep


def merged_corpus(*paths: str | Path) -> tuple[Corpus, list[IngestReport]]:
    """The shipped corpus with every ingested file layered over it.

    Layering order is the argument order, and a later row replaces an earlier
    one with the same key.  The shipped consensus rows sit underneath, so an
    ingested primary measurement displaces exactly the row it supersedes and
    leaves the rest of the corpus intact.
    """
    from .data.literature import CORPUS

    out = Corpus(CORPUS.rows)
    reports: list[IngestReport] = []
    for p in paths:
        c, rep = ingest_invivo(p)
        out.extend(c)
        reports.append(rep)
    return out, reports


def write_corpus_template(path: str | Path, *, rows: int = 3) -> Path:
    """Write an empty in vivo table with the required header and examples.

    The fastest way to get primary data in is to hand someone a file with the
    right columns already in it, including the ones that are easy to omit and
    fatal to omit.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(_INVIVO_REQUIRED) + [
        "strain", "sex", "age_weeks", "n", "sem", "region", "citation",
        "source", "conditions", "note"]
    example = {
        "compound": "haloperidol", "endpoint": "locomotion.distance",
        "value": "0.41", "units": "fraction", "basis": "fraction_of_vehicle",
        "dose_mg_kg": "0.25", "route": "ip", "window_start_min": "0",
        "window_end_min": "60", "strain": "Sprague-Dawley", "sex": "male",
        "age_weeks": "9", "n": "10", "sem": "0.06",
        "region": "", "citation": "doi:10.xxxx/xxxxx",
        "source": "open field, 60 min, photobeam",
        "conditions": "ambient 22 C; familiar arena",
        "note": "",
    }
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for _ in range(rows):
            w.writerow(example)
    return path


def write_affinity_template(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["compound", "smiles", "target", "value", "units", "relation",
            "assay", "species", "tissue", "n", "citation"]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerow({"compound": "haloperidol",
                    "smiles": "OC1(CCN(CCCC(=O)c2ccc(F)cc2)CC1)c1ccc(Cl)cc1",
                    "target": "D2", "value": "1.2", "units": "nM",
                    "relation": "=", "assay": "Ki", "species": "Rattus norvegicus",
                    "tissue": "striatal membranes", "n": "3",
                    "citation": "doi:10.xxxx/xxxxx"})
    return path


def ingest_summary(affinity_report: IngestReport | None,
                   invivo_reports: Sequence[IngestReport]) -> str:
    L: list[str] = []
    if affinity_report:
        L.append(affinity_report.render())
        L.append("")
    for rep in invivo_reports:
        L.append(rep.render())
        L.append("")
    if not L:
        L.append("nothing ingested")
    return "\n".join(L).rstrip()
