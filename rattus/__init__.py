"""RATTUS - a mechanistic, multiscale, intervention-responsive computational rat.

Every output of this package is a simulation.  It is not experimental data and
no part of it is validated for regulatory use.  What the package does provide
is a prediction that comes with the mechanism that produced it, the provenance
of every parameter it rests on, an interval that reflects what is not known,
and a statement of which single assumption the answer is most sensitive to.

    from rattus import VirtualRat, CompoundSpec, DoseSpec, ExperimentConfig
    from rattus.report import render

    rat = VirtualRat()
    cfg = ExperimentConfig(duration_hours=2.0)
    vehicle = rat.run()
    treated = rat.run(CompoundSpec("NX-001", "<SMILES>", [DoseSpec(1.0, "ip")]), cfg)
    print(render(treated, contrast_obj=contrast(treated, vehicle)))
"""

from .chem import Compound, Molecule, descriptors, make_compound, parse_smiles
from .core.engine import BaseEngine, Context
from .core.orchestrator import Invariant, Orchestrator
from .core.provenance import CausalTrace, Confidence, Evidence, Param, ParamSet
from .core.state import OrganismState, StateLayout
from .engines.environment import Arena
from .engines.molecular import Interaction, MolecularEngine
from .engines.pharmacokinetics import (
    DISPOSITION_COEFFS,
    DISPOSITION_SOURCE,
    Dose,
    derive_disposition,
    load_fitted,
)
from .organism import (
    CompoundSpec,
    Contrast,
    DoseSpec,
    ExperimentConfig,
    Individual,
    SimulationResult,
    VEHICLE,
    VirtualRat,
    contrast,
)
from .uncertainty import UncertaintyEngine
from .validation import (
    ReferenceCase,
    ValidationEngine,
    compoundwise_cv,
    default_reference_cases,
)

# Install the fitted disposition relationships if a calibration file is
# present.  This happens at import so that every entry point -- the CLI, the
# scorecard, a notebook -- predicts disposition the same way; a model that
# depended on whether the caller remembered to call a loader would give two
# different answers for one compound.  The provenance of whichever
# relationship is in force travels into the parameter audit and into every
# report, so a prediction can always be traced to it.
load_fitted()

__version__ = "0.1.0"
MODEL_VERSION = "RATTUS-ORGANISM-v0.1"

__all__ = [
    "Arena", "BaseEngine", "CausalTrace", "Compound", "CompoundSpec",
    "Confidence", "Context", "Contrast", "Dose", "DoseSpec", "Evidence",
    "ExperimentConfig", "Individual", "Interaction", "Invariant",
    "MolecularEngine", "Molecule", "Orchestrator", "OrganismState", "Param",
    "ParamSet", "ReferenceCase", "SimulationResult", "StateLayout",
    "UncertaintyEngine", "VEHICLE", "ValidationEngine", "VirtualRat",
    "DISPOSITION_COEFFS", "DISPOSITION_SOURCE", "compoundwise_cv", "contrast",
    "default_reference_cases", "derive_disposition", "load_fitted",
    "descriptors", "make_compound", "parse_smiles", "__version__",
    "MODEL_VERSION",
]
