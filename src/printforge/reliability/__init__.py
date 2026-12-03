"""Cross-view reliability research components.

Feature construction and synthetic fixtures use only the Python standard
library. Import model or train explicitly to use optional PyTorch.
"""

from printforge.reliability.consensus import (
    CONSENSUS_POLICY_VERSION,
    ConsensusPolicy,
    build_consensus_evidence,
)
from printforge.reliability.features import FEATURE_NAMES, ReprojectionFeatures, build_features
from printforge.reliability.visibility import (
    VISIBILITY_FEATURE_NAMES,
    VisibilityClass,
    VisibilityEvidence,
    build_visibility_evidence,
    classify_visibility,
)

__all__ = [
    "CONSENSUS_POLICY_VERSION",
    "ConsensusPolicy",
    "FEATURE_NAMES",
    "VISIBILITY_FEATURE_NAMES",
    "ReprojectionFeatures",
    "VisibilityClass",
    "VisibilityEvidence",
    "build_features",
    "build_consensus_evidence",
    "build_visibility_evidence",
    "classify_visibility",
]
