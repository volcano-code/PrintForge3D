"""Cross-view reliability research components.

Feature construction and synthetic fixtures use only the Python standard
library. Import ``model`` or ``train`` explicitly to use optional PyTorch.
"""

from printforge.reliability.features import FEATURE_NAMES, ReprojectionFeatures, build_features

__all__ = ["FEATURE_NAMES", "ReprojectionFeatures", "build_features"]
