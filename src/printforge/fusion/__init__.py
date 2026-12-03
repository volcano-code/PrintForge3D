"""Deterministic CPU geometry-fusion reference implementations."""

from printforge.fusion.consensus import ConsensusFusionReport, integrate_consensus_views
from printforge.fusion.depth_integration import integrate_depth_frame
from printforge.fusion.visibility import VisibilityFusionReport, integrate_visibility_aware_views
from printforge.fusion.weighted_tsdf import TSDFObservation, TSDFValue, VoxelGrid, WeightedTSDF

__all__ = [
    "ConsensusFusionReport",
    "TSDFObservation",
    "TSDFValue",
    "VisibilityFusionReport",
    "VoxelGrid",
    "WeightedTSDF",
    "integrate_depth_frame",
    "integrate_consensus_views",
    "integrate_visibility_aware_views",
]
