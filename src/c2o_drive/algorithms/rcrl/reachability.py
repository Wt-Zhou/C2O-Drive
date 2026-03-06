"""Deprecated: Grid-based reachability module.

This module is deprecated. Use `reachability_geometric.py` instead.

The RCRL algorithm now uses geometric reachability computation:
- Vehicles: Oriented Bounding Box (OBB)
- Pedestrians: Circle

For geometric reachability, import from:
    from c2o_drive.algorithms.rcrl.reachability_geometric import (
        GeometricReachableSet,
        GeometricReachabilityModule,
    )

Note: The grid-based GridMapper is still available in c2osr.grid_mapper
for C2OSR and other algorithms that need it.
"""

import warnings

# Provide backward compatibility alias with deprecation warning
from c2o_drive.algorithms.rcrl.reachability_geometric import (
    GeometricReachabilityModule,
    GeometricReachableSet,
)


class ReachabilityModule(GeometricReachabilityModule):
    """Deprecated: Use GeometricReachabilityModule instead."""

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "ReachabilityModule is deprecated. Use GeometricReachabilityModule instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)


__all__ = ["ReachabilityModule", "GeometricReachabilityModule", "GeometricReachableSet"]
