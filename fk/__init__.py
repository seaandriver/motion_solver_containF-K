"""F-K 力求解器（PyPI 风格包名 ``fk``）。

公共入口::

    from fk import FKModel, FKError
    from fk.types import Pose, FlowField, FKOptions

    model = FKModel.from_file(obj_path, density=density, mesh_scale=mesh_scale)
    flow  = FlowField(rho=rho, g=g, amplitude=a, wavelength=lam, phase=eps)
    pose  = Pose(r_ref_G=r_ref_G, R_BG=R_BG)
    res   = model.compute(pose, t=t, flow=flow, options=FKOptions())
"""

from __future__ import annotations

from .api import FKModel
from .types import (
    BodyModel,
    FKError,
    FKOptions,
    FKResult,
    FlowField,
    PanelArrays,
    Pose,
    Status,
)

__version__ = "1.0.0"

__all__ = [
    "FKModel",
    "FKError",
    "FKOptions",
    "FKResult",
    "FlowField",
    "Pose",
    "Status",
    "BodyModel",
    "PanelArrays",
    "__version__",
]
