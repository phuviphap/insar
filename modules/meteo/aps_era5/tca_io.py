"""Read / write ``tca*.mat`` with ERA5 fields."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import numpy as np
import scipy.io as sio


def merge_save_tca(
    path: str,
    era5: Dict[str, np.ndarray],
    keep_linear_from: Optional[str] = None,
) -> None:
    """
    Write or merge ``tca`` ``.mat`` with ERA5 phase matrices (rad).

    Parameters
    ----------
    keep_linear_from
        If set, path to an existing ``tca`` file; ``ph_tropo_linear`` is copied from it.
    """
    _d = os.path.dirname(path)
    if _d:
        os.makedirs(_d, exist_ok=True)
    out: Dict[str, Any] = dict(era5)
    if keep_linear_from and os.path.isfile(keep_linear_from):
        prev = sio.loadmat(keep_linear_from)
        if "ph_tropo_linear" in prev:
            out["ph_tropo_linear"] = prev["ph_tropo_linear"]
    sio.savemat(path, out)
