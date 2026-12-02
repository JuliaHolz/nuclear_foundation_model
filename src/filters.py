"""Load-time nucleus filters (configs/data.yaml). One function so dataset, embedding and evaluation code share it."""
import numpy as np


def keep_mask(meta, cfg):
    """meta: h5 'meta' group (or dict of arrays). Returns a boolean array over stored rows."""
    return ((np.asarray(meta["mask_area_um2"]) >= cfg["min_mask_area_um2"])
            & (np.asarray(meta["dapi_stretched"]) >= cfg["min_dapi_stretched"]))
