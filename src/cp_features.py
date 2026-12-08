"""CellProfiler 4.2.8 features for held-out nuclei (student request, 2026-12-04: "try out cell profiler features").

Runs in the separate env envs/cellprofiler (headless CellProfiler; installed by slurm/cp_install.sbatch), NOT .env.
Same input as src/features.py: the stored 112 px crop (images/dapi / 255, i.e. section-normalised DAPI in [0, 1]) and the
stored (dilated) nucleus mask as the object. Rows = results/embed/<section>/full_mae.npz `row` order.

Nuclei are tiled into mosaics of 32 x 32 crops with 16 px of zero padding between tiles (so morphological operations in
MeasureGranularity cannot reach a neighbouring tile); each tile's mask gets its own object label. CellProfiler's own
modules are then run on the mosaic, with its documented defaults except where noted:
  MeasureObjectSizeShape            Zernike features on, advanced features off (default)
  MeasureObjectIntensity            default
  MeasureTexture                    256 gray levels (default), scales 3 and 5, objects only
  MeasureGranularity                per object; subsample_size 1.0 instead of 0.25 (crops are already small: 112 px),
                                    background sample 0.25, element 10, spectrum length 16 (defaults)
  MeasureObjectIntensityDistribution  4 scaled radial bins (default), no Zernikes
Output: results/features/<section>/cellprofiler_chunks/NNN.npz (row, feature names, values); merged to parquet by
`.env/bin/python -m src.features SECTION --merge --n-chunks N --kind cellprofiler`.

Usage: envs/cellprofiler/bin/python src/cp_features.py SECTION --chunk I --n-chunks K [--limit 1000]
"""
import argparse
import os
import time
import warnings

warnings.filterwarnings("ignore")
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import cellprofiler_core.preferences as cpp  # noqa: E402

cpp.set_headless()
from cellprofiler_core.image import Image, ImageSetList  # noqa: E402
from cellprofiler_core.measurement import Measurements  # noqa: E402
from cellprofiler_core.object import Objects, ObjectSet  # noqa: E402
from cellprofiler_core.pipeline import Pipeline  # noqa: E402
from cellprofiler_core.workspace import Workspace  # noqa: E402
from cellprofiler.modules import (measuregranularity, measureobjectintensity, measureobjectintensitydistribution,  # noqa: E402
                                  measureobjectsizeshape, measuretexture)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Directory overrides (default: the study layout). The age side project sets NFM_H5_DIR=data/age/h5,
# NFM_EMBED_DIR=results/age/embed, NFM_FEAT_DIR=results/age/features.
H5_DIR = os.environ.get("NFM_H5_DIR", os.path.join(ROOT, "data/h5"))
EMBED_DIR = os.environ.get("NFM_EMBED_DIR", os.path.join(ROOT, "results/embed"))
FEAT_DIR = os.environ.get("NFM_FEAT_DIR", os.path.join(ROOT, "results/features"))
IMG, OBJ = "DNA", "Nuclei"
G, PAD, H = 32, 16, 112


def build_modules():
    mods = []
    m = measureobjectsizeshape.MeasureObjectSizeShape()
    m.objects_list.value = OBJ
    m.calculate_zernikes.value = True
    m.calculate_advanced.value = False
    mods.append(m)
    m = measureobjectintensity.MeasureObjectIntensity()
    m.images_list.value = IMG
    m.objects_list.value = OBJ
    mods.append(m)
    m = measuretexture.MeasureTexture()
    m.images_list.value = IMG
    m.objects_list.value = OBJ
    m.images_or_objects.value = "Objects"
    m.gray_levels.value = 256
    m.scale_groups[0].scale.value = 3
    m.add_scale()
    m.scale_groups[1].scale.value = 5
    mods.append(m)
    m = measuregranularity.MeasureGranularity()
    m.images_list.value = IMG
    m.wants_objects.value = True
    m.objects_list.value = OBJ
    m.subsample_size.value = 1.0
    mods.append(m)
    m = measureobjectintensitydistribution.MeasureObjectIntensityDistribution()
    m.images_list.value = IMG
    if len(m.objects) == 0:
        m.add_object()
    m.objects[0].object_name.value = OBJ
    mods.append(m)
    for i, mod in enumerate(mods, 1):
        mod.set_module_num(i)
    return mods


def mosaic(imgs, masks):
    n = len(imgs)
    rows = int(np.ceil(n / G))
    P = H + PAD
    im = np.zeros((rows * P + PAD, G * P + PAD), np.float32)
    lab = np.zeros(im.shape, np.int32)
    for i in range(n):
        r, c = divmod(i, G)
        y, x = PAD + r * P, PAD + c * P
        im[y:y + H, x:x + H] = imgs[i] / 255.0
        lab[y:y + H, x:x + H][masks[i] > 0] = i + 1
    return im, lab


def measure(imgs, masks, mods):
    im, lab = mosaic(imgs, masks)
    pipeline = Pipeline()
    for m in mods:
        pipeline.add_module(m)
    isl = ImageSetList()
    image_set = isl.get_image_set(0)
    image_set.add(IMG, Image(im))
    objs = Objects()
    objs.segmented = lab
    os_ = ObjectSet()
    os_.add_objects(objs, OBJ)
    meas = Measurements()
    for m in mods:
        ws = Workspace(pipeline, m, image_set, os_, meas, isl)
        m.run(ws)
    names = [f for f in meas.get_feature_names(OBJ) if not f.startswith(("Location_", "Number_"))]
    vals = np.stack([np.asarray(meas.get_current_measurement(OBJ, f), np.float64) for f in names], 1)
    if vals.shape[0] != len(imgs):
        raise RuntimeError(f"{vals.shape[0]} objects measured for {len(imgs)} nuclei")
    return names, vals


def read_rows(ds, rows, block=4096):
    out = np.empty((len(rows),) + ds.shape[1:], ds.dtype)
    i = 0
    while i < len(rows):
        lo = rows[i]
        j = np.searchsorted(rows, lo + block)
        out[i:j] = ds[lo:rows[j - 1] + 1][rows[i:j] - lo]
        i = j
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("section")
    ap.add_argument("--chunk", type=int, required=True)
    ap.add_argument("--n-chunks", type=int, required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    out_dir = os.path.join(FEAT_DIR, a.section, "cellprofiler_chunks")
    os.makedirs(out_dir, exist_ok=True)
    path = a.out or os.path.join(out_dir, f"{a.chunk:03d}.npz")
    if os.path.exists(path):
        print(f"skip {path}")
        return
    rows = np.load(os.path.join(EMBED_DIR, a.section, "full_mae.npz"))["row"]
    r = np.array_split(rows, a.n_chunks)[a.chunk]
    if a.limit:
        r = r[:a.limit]
    with h5py.File(os.path.join(H5_DIR, f"{a.section}.h5"), "r") as f:
        imgs = read_rows(f["images/dapi"], r)
        masks = read_rows(f["masks/nucleus"], r)
    mods = build_modules()
    t0 = time.time()
    names, parts = None, []
    for lo in range(0, len(r), G * G):
        nm, v = measure(imgs[lo:lo + G * G], masks[lo:lo + G * G], mods)
        if names is None:
            names = nm
        elif nm != names:
            raise RuntimeError("feature names changed between mosaics")
        parts.append(v)
    vals = np.concatenate(parts)
    tmp = path + ".tmp.npz"
    np.savez(tmp, row=r, names=np.array(names), values=vals.astype(np.float32))
    os.replace(tmp, path)
    print(f"{a.section} chunk {a.chunk}/{a.n_chunks}: {len(r)} nuclei x {len(names)} features in {time.time() - t0:.0f} s -> {path}")


if __name__ == "__main__":
    main()
