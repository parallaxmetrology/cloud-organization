"""Vectorised drop-in for cloudmetrics' per-object property loop (speed only).

cloudmetrics 0.3.0 builds skimage regionprops and reads one property per object in
Python, separately for every metric. Here the properties used by the selected metrics
(area, centroid, eccentricity, equivalent_diameter) are computed once per label image
from raw moments, with skimage's definitions:
  centroid = mean (row, col); inertia tensor from central moments / mu00;
  eccentricity = sqrt(1 - l2/l1) of the tensor eigenvalues (0 if l1 == 0);
  equivalent_diameter = sqrt(4 area / pi).
Verified against the package's own output in s12_verify_fast_props.py.
"""
import numpy as np
from scipy import ndimage

_cache = {}


def _props(object_labels):
    key = (object_labels.shape, hash(object_labels.tobytes()))
    if key in _cache:
        return _cache[key]
    n = int(object_labels.max())
    if n == 0:
        out = dict(area=np.zeros(0), centroid=np.zeros((0, 2)), eccentricity=np.zeros(0), equivalent_diameter=np.zeros(0))
    else:
        idx = np.arange(1, n + 1)
        r, c = np.indices(object_labels.shape, dtype=np.float64)
        m00 = ndimage.sum_labels(np.ones_like(r), object_labels, idx)
        mr = ndimage.sum_labels(r, object_labels, idx) / m00
        mc = ndimage.sum_labels(c, object_labels, idx) / m00
        rr = ndimage.sum_labels(r * r, object_labels, idx) / m00 - mr ** 2
        cc = ndimage.sum_labels(c * c, object_labels, idx) / m00 - mc ** 2
        rc = ndimage.sum_labels(r * c, object_labels, idx) / m00 - mr * mc
        # skimage inertia_tensor = [[mu02, -mu11], [-mu11, mu20]] / mu00 (row/col convention)
        a, b, d = cc, -rc, rr
        tr, det = a + d, a * d - b * b
        disc = np.sqrt(np.maximum((tr / 2) ** 2 - det, 0))
        l1, l2 = tr / 2 + disc, tr / 2 - disc
        l1, l2 = np.maximum(l1, 0), np.maximum(l2, 0)
        with np.errstate(invalid='ignore', divide='ignore'):
            ecc = np.where(l1 == 0, 0.0, np.sqrt(1 - l2 / np.where(l1 == 0, 1, l1)))
        out = dict(area=m00, centroid=np.stack([mr, mc], 1), eccentricity=ecc,
                   equivalent_diameter=np.sqrt(4 * m00 / np.pi))
    if len(_cache) > 64:
        _cache.clear()
    _cache[key] = out
    return out


def get_objects_property(object_labels, property_name):
    return _props(object_labels)[property_name]


def get_objects_area(object_labels):
    return _props(object_labels)['area']


def install():
    from cloudmetrics.objects.metrics import iorg, cop, scai, geometry
    for mod in (iorg, cop, scai, geometry):
        mod._get_objects_property = get_objects_property
    geometry._get_objects_area = get_objects_area
