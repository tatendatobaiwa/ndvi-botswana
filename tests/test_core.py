import numpy as np
import pytest

from ndvi import core


def test_reflectance_applies_offset_and_nodata():
    dn = np.array([[0, 1000, 3000]], dtype="uint16")
    r = core.to_reflectance(dn, scale=1e-4, offset=-0.1, nodata=0)
    assert np.isnan(r[0, 0])
    assert r[0, 1] == pytest.approx(0.0, abs=1e-6)  # float32 storage
    assert r[0, 2] == pytest.approx(0.2, abs=1e-6)


def test_offset_matters_for_ndvi():
    """Healthy vegetation: red 0.04, NIR 0.40. Forgetting the -0.1 offset biases NDVI low."""
    red_dn = np.array([1400.0]); nir_dn = np.array([5000.0])  # includes the +1000 baseline offset
    right = core.ndvi(core.to_reflectance(red_dn), core.to_reflectance(nir_dn))
    wrong = core.ndvi(red_dn * 1e-4, nir_dn * 1e-4)
    assert right[0] == pytest.approx((0.40 - 0.04) / 0.44, abs=1e-6)  # 0.818
    assert wrong[0] < right[0] - 0.1


def test_ndvi_range_and_nan_handling():
    red = np.array([0.1, 0.0, np.nan, 0.3])
    nir = np.array([0.5, 0.0, 0.2, 0.1])
    v = core.ndvi(red, nir)
    assert v[0] == pytest.approx(0.4 / 0.6)
    assert np.isnan(v[1])          # 0/0
    assert np.isnan(v[2])          # NaN input
    assert v[3] == pytest.approx(-0.5)
    assert np.nanmax(v) <= 1 and np.nanmin(v) >= -1


def test_scl_mask_rejects_clouds_and_shadows():
    scl = np.array([0, 3, 4, 5, 6, 7, 8, 9, 10, 11])
    assert core.valid_mask(scl).tolist() == [False, False, True, True, True, True, False, False, False, False]


def test_change_classification_and_area():
    before = np.array([[0.7, 0.7, 0.2, np.nan]])
    after = np.array([[0.2, 0.65, 0.6, 0.5]])
    delta, cls = core.classify_change(before, after, threshold=0.2)
    assert cls[0, 0] == -1 and cls[0, 1] == 0 and cls[0, 2] == 1 and np.isnan(cls[0, 3])
    st = core.change_stats(before, after, cls, pixel_area_m2=100.0)  # 10 m pixels
    assert (st.valid_px, st.gain_px, st.loss_px, st.stable_px) == (3, 1, 1, 1)
    assert st.ha(st.valid_px) == pytest.approx(0.03)
    assert st.mean_before == pytest.approx((0.7 + 0.7 + 0.2) / 3)
