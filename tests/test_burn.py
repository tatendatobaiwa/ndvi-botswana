import numpy as np
import pytest

from ndvi import burn


def test_nbr_healthy_vs_burned():
    # Healthy vegetation: high NIR, low SWIR2. Char: NIR drops, SWIR2 rises.
    healthy = burn.nbr(np.array([0.35]), np.array([0.10]))[0]
    charred = burn.nbr(np.array([0.12]), np.array([0.20]))[0]
    assert healthy == pytest.approx(0.25 / 0.45)
    assert charred < 0 < healthy


def test_nbr_nan_handling():
    v = burn.nbr(np.array([0.0, np.nan]), np.array([0.0, 0.2]))
    assert np.isnan(v).all()


@pytest.mark.parametrize("d,label", [
    (-0.30, "Enhanced regrowth (high)"), (-0.20, "Enhanced regrowth (low)"), (0.0, "Unburned"),
    (0.20, "Low severity"), (0.35, "Moderate-low severity"), (0.50, "Moderate-high severity"),
    (0.80, "High severity"),
])
def test_key_and_benson_classes(d, label):
    k = burn.classify(np.array([d]))[0]
    assert burn.SEVERITY[k][1] == label


def test_class_boundaries_are_upper_inclusive_lower_exclusive():
    # 0.10 is the first value counted as low severity, 0.27 the first moderate-low
    assert burn.SEVERITY[burn.classify(np.array([0.10]))[0]][1] == "Low severity"
    assert burn.SEVERITY[burn.classify(np.array([0.0999]))[0]][1] == "Unburned"
    assert burn.SEVERITY[burn.classify(np.array([0.27]))[0]][1] == "Moderate-low severity"


def test_nan_is_unclassified():
    assert burn.classify(np.array([np.nan]))[0] == -1


def test_background_offset_removes_seasonal_drift():
    rng = np.random.default_rng(0)
    unburned = 0.04 + rng.normal(0, 0.02, 9000)   # whole scene dried a little between dates
    burned = rng.uniform(0.3, 0.7, 1000)
    d = np.concatenate([unburned, burned])
    off = burn.background_offset(d)
    assert off == pytest.approx(0.04, abs=0.005)
    cls = burn.classify(burn.dnbr(np.zeros_like(d), -d, offset=off))  # dNBR = 0 - (-d) - off
    burned_frac = np.isin(cls, burn.BURNED_CLASSES).mean()
    assert burned_frac == pytest.approx(0.10, abs=0.01)


def test_class_areas():
    cls = np.array([2, 2, 3, 6, -1])
    areas = burn.class_areas_ha(cls, pixel_area_m2=400.0)  # 20 m pixels
    assert areas["Unburned"] == pytest.approx(0.08)
    assert areas["Low severity"] == pytest.approx(0.04)
    assert areas["High severity"] == pytest.approx(0.04)
