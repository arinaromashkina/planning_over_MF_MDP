import numpy as np
import pytest
from mf_mdp.study.calibration import chronological_parts, fit_affine_calibrator


def test_internal_split_preserves_ties_and_excludes_test():
    times = np.array([0, 1, 2, 3, 4, 5, 6, 6, 7, 8, 9, 10])
    roles = np.array([1]*10+[2, 3])
    p = chronological_parts(np.zeros(12), times, roles)
    assert p[6] == p[7] == 1
    assert p[8] == 2 and p[10] == 3 and p[11] == -1
    assert times[p == 0].max() < times[p == 1].min()
    assert times[p == 1].max() < times[p == 2].min()


def test_calibration_corrects_prevalence_and_rejects_missing_class():
    pytest.importorskip("scipy")
    z = np.zeros(1000)
    y = np.r_[np.ones(800), np.zeros(200)]
    a, b = fit_affine_calibrator(z, y)
    assert a > 0
    assert 1/(1+np.exp(-b)) == pytest.approx(.8, abs=.002)
    with pytest.raises(ValueError):
        fit_affine_calibrator(z, np.ones(1000))
