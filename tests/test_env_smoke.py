"""Smoke tests verifying the MFP-TDA package and core TDA dependencies."""


def test_package_import() -> None:
    import mfptda

    assert mfptda.__version__ == "0.1.0"


def test_core_dependencies() -> None:
    import gudhi
    import h5py
    import medmnist
    import numpy as np
    import persim
    import scipy
    import skimage
    import sklearn

    assert int(np.__version__.split(".")[0]) < 2
    assert hasattr(gudhi, "CubicalComplex")
    assert all(m is not None for m in (h5py, medmnist, persim, scipy, skimage, sklearn))
