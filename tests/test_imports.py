def test_package_import():
    import niriss_cal

    assert niriss_cal is not None


def test_scientific_subpackages():
    import niriss_cal.detector
    import niriss_cal.soss.background
    import niriss_cal.soss.spectroscopy

    assert True
