def test_package_import():
    import jwst-cal

    assert jwst-cal is not None


def test_scientific_subpackages():
    import jwst-cal.detector
    import jwst-cal.niriss.soss.background
    import jwst-cal.niriss.soss.spectroscopy

    assert True
