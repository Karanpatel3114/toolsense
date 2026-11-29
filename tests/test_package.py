import toolsense


def test_package_imports_with_version() -> None:
    assert toolsense.__version__ == "0.1.0"
