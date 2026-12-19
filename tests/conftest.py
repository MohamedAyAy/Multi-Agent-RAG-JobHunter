import pytest

from jobhunter.config import TEMPLATES, load_settings


@pytest.fixture
def settings(tmp_path):
    s = load_settings(TEMPLATES / "settings.yaml").use_mock()
    s.paths.data_dir = str(tmp_path / "data")
    s.paths.output_dir = str(tmp_path / "out")
    return s


@pytest.fixture
def profile():
    return TEMPLATES / "master_profile.md"


@pytest.fixture
def conditions():
    return TEMPLATES / "conditions.yaml"
