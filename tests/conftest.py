import pytest
from pathlib import Path
from microwave_rag.utils import load_config, AppConfig


@pytest.fixture(scope="session")
def project_root() -> Path:
    return Path(__file__).parent.parent


@pytest.fixture(scope="session")
def app_config(project_root: Path) -> AppConfig:
    return load_config(
        project_root / "configs" / "default.yaml",
        project_root / "configs" / "chunking.yaml",
    )


@pytest.fixture(scope="session")
def fixtures_dir(project_root: Path) -> Path:
    return project_root / "tests" / "fixtures"
