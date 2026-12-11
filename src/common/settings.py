"""Runtime settings from the environment. Secrets are SecretStr: never printed."""
import os
from pathlib import Path

from pydantic import SecretStr, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict

TOKEN_PREFIX = "NIMBUS_TOKEN_"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore")

    app_database_url: SecretStr | None = None
    domain_database_url: SecretStr | None = None
    openrouter_api_key: SecretStr = SecretStr("")
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    config: str = "baseline"
    config_dir: Path = Path("config")
    data_dir: Path = Path("data")
    models_dir: Path = Path("/opt/models")
    prompts_dir: Path = Path("prompts")

    domain_base_url: str = "http://domain:8001"
    phoenix_base_url: str = "http://phoenix:6006"  # empty: no export to Phoenix (spans still go to Postgres)
    trace_export_sync: bool = False  # tests: write spans on span end instead of in a background batch
    faults_enabled: bool = False
    git_sha: str = "unknown"

    @computed_field(repr=False)  # type: ignore[prop-decorator]
    @property
    def tokens(self) -> dict[str, str]:
        """Opaque token -> user_id, read from NIMBUS_TOKEN_<USER> variables."""
        return {
            value: key[len(TOKEN_PREFIX):].lower()
            for key, value in os.environ.items()
            if key.startswith(TOKEN_PREFIX) and value
        }


def get_settings() -> Settings:
    return Settings()


__all__ = ["Settings", "get_settings"]
