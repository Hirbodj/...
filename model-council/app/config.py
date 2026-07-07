"""Application configuration, loaded entirely from environment variables.

Every setting has a sane default so the service boots in a bare
docker-compose environment. Secrets are never hardcoded — see .env.example
for the full list of variables.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings resolved from the process environment."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LiteLLM gateway
    litellm_base_url: str = "http://litellm:4000"
    litellm_api_key: str = ""

    # Langfuse tracing (optional — no-op when keys are absent)
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://langfuse-web:3000"

    # Council composition (model *aliases* defined in litellm-config.yaml)
    council_models: str = "claude,gemini,gpt"
    critic_model: str = "claude"
    synthesizer_model: str = "gpt"

    # HTTP behaviour
    request_timeout_seconds: float = 120.0

    @property
    def council_models_list(self) -> list[str]:
        """The COUNCIL_MODELS csv parsed into a clean list."""
        return [m.strip() for m in self.council_models.split(",") if m.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return the cached process-wide settings instance."""
    return Settings()
