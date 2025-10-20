"""Configuration settings for the voice agent."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )

    # Groq API
    groq_api_key: str
    groq_model: str = "llama-3.3-70b-versatile"  # Fast and capable

    # Twilio
    twilio_account_sid: str
    twilio_auth_token: str
    twilio_phone_number: str

    # Application
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    debug: bool = False

    # Agent settings
    max_conversation_turns: int = 15
    conversation_timeout_seconds: int = 300  # 5 minutes


# Global settings instance
settings = Settings()
