# =====================================
# Central Configuration File
# Loads:
# - Secrets from .env
# - Structured config from config.ini
# Provides:
# - redis connector
# - MySQL connector
# - LLM connector
# - App settings object
# =====================================

from urllib.parse import quote_plus
from pathlib import Path
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from openai import OpenAI, AsyncOpenAI
import configparser
import ast
from langchain.chat_models import init_chat_model


base_dir = Path(__file__).resolve().parent

# Detecting the parent directory
env_path = base_dir / ".env"

# -------------This part parses the .env file for configurations-------------#
_base_config = SettingsConfigDict(env_file=str(env_path), env_file_encoding="utf-8", extra="ignore",)


# LLM connector settings
class LLMConnSettings(BaseSettings):
    # Loads LLM connection details from .env
    model_config = _base_config

    BASE_URL: str
    API_KEY: str

    # Creates synchronous OpenAI client
    def create_sync_client(self) -> OpenAI:
        # return OpenAI(api_key=self.API_KEY, base_url=self.BASE_URL)
        # return ChatOpenAI(model=app_settings.llm.open_ai_model, api_key=self.API_KEY, base_url=self.BASE_URL, temperature=app_settings.llm.temperature)
        return init_chat_model(
            app_settings.llm.open_ai_model,
            model_provider="openai",
            base_url=self.BASE_URL,
            api_key=self.API_KEY,
            temperature=app_settings.llm.temperature
        )

    # Creates asynchronous OpenAI client 
    def create_async_client(self) -> AsyncOpenAI:
        # return AsyncOpenAI(api_key=self.API_KEY, base_url=self.BASE_URL)
        # return ChatOpenAI(model=app_settings.llm.open_ai_model, api_key=self.API_KEY, base_url=self.BASE_URL, temperature=app_settings.llm.temperature)
        return init_chat_model(
            app_settings.llm.open_ai_model,
            model_provider="openai",
            base_url=self.BASE_URL,
            api_key=self.API_KEY,
            temperature=app_settings.llm.temperature
        )
    

# -----------------.env file parsing ends-------------------#

# -------------This part parses the config.ini file for configurations-------------#
config = configparser.ConfigParser()
ini_path = base_dir / "config.ini"
config.read(ini_path)


# function to load ini file as dictionary
def load_ini_as_dict(config: configparser.ConfigParser) -> dict:
    """
    Takes a config object and converts the values into the following dict
    Output : {section_name : {value_name : value}}
    """
    data: dict = {}

    for section in config.sections():
        data.setdefault(section.lower(), {})
        for key, value in config[section].items():
            value = value.strip()

            # converting dict / list stored as string
            if value and value[0] in "{[(":
                try:
                    value = ast.literal_eval(value)
                except Exception:
                    pass

            # checking empty string
            if value == "":
                value = None

            # removing quotes
            if isinstance(value, str):
                value = value.strip("'\"")

            data[section.lower()][key.lower()] = value

    return data


class LLMSettings(BaseModel):
    # LLM behavior settings (non-secret)
    open_ai_model : str
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    seed: int | None = None
    
class AppSettings(BaseSettings):
    # Aggregates all config.ini sections into typed object
    llm: LLMSettings

    model_config = SettingsConfigDict(extra="ignore")

    @classmethod
    def load_ini(cls):
        # Loads and validates config.ini using Pydantic models
        return cls(**load_ini_as_dict(config))

# Loads structured app configuration
app_settings = AppSettings.load_ini()

# -----------------config.ini file parsing ends-------------------#
# Loads LLM connection secrets
llm_conn_settings = LLMConnSettings()

llm_async_conn = llm_conn_settings.create_async_client()
