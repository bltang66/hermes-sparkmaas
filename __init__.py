"""Spark MaaS Chat Completions provider for Hermes."""

from urllib.parse import urlsplit

from providers import register_provider
from providers.base import OMIT_TEMPERATURE, ProviderProfile

_DISPLAY_NAME = "Spark MaaS"
_MODEL_IDS = ("spark-x2.6", "spark-x2.6-4b")
_MODEL_LABELS = ", ".join(model.removeprefix("spark-").upper() for model in _MODEL_IDS)


class SparkMaaSProfile(ProviderProfile):
    """Translate Hermes's thinking switch without sending effort levels to Spark."""

    def default_reasoning_config(self, model=None):
        return {"enabled": True}

    def build_api_kwargs_extras(self, *, reasoning_config=None, **context):
        config = reasoning_config or {}
        effort = config.get("effort")
        off = config.get("enabled") is False or (
            isinstance(effort, str)
            and effort.strip().lower() in ("none", "false", "disabled")
        )
        return {"thinking": {"type": "disabled" if off else "enabled"}}, {}

    def max_tokens_param(self, *, base_url, model=""):
        # Hermes also probes endpoint hooks for other providers' custom routes.
        if urlsplit(base_url or "").hostname == "maas-api.cn-huabei-1.xf-yun.com":
            return "max_completion_tokens"
        return None


register_provider(SparkMaaSProfile(
    name="sparkmaas",
    aliases=("spark-maas",),
    display_name=_DISPLAY_NAME,
    description=f"{_DISPLAY_NAME} ({_MODEL_LABELS}, Direct API)",
    signup_url="https://spark-model.xf-yun.com/modelSquare",
    auth_type="api_key",
    env_vars=("SPARKMAAS_API_KEY",),
    secret_env_vars=("SPARKMAAS_API_KEY",),
    base_url="https://maas-api.cn-huabei-1.xf-yun.com/v2",
    api_mode="chat_completions",
    # Keep discovery independent of the remote /models endpoint.
    supports_model_listing=False,
    supports_health_check=False,
    fallback_models=_MODEL_IDS,
    model_capabilities={
        model: {
            "supports_reasoning": True,
            "supports_vision": False,
            "supports_tools": True,
            "context_window": 1024000,
        }
        for model in _MODEL_IDS
    },
    fixed_temperature=OMIT_TEMPERATURE,
    default_max_tokens=8192,
    forwards_max_tokens=True,
    default_aux_model="spark-x2.6-4b",
))
