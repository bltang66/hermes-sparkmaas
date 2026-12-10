"""Spark MaaS Chat Completions provider for Hermes."""

from urllib.parse import urlsplit

from providers import register_provider
from providers.base import OMIT_TEMPERATURE, ProviderProfile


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
    display_name="SparkMaaS",
    description="iFlytek Spark X2.6 and X2.6-4B via MaaS Chat Completions",
    signup_url="https://spark-model.xf-yun.com/modelSquare",
    auth_type="api_key",
    env_vars=("SPARKMAAS_API_KEY",),
    secret_env_vars=("SPARKMAAS_API_KEY",),
    base_url="https://maas-api.cn-huabei-1.xf-yun.com/v2",
    api_mode="chat_completions",
    # This plugin deliberately offers a curated two-model catalog.
    supports_model_listing=False,
    supports_health_check=False,
    fallback_models=("spark-x2.6", "spark-x2.6-4b"),
    model_capabilities={
        model: {
            "supports_reasoning": True,
            "supports_vision": False,
            "supports_tools": True,
            "context_window": 1024000,
        }
        for model in ("spark-x2.6", "spark-x2.6-4b")
    },
    fixed_temperature=OMIT_TEMPERATURE,
    default_max_tokens=8192,
    forwards_max_tokens=True,
    default_aux_model="spark-x2.6-4b",
))
