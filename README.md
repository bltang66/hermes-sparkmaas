# Spark MaaS for Hermes

A standalone model-provider plugin for direct access to iFlytek Spark models via MaaS.

## Installation

Install from the standalone repository:

```text
hermes plugins install https://github.com/bltang66/hermes-sparkmaas
```

For a local installation, copy this directory to `plugins/model-providers/sparkmaas` inside the Hermes
profile you intend to use. The directory must contain `__init__.py` and
`plugin.yaml`. Restart Hermes after installing it.

Set `SPARKMAAS_API_KEY` through Hermes's credential configuration for that
profile, using the MaaS API key without the `Bearer ` prefix. Select
**Spark MaaS** with `hermes model`, then choose a model. The provider ID remains
`sparkmaas`. A successful chat
verifies the credential; the static model list is not an authentication check.

The plugin uses `https://maas-api.cn-huabei-1.xf-yun.com/v2` and the Chat
Completions protocol. This is the MaaS endpoint, not the separate Coding Plan
endpoint. It provides a curated model list and skips the `/models` doctor
probe, so model selection does not depend on remote discovery.

## Thinking and output

Thinking is enabled by default. Hermes's thinking-off setting (`enabled:
false` or effort `none`) sends `thinking: {"type":"disabled"}`. Thinking-on
sends `thinking: {"type":"enabled"}`. Other enabled Hermes effort levels all
mean thinking-on here; this plugin does not send `reasoning_effort` or claim
distinct Chat effort tiers. The provider's `auto` mode is not exposed as a
separate Hermes control in this version.

Main agent chat requests omit temperature and use `max_completion_tokens`.
Their default output budget is 8192 tokens, including reasoning; an explicit
Hermes output budget takes precedence. A long reasoning response may require
a larger budget. The auxiliary model is `spark-x2.6-4b`; Hermes manages auxiliary
request parameters separately. The plugin opts auxiliary requests into forwarding
an explicit output budget. On the tested Hermes versions, the auxiliary path uses
Spark's legacy-compatible `max_tokens` field; omitting the budget leaves the
service default in effect. Auxiliary temperature handling remains managed by Hermes.

## Data and credentials

Hermes sends prompts, conversation history, any enabled tool declarations and
results, and the API key for authentication to the Spark MaaS API at
`maas-api.cn-huabei-1.xf-yun.com`. Requests may consume the user's MaaS quota.
The plugin declares its API-key variable and leaves credential resolution to
Hermes. It does not read credential files, add tools or telemetry, start
background processes, or update itself.

## Development

The picker lists models in the order declared in `_MODEL_IDS` in `__init__.py`.
When adding a model, check that its capabilities match the shared defaults
and update the catalog expectations in the tests.

The manifest targets Hermes 1.0.0 or newer. Use Hermes's managed test environment
and canonical runner from the Hermes checkout:

```text
scripts/run_tests.sh /path/to/hermes-sparkmaas/tests/test_sparkmaas.py -q
```

Run the catalog check with:

```text
hermes plugins validate /path/to/hermes-sparkmaas --install-deps
```

Source references: [Spark model platform](https://spark-model.xf-yun.com/modelSquare),
[Chat API](https://maas.xfyun.cn/doc/guide/3%E3%80%81API%20%E6%8E%A5%E5%8F%A3/3.1%20%E6%98%9F%E7%81%AB%E6%A8%A1%E5%9E%8B%20API/3.1.1%20Chat.html),
[Hermes model-provider interface](https://hermes-agent.nousresearch.com/docs/developer-guide/model-provider-plugin).
