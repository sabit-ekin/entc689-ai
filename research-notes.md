# Research notes for step 3 (Dec 1, 2026, official sources only; recheck near class time)

## OpenRouter (for 1.8)
- One API, one key, many providers. Credits in USD; no markup on inference ("there is no markup on inference pricing", https://openrouter.ai/docs/faq); fee on buying credits: 5.5% (min $0.80), crypto 5%. BYOK: no fee on first $25,000/month, then 5%.
- Free models: ids end in `:free` (e.g. `google/gemma-4-31b-it:free`); router `openrouter/free`. Limits (https://openrouter.ai/docs/api/reference/limits): 20 req/min; 50 req/day if < 10 credits bought, 1,000/day with >= 10.
- Base URL `https://openrouter.ai/api/v1`; `POST /api/v1/chat/completions` (OpenAI-compatible; docs now lead with `/api/v1/responses`). Header `Authorization: Bearer <OPENROUTER_API_KEY>`; optional `HTTP-Referer`, `X-OpenRouter-Title` (old `X-Title` still supported).
- `GET /api/v1/models`: fields `id`, `context_length`, `pricing` (`pricing.prompt`, `pricing.completion` = USD per token as strings), `supported_parameters`.
- Ids checked 2026-12-01: `anthropic/claude-sonnet-5.5` (0.000002 / 0.00001), `openai/gpt-6.2-sol` (0.000002 / 0.00001), `google/gemini-4-neon` (0.000003 / 0.000015), `qwen/qwen3.8-27b`, `deepseek/deepseek-v4.1-flash`, `meta-llama/llama-3.3-70b-instruct`.
- Fallbacks: `"models": [...]` (OpenAI SDK: `extra_body`); billed at the model that answered. Provider prefs object `provider`: `order`, `only`, `ignore`, `allow_fallbacks`, `require_parameters`, `data_collection` ("allow"/"deny"), `zdr`, `sort` ("price"/"throughput"/"latency"), `max_price`.
- Structured outputs: `response_format: {"type": "json_schema", "json_schema": {"name", "strict", "schema"}}`; support varies, pair with `provider.require_parameters: true`.
- Streaming: `"stream": true`, SSE, ends `data: [DONE]`, usage in final chunk. Usage fields: `prompt_tokens`, `completion_tokens`, `total_tokens`, `cost`.
- Limits/errors: 402 insufficient credits, 429 rate limit (honor `Retry-After`). Logging: metadata only by default. ZDR per request `"provider": {"zdr": true}` or account settings (https://openrouter.ai/docs/guides/features/zdr).

## Codex plugin for Claude Code (for 1.10) — https://github.com/openai/codex-plugin-cc
- Install in Claude Code: `/plugin marketplace add openai/codex-plugin-cc`, `/plugin install codex@openai-codex`, `/reload-plugins`, `/codex:setup`.
- Needs ChatGPT subscription (Free counts) or OpenAI API key; Node.js 18.18+; local `codex` CLI (`npm install -g @openai/codex`, `codex login`).
- Commands: `/codex:review` (read-only review of current changes or `--base <ref>`), `/codex:adversarial-review` (steerable, challenges design), `/codex:rescue` (hand a task to Codex), `/codex:transfer`, `/codex:status`, `/codex:result`, `/codex:cancel`; optional review gate `/codex:setup --enable-review-gate`. Subagent `codex:codex-rescue`.

## Advisor tool (for 1.10) — https://code.claude.com/docs/en/advisor and https://platform.claude.com/docs/en/agents-and-tools/tool-use/advisor-tool
- A second, usually stronger model the working model consults at key moments; it receives the full conversation including every tool call and result; Claude decides when to call it. Experimental.
- Claude Code: `/advisor opus` (or `/advisor` for a picker), setting `"advisorModel": "opus"`, `claude --advisor opus`; `/advisor off`.
- API: tool type `advisor_20260301`, name `advisor`, beta header `advisor-tool-2026-03-01`; advisor must rank at or above the main model.
- Cost: advisor calls billed at the advisor's rates on top of the main model; typical advisor output 400 to 700 tokens; calls at decision points, so cheap main + strong advisor usually costs less than strong model throughout.
- Usage pattern: consult before committing to an approach, when an error recurs, and before declaring done; make the result durable first.

## Agent-building platforms (for 1.9), URLs loaded 2026-12-01
Drops/renames: Flowise sunset (EOL Aug 31, 2026); OpenAI Agent Builder shut down Nov 30, 2026 (use Agents SDK / Agents API); Bedrock Agents -> "Bedrock Agents Classic", use Amazon Bedrock AgentCore; Vertex AI Agent Builder -> Gemini Enterprise Agent Platform; Azure AI Foundry Agent Service -> Microsoft Foundry Agent Service; AutoGen + Semantic Kernel -> Microsoft Agent Framework.
Recommended 12:
- No-code: n8n https://n8n.io/ (fair-code, self-host free); Langflow https://www.langflow.org/ (MIT); Dify https://dify.ai/ (source-available, Sandbox free); Zapier Agents https://zapier.com/agents (Free plan 400 activities/month).
- Hosted: Gemini Enterprise Agent Platform https://docs.cloud.google.com/vertex-ai/generative-ai/docs/agent-builder/overview; Microsoft Foundry Agent Service https://learn.microsoft.com/en-us/azure/ai-foundry/agents/overview; Amazon Bedrock AgentCore https://aws.amazon.com/bedrock/agentcore/; Claude Managed Agents (beta) https://platform.claude.com/docs/en/managed-agents/overview.
- Code: LangGraph https://www.langchain.com/langgraph (MIT); OpenAI Agents SDK https://openai.github.io/openai-agents-python/ (MIT); Claude Agent SDK https://code.claude.com/docs/en/agent-sdk/overview; smolagents https://huggingface.co/docs/smolagents/index (Apache 2.0).
Alternates: Make AI Agents https://www.make.com/en/ai-agents, Copilot Studio, Google ADK https://adk.dev/, CrewAI https://docs.crewai.com/, Pydantic AI, Microsoft Agent Framework, LlamaIndex, Strands Agents, Relevance AI, Lindy.
