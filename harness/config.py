import sys
from dataclasses import dataclass

# τ²-bench commit every run uses (spec §3). scripts/setup_tau2.sh checks it out.
TAU2_SHA = "96a3ef92329baf908ffe9dfe188cea34e8701d2a"

AGENT_TEMPERATURE = 0.0   # FP2 §2.3
USER_TEMPERATURE = 0.7    # FP2 §2.3
# User-simulator caps (fp4-1ey.8 #2). A customer turn is a few sentences (τ²'s simulator
# prompt asks for short, natural replies; thinking is off on the server), so 1024 tokens
# never cuts a real turn but stops a runaway generation from holding the request open.
# The per-request timeout is capped too: at most USER_TIMEOUT_S x (num_retries + 1) per turn.
USER_MAX_TOKENS = 1024
USER_TIMEOUT_S = 120


@dataclass(frozen=True)
class RunConfig:
    domain: str = "retail"
    task_id: str = ""
    policy: str = "L0"                  # L0 | L1 | L2 | L3 | L4
    r: float = 0.5                      # kept fraction of B
    seed: int = 1
    model: str = "ollama_chat/qwen2.5:7b-instruct"        # agent
    user_model: str = "ollama_chat/qwen2.5:7b-instruct"   # user simulator
    api_base: str | None = None         # agent endpoint, e.g. http://127.0.0.1:8000/v1
    user_api_base: str | None = None    # simulator endpoint; None -> same as api_base
    max_steps: int | None = None        # None -> the budgets file's cap (p99 of reference steps)
    num_retries: int = 3                # LiteLLM retries on exceptions
    timeout: int = 300                  # seconds per LLM request
    agent_max_tokens: int = 2048        # agent completion cap (spec §6.6)
    out_dir: str = "out"
    tokenizer: str = "cl100k"           # tokens.configure spec, e.g. "qwen3.5-9b" or hf:<repo>@<sha>
    budgets_file: str | None = None     # budgets/<model-slug>.json; None -> computed for this task
    model_revision: str | None = None       # HF revision of the agent model (spec §6.1); trace meta.config
    user_model_revision: str | None = None  # HF revision of the user-simulator model


def llm_args(cfg: RunConfig) -> tuple[dict, dict]:
    """Fresh (agent_args, user_args) for one episode.

    New dicts on every call: τ²'s set_seed mutates them, so sharing across episodes
    would leak seeds. With no api_base, LiteLLM uses the provider default (Ollama locally).
    """
    common = {"num_retries": cfg.num_retries, "timeout": cfg.timeout}
    agent = {"temperature": AGENT_TEMPERATURE, "max_tokens": cfg.agent_max_tokens, **common}
    user = {"temperature": USER_TEMPERATURE, "max_tokens": USER_MAX_TOKENS, **common,
            "timeout": min(cfg.timeout, USER_TIMEOUT_S)}
    if cfg.api_base:
        agent["api_base"] = cfg.api_base
    user_base = cfg.user_api_base or cfg.api_base
    if user_base:
        user["api_base"] = user_base
    return agent, user


def summarizer_args(cfg: RunConfig) -> dict:
    """LiteLLMSummarizer kwargs for L3/L4 (spec §6.4, §8): the agent's model and endpoint,
    temperature 0, the episode seed. max_tokens is the cap C, set per request."""
    return {"model": cfg.model, "api_base": cfg.api_base, "seed": cfg.seed,
            "temperature": AGENT_TEMPERATURE, "num_retries": cfg.num_retries,
            "timeout": cfg.timeout}


def quiet_logs(level: str = "WARNING") -> None:
    """Log at `level` and above only (fp4-1ey.8 #4). τ² logs every step and tool call at
    DEBUG through loguru, whose default sink is stderr: ~0.5-1 GB per SLURM .out over a
    shard. LiteLLM's Python loggers get the same level, and its "Give Feedback" banner,
    printed on every exception, is switched off. preflight.py does the same at ERROR."""
    import logging

    import litellm
    from loguru import logger

    logger.remove()
    logger.add(sys.stderr, level=level)
    for name in ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy", "httpx"):
        logging.getLogger(name).setLevel(level)
    litellm.suppress_debug_info = True
