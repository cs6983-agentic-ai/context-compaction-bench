from dataclasses import dataclass

# τ²-bench commit every run uses (spec §3). scripts/setup_tau2.sh checks it out.
TAU2_SHA = "96a3ef92329baf908ffe9dfe188cea34e8701d2a"


@dataclass(frozen=True)
class RunConfig:
    domain: str = "retail"
    task_id: str = ""
    policy: str = "L0"           # L0 | L1 | L2
    r: float = 0.5               # kept fraction of B
    seed: int = 1
    model: str = "ollama_chat/qwen2.5:7b-instruct"
    user_model: str = "ollama_chat/qwen2.5:7b-instruct"
    api_base: str | None = None  # e.g. http://localhost:11434 (Ollama default via litellm)
    out_dir: str = "out"
