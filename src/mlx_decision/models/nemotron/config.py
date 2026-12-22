"""What a Nemotron 3.5 Decision folder declares, read from its files.

Detection uses it too, so it imports nothing heavy.
"""

import hashlib
import json
from pathlib import Path

ARCHITECTURE = "NemotronForDecision"
RELEASE = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"
READOUT_ID = 100  # <SPECIAL_100>, the prompt's last token, where the answer is read
STATE_END_ID = 101  # <SPECIAL_101>, after the state
# The most tokens a question with its state may have (the release's limit).
INPUT_TOKEN_LIMIT = 131072
# ``config.json`` settings with one supported value (left out: that value).
MODEL_SETTINGS = {
    "model_type": "ministral3",
    "hidden_act": "silu",
    "attention_bias": False,
    "mlp_bias": False,
    "is_causal": False,
    "sliding_window": None,
    "tie_word_embeddings": False,
}
# ``decision.json`` as released, the answer codes (``labels``) aside.
DECISION_SETTINGS = {
    "temperature": {"choice": 1.0, "score": 1.0, "noul": 1.0},
    "noul_options": ["false", "true"],
    "max_candidates_per_read": 1024,
    "max_questions": 512,
    "max_input_tokens": INPUT_TOKEN_LIMIT,
    "readout_token_id": READOUT_ID,
    "state_end_token_id": STATE_END_ID,
    "decision_attention_layout": "state_sees_own_question",
}
TEMPLATE_FILE = "decision_template.jinja"
# The prompt template that ``prompt`` writes out.
TEMPLATE_SHA256 = "46c2631b0e2ea5b3e96263222099f018c63c66c44acae75c646b3c3adc415bf8"


def _read(file: Path) -> dict | None:
    if not file.exists():
        return None
    try:
        config = json.loads(file.read_text())
    except ValueError:
        return None
    return config if isinstance(config, dict) else None


def is_nemotron(path: Path) -> bool:
    """Whether ``config.json`` names the model and ``decision.json`` is there."""
    config = _read(path / "config.json")
    names = config.get("architectures") if config else None
    return isinstance(names, list) and ARCHITECTURE in names and (path / "decision.json").exists()


def read_codes(path: Path) -> list[str]:
    """The answer codes; refuses a folder with a setting this family does not
    apply, naming it (from the JSON files alone)."""
    config = _read(path / "config.json") or {}
    if "quantization_config" in config:
        raise ValueError(
            f"{path}: this quantized release is made for NVIDIA GPUs; use {RELEASE}, "
            "which mlx-decision convert quantizes for MLX"
        )
    for key, value in MODEL_SETTINGS.items():
        if config.get(key, value) != value:
            raise ValueError(
                f"{path}: config.json's {key} is {config[key]!r}; only {value!r} is supported"
            )
    decision = _read(path / "decision.json")
    if decision is None:
        raise ValueError(f"{path}: decision.json is not a JSON object")
    unknown = sorted(decision.keys() - DECISION_SETTINGS.keys() - {"labels"})
    if unknown:
        raise ValueError(
            f"{path}: decision.json has settings no family here applies ({', '.join(unknown)})"
        )
    for key, value in DECISION_SETTINGS.items():
        if decision.get(key) != value:
            raise ValueError(
                f"{path}: decision.json's {key} is {decision.get(key)!r}; "
                f"only {value!r} is supported"
            )
    labels = decision.get("labels")
    codes = labels.get("choice") if isinstance(labels, dict) else None
    if (
        not isinstance(codes, list)
        or len(codes) < 2
        or not all(isinstance(code, str) and code for code in codes)
        or len(set(codes)) != len(codes)
        or labels != {"choice": codes, "score": codes, "noul": codes[:2]}
    ):
        raise ValueError(
            f"{path}: decision.json's labels must be one list of distinct answer codes for "
            "choice and score, and its first two for noul"
        )
    return codes


def check_template(path: Path) -> None:
    """Refuse a folder with another prompt template than the one written here."""
    template = (path / TEMPLATE_FILE).read_bytes()
    if hashlib.sha256(template).hexdigest() != TEMPLATE_SHA256:
        raise ValueError(f"{path}: {TEMPLATE_FILE} is not the prompt template known here")
