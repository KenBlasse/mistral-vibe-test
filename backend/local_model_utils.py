import os
from typing import Dict, List, Any
from threading import Lock

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# Default-HF-Repo-ID. Über LOCAL_MODEL_NAME (.env) überschreibbar.
DEFAULT_MODEL_NAME = os.getenv("LOCAL_MODEL_NAME", "mistralai/Mistral-7B-Instruct-v0.3")


class LocalMistralModel:
    """Lädt und betreibt ein lokales Mistral-Modell über Hugging Face Transformers."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self._load_model()

    def _load_model(self):
        """Lädt Tokenizer und Modell. device_map='auto' verteilt auf GPU/CPU."""
        print(f"Lade Modell: {self.model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            device_map="auto",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            low_cpu_mem_usage=True,
        )
        self.model.eval()

        print(f"Modell {self.model_name} erfolgreich geladen.")

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_new_tokens: int = 2048,
        **kwargs,
    ) -> str:
        """Führt einen Chat durch. Nutzt das Chat-Template des Tokenizers."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Modell nicht geladen.")

        # Mistral-Instruct-Modelle unterstützen keine 'system'-Rolle im Template;
        # System-Nachrichten werden in die erste User-Nachricht gefaltet.
        normalized = self._normalize_messages(messages)

        inputs = self.tokenizer.apply_chat_template(
            normalized,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(self.model.device)

        return self._generate(inputs, temperature, max_new_tokens, **kwargs)

    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_new_tokens: int = 2048,
        **kwargs,
    ) -> str:
        """Generiert eine Antwort auf einen einzelnen Prompt (für RAG)."""
        return self.chat(
            [{"role": "user", "content": prompt}],
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            **kwargs,
        )

    def _generate(self, inputs, temperature: float, max_new_tokens: int, **kwargs) -> str:
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            **kwargs,
        }
        # temperature=0 würde Sampling fehlschlagen lassen -> greedy.
        if temperature and temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature)
        else:
            gen_kwargs.update(do_sample=False)

        with torch.no_grad():
            output_ids = self.model.generate(inputs, **gen_kwargs)

        # Nur die neu generierten Tokens dekodieren (Prompt abschneiden).
        new_tokens = output_ids[0][inputs.shape[-1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    @staticmethod
    def _normalize_messages(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        system_parts = [m["content"] for m in messages if m.get("role") == "system"]
        rest = [m for m in messages if m.get("role") != "system"]

        if system_parts and rest and rest[0].get("role") == "user":
            prefix = "\n\n".join(system_parts)
            rest = [{"role": "user", "content": f"{prefix}\n\n{rest[0]['content']}"}] + rest[1:]
        return rest or [{"role": "user", "content": ""}]

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "is_loaded": self.model is not None,
            "tokenizer_loaded": self.tokenizer is not None,
        }


# Cache der geladenen Modelle pro Modellname (vermeidet Mehrfach-Laden).
_models: Dict[str, LocalMistralModel] = {}
_lock = Lock()


def get_local_mistral(model_name: str = None) -> LocalMistralModel:
    """Gibt eine (gecachte) Instanz des angeforderten lokalen Modells zurück."""
    name = _resolve_model_name(model_name)
    with _lock:
        if name not in _models:
            _models[name] = LocalMistralModel(name)
        return _models[name]


def loaded_model_names() -> List[str]:
    """Namen der bereits geladenen Modelle (ohne ein Laden auszulösen)."""
    with _lock:
        return list(_models.keys())


def _resolve_model_name(model_name: str) -> str:
    """Mappt Kurznamen auf echte HF-Repo-IDs; lässt vollständige IDs unverändert."""
    if not model_name:
        return DEFAULT_MODEL_NAME
    aliases = {
        "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.3",
        "mixtral-8x7b": "mistralai/Mixtral-8x7B-Instruct-v0.1",
    }
    return aliases.get(model_name, model_name)
