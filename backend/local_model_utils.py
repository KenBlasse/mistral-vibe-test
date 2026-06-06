import os
from typing import Optional, List, Dict, Any
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch
from accelerate import infer_auto_device_map, init_empty_weights
from threading import Lock


class LocalMistralModel:
    """Klasse für die Verwaltung lokaler Mistral-Modelle."""
    
    _instance = None
    _lock = Lock()
    
    def __new__(cls, model_name: str = "mistral-7b", device: str = "auto"):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance
    
    def __init__(self, model_name: str = "mistral-7b", device: str = "auto"):
        if self._initialized:
            return
        
        self.model_name = model_name
        self.device = device
        self.tokenizer = None
        self.model = None
        self.generator = None
        self._load_model()
        self._initialized = True
    
    def _load_model(self):
        """Lädt das lokale Mistral-Modell."""
        try:
            print(f"Lade Modell: {self.model_name}")
            
            # Lade Tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            
            # Lade Modell mit Accelerate für bessere GPU-Nutzung
            device_map = infer_auto_device_map(
                model_name=self.model_name,
                max_memory={0: "14GiB", "cpu": "30GiB"},
                no_split_module_classes=["MistralDecoderLayer"]
            )
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                device_map=device_map,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                low_cpu_mem_usage=True,
            )
            
            # Erstelle Text-Generierungs-Pipeline
            self.generator = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device_map=device_map,
            )
            
            print(f"Modell {self.model_name} erfolgreich geladen.")
            
        except Exception as e:
            print(f"Fehler beim Laden des Modells: {e}")
            raise
    
    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_new_tokens: int = 2048,
        **kwargs
    ) -> str:
        """Generiert Text mit dem lokalen Modell."""
        if not self.generator:
            raise RuntimeError("Modell nicht geladen.")
        
        try:
            # Mistral-spezifische Formatierung
            messages = [
                {"role": "user", "content": prompt}
            ]
            
            # Tokenisierung und Generierung
            terminators = [
                self.tokenizer.eos_token_id,
                self.tokenizer.convert_tokens_to_ids("<|im_end|>")
            ]
            
            outputs = self.generator(
                messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                eos_token_id=terminators,
                **kwargs
            )
            
            # Extrahiere generierten Text
            generated_text = outputs[0]["generated_text"]
            
            # Entferne den Prompt aus der Antwort
            if generated_text.startswith(prompt):
                generated_text = generated_text[len(prompt):]
            
            return generated_text.strip()
            
        except Exception as e:
            print(f"Fehler bei der Generierung: {e}")
            raise
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_new_tokens: int = 2048,
        **kwargs
    ) -> str:
        """Führt einen Chat mit dem lokalen Modell durch."""
        if not self.generator:
            raise RuntimeError("Modell nicht geladen.")
        
        try:
            # Mistral-spezifische Chat-Formatierung
            formatted_prompt = self._format_chat_prompt(messages)
            
            return self.generate(
                formatted_prompt,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                **kwargs
            )
            
        except Exception as e:
            print(f"Fehler im Chat: {e}")
            raise
    
    def _format_chat_prompt(self, messages: List[Dict[str, str]]) -> str:
        """Formatiert Nachrichten für Mistral-Chat."""
        prompt = ""
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            
            if role == "user":
                prompt += f"[INST] {content} [/INST]\n"
            elif role == "assistant":
                prompt += f"{content}\n"
            else:
                prompt += f"[SYSTEM] {content} [/SYSTEM]\n"
        
        # Füge einen abschließenden [INST] für die Assistanten-Antwort hinzu
        if messages and messages[-1].get("role") == "user":
            prompt += ""
        
        return prompt.strip()
    
    def get_model_info(self) -> Dict[str, Any]:
        """Gibt Informationen über das geladene Modell zurück."""
        return {
            "model_name": self.model_name,
            "device": self.device,
            "is_loaded": self.model is not None,
            "tokenizer_loaded": self.tokenizer is not None,
        }


# Singleton-Instanz für einfache Nutzung
_local_mistral = None


def get_local_mistral(model_name: str = "mistral-7b") -> LocalMistralModel:
    """Gibt die Singleton-Instanz des lokalen Mistral-Modells zurück."""
    global _local_mistral
    if _local_mistral is None:
        _local_mistral = LocalMistralModel(model_name)
    return _local_mistral
