"""
Module d'inférence pour le modèle fiqh fine-tuné.
Charge le modèle et génère des réponses aux questions fıqh.
"""

import os
from pathlib import Path

OUTPUT_DIR = Path("outputs/fiqh_model")
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

_model = None
_tokenizer = None


def _load_model():
    global _model, _tokenizer
    if _model is not None:
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    if not OUTPUT_DIR.exists() or not (OUTPUT_DIR / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"Modèle fine-tuné non trouvé dans {OUTPUT_DIR}. "
            "Lancez d'abord: python train_fiqh_model.py"
        )

    _tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        trust_remote_code=True,
        device_map="auto",
    )
    _model = PeftModel.from_pretrained(base, OUTPUT_DIR)
    _model.eval()


def is_model_available() -> bool:
    """Indique si le modèle fine-tuné est disponible."""
    return OUTPUT_DIR.exists() and (OUTPUT_DIR / "adapter_config.json").exists()


def answer(question: str, max_new_tokens: int = 2048, temperature: float = 0.3) -> str:
    """
    Génère une réponse fiqh à une question.
    Utilise le modèle fine-tuné si disponible.
    """
    _load_model()

    system = (
        "أنت عالم مسلم متخصص في فقه العبادات. أجب عن الأسئلة بذكر آراء المذاهب الأربعة "
        "(الحنفي، المالكي، الشافعي، الحنبلي) بشكل منظم. جوابك تعليمي وليس فتوى ملزمة."
    )
    prompt = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"

    inputs = _tokenizer(prompt, return_tensors="pt").to(_model.device)

    import torch
    with torch.no_grad():
        out = _model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            pad_token_id=_tokenizer.eos_token_id,
        )

    full = _tokenizer.decode(out[0], skip_special_tokens=False)
    # Extraire uniquement la réponse de l'assistant
    if "<|im_start|>assistant" in full:
        full = full.split("<|im_start|>assistant")[-1]
    if "<|im_end|>" in full:
        full = full.split("<|im_end|>")[0]
    return full.strip()
