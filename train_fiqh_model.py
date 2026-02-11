#!/usr/bin/env python3
"""
Script d'entraînement LoRA pour le modèle fiqh.
Entraîne un modèle de base (Qwen2.5) sur des questions-réponses fiqh.
Utilise le Trainer standard (sans trl) pour éviter les problèmes de compatibilité.

Usage:
    pip install -r requirements_training.txt
    python train_fiqh_model.py

Nécessite un GPU avec ~8 Go VRAM (ou CPU très lent).
"""

import os
import json
from pathlib import Path

from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, TaskType

# --- Config ---
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DATASET_PATH = "data/fiqh/dataset/fiqh_qa.jsonl"
OUTPUT_DIR = "outputs/fiqh_model"
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
EPOCHS = 3
BATCH_SIZE = 2
GRAD_ACCUM = 4
MAX_SEQ_LENGTH = 2048
USE_4BIT = True  # Réduit la VRAM


def load_fiqh_dataset(path: str):
    """Charge le dataset au format chat."""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def format_chat(example):
    """Formate un exemple en texte (format chat Qwen)."""
    msgs = example["messages"]
    text = ""
    for m in msgs:
        role = m["role"]
        content = m["content"]
        if role == "system":
            text += f"<|im_start|>system\n{content}<|im_end|>\n"
        elif role == "user":
            text += f"<|im_start|>user\n{content}<|im_end|>\n"
        elif role == "assistant":
            text += f"<|im_start|>assistant\n{content}<|im_end|>\n"
    return text


def tokenize_fn(examples, tokenizer):
    """Tokenise les exemples avec padding et truncation."""
    texts = [format_chat({"messages": msgs}) for msgs in examples["messages"]]
    out = tokenizer(
        texts,
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
        padding="max_length",
        return_tensors=None,
    )
    # Labels = input_ids, avec -100 sur les tokens de padding (ignorés dans la perte)
    labels = []
    for i, ids in enumerate(out["input_ids"]):
        label = ids.copy()
        pad_id = tokenizer.pad_token_id
        for j, tid in enumerate(ids):
            if tid == pad_id:
                label[j] = -100
        labels.append(label)
    out["labels"] = labels
    return out


def main():
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset non trouvé: {DATASET_PATH}")

    print("Chargement du tokenizer et du modèle...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {}
    if USE_4BIT:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype="float16",
            bnb_4bit_quant_type="nf4",
        )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        trust_remote_code=True,
        **model_kwargs,
    )

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)

    data = load_fiqh_dataset(DATASET_PATH)
    dataset = Dataset.from_list(data)

    tokenized = dataset.map(
        lambda x: tokenize_fn(x, tokenizer),
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenisation",
    )

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=2e-5,
        fp16=True,
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=2,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=data_collator,
    )

    print("Démarrage de l'entraînement...")
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"Modèle sauvegardé dans {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
