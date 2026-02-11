# Entraînement du modèle fiqh (المرشد الفقهي)

Ce guide explique comment entraîner votre propre modèle sur des questions de fiqh (المذاهب الأربعة).

## Prérequis

- **Python 3.10+**
- **GPU recommandé** : NVIDIA avec ~8 Go VRAM (ou CPU, très lent)
- **Espace disque** : ~5 Go pour le modèle de base + dataset

## Étape 1 : Installer les dépendances d'entraînement

```bash
pip install -r requirements_training.txt
```

## Étape 2 : Vérifier le dataset

Le dataset se trouve dans `data/fiqh/dataset/fiqh_qa.jsonl`.

Chaque ligne est un objet JSON au format :

```json
{
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "سؤالك الفقهي"},
    {"role": "assistant", "content": "جواب مفصل بجدول المذاهب الأربعة"}
  ]
}
```

**Vous pouvez enrichir le dataset** en ajoutant des lignes. Plus il y a d'exemples (idéalement validés par des علماء), meilleur sera le modèle.

## Étape 3 : Lancer l'entraînement

```bash
python train_fiqh_model.py
```

L'entraînement :
- Télécharge le modèle de base **Qwen2.5-1.5B-Instruct** (première fois)
- Applique LoRA (fine-tuning léger)
- Sauvegarde le résultat dans `outputs/fiqh_model/`

Durée indicative : ~15–30 min sur GPU 8 Go, plusieurs heures sur CPU.

## Étape 4 : Utiliser le modèle dans l'app

Une fois l'entraînement terminé, l'application Flask utilisera **automatiquement** le modèle local dès que le dossier `outputs/fiqh_model/` existe.

- Vous n'avez plus besoin de clé Groq
- Laissez le champ « مفتاح الوصول » vide

Pour revenir à Groq : supprimez ou renommez le dossier `outputs/fiqh_model/`.

## Résumé des fichiers

| Fichier | Rôle |
|---------|------|
| `data/fiqh/dataset/fiqh_qa.jsonl` | Dataset questions-réponses |
| `train_fiqh_model.py` | Script d'entraînement LoRA |
| `inference_fiqh.py` | Chargement et inférence du modèle |
| `outputs/fiqh_model/` | Modèle fine-tuné (créé après l'entraînement) |

## Enrichir le modèle

Pour améliorer les réponses :

1. **Ajoutez des exemples** dans `fiqh_qa.jsonl` (format identique)
2. **Relancez** `python train_fiqh_model.py`
3. Le nouveau modèle remplace l'ancien dans `outputs/fiqh_model/`

Idéalement, faites valider vos exemples par des علماء أو طلبة علم موثوقين.
