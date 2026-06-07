Traducteur d'emails professionnels (chatbot multilingue)

1. Objectif du projet

Ce projet est un **chatbot de traduction automatique** dédié aux emails professionnels.

Il permet à un utilisateur de :

- coller le texte d'un email,
- choisir une **langue source** et une **langue cible** parmi 5 langues (FR, EN, DE, IT, ES),
- obtenir une **traduction automatique** adaptée au contexte professionnel via une interface web (Gradio).

L'objectif est de **faciliter la communication** avec des collègues, clients ou partenaires internationaux, en intégrant un modèle de traduction avancé dans un flux de travail concret (rédaction/lecture d'emails).



 2. Aperçu technique

Le projet s'appuie sur :

- le modèle multilingue **NLLB-200** (No Language Left Behind) de Meta, disponible sur Hugging Face (`facebook/nllb-200-distilled-600M`),
- la bibliothèque **Transformers** de Hugging Face pour le chargement du modèle, la tokenisation, la génération et le fine-tuning,
- **datasets** pour charger et manipuler les données (Enron + dataset synthétique),
- **Gradio** pour fournir une interface utilisateur simple (chatbot de traduction),
- un **fine-tuning de démonstration** sur un petit dataset synthétique (paires source/cible).

Le dataset **`amanneo/enron-mail-corpus-mini`** est utilisé comme source d'emails professionnels pour la démonstration.



3. Prérequis

 3.1. Environnement recommandé

- Python 3.9+  
- GPU recommandé (par ex. Google Colab avec GPU T4/P100)

 3.2. Installation des dépendances

Toutes les dépendances sont listées dans `requirements.txt` :

text
datasets
transformers
evaluate
sacrebleu
accelerate
bitsandbytes
gradio


Installation :

bash
pip install -r requirements.txt


En environnement Colab, vous pouvez aussi exécuter :

python
!pip install -q datasets transformers evaluate sacrebleu accelerate bitsandbytes gradio




4. Données utilisées

 4.1. Dataset Enron (emails professionnels)

Pour illustrer le cas d'usage, le projet utilise le dataset :

- `amanneo/enron-mail-corpus-mini` sur Hugging Face (corpus d'emails Enron).

Il est chargé avec :

python
from datasets import load_dataset, Features, Value

explicit_features = Features({
    'id': Value('float64'),
    'email_type': Value('string'),
    'text': Value('string'),
    'mail_length': Value('int64'),
})

ds = load_dataset("amanneo/enron-mail-corpus-mini",
                  features=explicit_features,
                  verification_mode='no_checks')

train_ds = ds["train"]
test_ds  = ds["test"]


Ces emails sont utilisés pour :

- illustrer des exemples de mails professionnels,
- tester la traduction du chatbot.

 4.2. Dataset synthétique pour le fine-tuning

Un petit dataset synthétique est construit à partir de paires **source (anglais)** / **cible (français)** pour démontrer le fine-tuning :

python
from datasets import Dataset

synthetic_pairs = [
    {"src": "I hope this message finds you well.",
     "tgt": "J'espère que ce message vous trouve en bonne santé."},
    {"src": "Thank you for your time.",
     "tgt": "Je vous remercie pour votre temps."},
    {"src": "I am writing to request information about the project.",
     "tgt": "Je vous écris pour demander des informations sur le projet."},
    
]

synthetic_dataset = Dataset.from_list(synthetic_pairs)


Ce dataset sert uniquement à un **fine-tuning de démonstration** (très petit). Pour un vrai système de production, il faudrait un dataset parallèle plus large (OPUS, WMT, etc.).



 5. Modèle et entraînement

 5.1. Chargement du modèle NLLB-200

python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

model_name = "facebook/nllb-200-distilled-600M"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)


5.2. Prétraitement / tokenisation

python
max_length = 128

def preprocess_function(examples):
    inputs = examples["src"]
    targets = examples["tgt"]

    # Tokenisation source
    model_inputs = tokenizer(inputs, max_length=max_length, truncation=True)

    # Tokenisation cible
    labels = tokenizer(targets, max_length=max_length, truncation=True)

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

tokenized_synthetic_dataset = synthetic_dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=synthetic_dataset.column_names
)


5.3. Split train / évaluation

python
from sklearn.model_selection import train_test_split

train_idx, eval_idx = train_test_split(
    range(len(tokenized_synthetic_dataset)),
    test_size=0.2,
    random_state=42
)

train_dataset = tokenized_synthetic_dataset.select(train_idx)
eval_dataset  = tokenized_synthetic_dataset.select(eval_idx)


 5.4. Configuration d'entraînement

python
from transformers import Seq2SeqTrainingArguments, DataCollatorForSeq2Seq

training_args = Seq2SeqTrainingArguments(
    output_dir="./nllb_finetuned_demo",
    learning_rate=2e-5,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    weight_decay=0.01,
    save_total_limit=1,
    num_train_epochs=1,
    predict_with_generate=True,
    fp16=torch.cuda.is_available(),
    push_to_hub=False,
    logging_dir='./logs',
    logging_steps=1,
)

data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)


 5.5. Fine-tuning

python
from transformers import Seq2SeqTrainer

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=data_collator,
    tokenizer=tokenizer,
)

trainer.train()




6. Fonction de traduction

Une fois le modèle chargé (et éventuellement fine-tuné), la fonction de traduction est :

python
def translate_email(text, src_lang="eng_Latn", tgt_lang="fra_Latn"):
    tokenizer.src_lang = src_lang

    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=256,
        truncation=True
    ).to(device)

    forced_bos_token_id = tokenizer.convert_tokens_to_ids(tgt_lang)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            forced_bos_token_id=forced_bos_token_id,
            max_length=256,
            num_beams=4,
            early_stopping=True
        )

    return tokenizer.batch_decode(outputs, skip_special_tokens=True)


Exemple :

python
email = "I hope this message finds you well."
print(translate_email(email, "eng_Latn", "fra_Latn"))




7. Interface chatbot (Gradio)

Pour rendre le système utilisable, une interface Gradio simple est fournie :

python
import gradio as gr

def chatbot_translate(text, src_lang_code, tgt_lang_code):
    if not text or not text.strip():
        return "Veuillez saisir un texte."
    if src_lang_code == tgt_lang_code:
        return "La langue source et la langue cible doivent être différentes."
    return translate_email(text, src_lang_code, tgt_lang_code)

langue_source = gr.Radio(
    choices=[
        ("Anglais", "eng_Latn"),
        ("Français", "fra_Latn"),
        ("Allemand", "deu_Latn"),
        ("Italien", "ita_Latn"),
        ("Espagnol", "spa_Latn"),
    ],
    value="eng_Latn",
    label="Langue source"
)

langue_cible = gr.Radio(
    choices=[
        ("Français", "fra_Latn"),
        ("Anglais", "eng_Latn"),
        ("Allemand", "deu_Latn"),
        ("Italien", "ita_Latn"),
        ("Espagnol", "spa_Latn"),
    ],
    value="fra_Latn",
    label="Langue cible"
)

demo = gr.Interface(
    fn=chatbot_translate,
    inputs=[
        gr.Textbox(label="Email à traduire", lines=6, placeholder="Collez ici votre mail professionnel..."),
        langue_source,
        langue_cible,
    ],
    outputs=gr.Textbox(label="Traduction"),
    title="Chatbot de traduction d'emails professionnels",
    description="Traduction automatique entre français, anglais, allemand, italien et espagnol."
)

demo.launch()


En lançant ce code (par exemple dans Colab), un lien Gradio s'ouvre et permet de tester le chatbot.



8. Reproduction du projet : résumé des étapes

Pour reproduire le projet :

1. Cloner le repo et installer les dépendances :

   bash
   pip install -r requirements.txt
   

2. Ouvrir le notebook (ou script) principal (ex. `notebook_traducteur_emails.ipynb`).

3. Exécuter dans l'ordre :
   - chargement du modèle (`AutoTokenizer`, `AutoModelForSeq2SeqLM`),
   - chargement des données (`amanneo/enron-mail-corpus-mini`),
   - création du dataset synthétique et tokenisation,
   - configuration de `training_args` et `data_collator`,
   - fine-tuning (optionnel),
   - définition de `translate_email`,
   - lancement de l'interface Gradio.

4. Tester des emails réels en anglais, français, allemand, italien, espagnol.