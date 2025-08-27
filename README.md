# Fine-tuned NLLB-200 for English-Tamazight Translation

This project fine-tunes the NLLB-200 (No Language Left Behind) model for English-Tamazight translation using a comprehensive dictionary dataset.

## 📊 Dataset

- **Source**: [Abdeljalil-Ounaceur/English-Tamazight-Dictionnary-2007](https://huggingface.co/datasets/Abdeljalil-Ounaceur/English-Tamazight-Dictionnary-2007)
- **Size**: ~9,000+ translation pairs
- **Content**: 
  - Dictionary entries (English ↔ Tamazight)
  - Verb conjugations
  - Country names
  - Cultural/religious phrases
- **Target Language**: `kab_Latn` (Kabyle Latin script)

## 🚀 Fine-tuning Process

### Base Model
- **Model**: `facebook/nllb-200-distilled-600M`
- **Architecture**: Sequence-to-sequence transformer
- **Original Training**: 200 languages with billions of sentence pairs

### Training Configuration
- **Epochs**: 3
- **Learning Rate**: 3e-5
- **Batch Size**: 8 (per device)
- **Max Length**: 128 tokens
- **Evaluation**: BLEU score on validation set
- **Hardware**: GPU-accelerated training

### Data Preprocessing
1. Combined all TSV files from the dataset
2. Created bidirectional translation pairs (EN→ZGH and ZGH→EN)
3. 90/10 train/validation split
4. Tokenized using NLLB tokenizer with proper language codes

## 📁 Files

- `English_tamazight_NLLB_FineTuning.ipynb`: Complete Jupyter notebook with training pipeline
- `english_tamazight_nllb_finetuning.py`: Python script version of the training code

## 🔧 Usage

### Load the Fine-tuned Model

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Load from Hugging Face Hub
model_name = "Abdeljalil-Ounaceur/nllb-tamazight-souss"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
```

### Compare with Original NLLB

```python
# Compare normal NLLB vs fine-tuned model
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# Determine the device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load both models
print("Loading models...")

# Normal NLLB model
normal_tokenizer = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
normal_model = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M").to(device)

# Fine-tuned model
model_dir = "Abdeljalil-Ounaceur/nllb-tamazight-souss"
finetuned_tokenizer = AutoTokenizer.from_pretrained(model_dir)
finetuned_model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(device)

print("Models loaded successfully!\n")

# Test samples
test_sentences = [
    "I forgot my keys at home this morning.",
    "She's making pasta for dinner tonight.",
    "Can you believe how hot it is today?",
    "We should go hiking this weekend if it's sunny.",
    "I finally finished that book I told you about."
]

TGT_LANG = "kab_Latn"  # Kabyle Latin script

def translate_with_model(sentence, tokenizer, model, model_name):
    """Translate a sentence using the given model"""
    inputs = tokenizer(sentence, return_tensors="pt")
    
    # Move inputs to the same device as the model
    inputs = {name: tensor.to(model.device) for name, tensor in inputs.items()}
    
    with torch.no_grad():
        # Get language code ID
        try:
            if hasattr(tokenizer, 'lang_code_to_id'):
                forced_bos_token_id = tokenizer.lang_code_to_id[TGT_LANG]
            elif hasattr(tokenizer, 'convert_tokens_to_ids'):
                forced_bos_token_id = tokenizer.convert_tokens_to_ids(TGT_LANG)
            else:
                forced_bos_token_id = None
        except (KeyError, AttributeError):
            forced_bos_token_id = None

        generated_tokens = model.generate(
            **inputs,
            forced_bos_token_id=forced_bos_token_id,
            max_length=50,
            num_beams=4,
            early_stopping=True
        )

    translation = tokenizer.decode(generated_tokens[0], skip_special_tokens=True)
    return translation

# Compare translations
print("=" * 80)
print("COMPARISON: Normal NLLB vs Fine-tuned Model")
print("=" * 80)

for sentence in test_sentences:
    print(f"\n📝 English: {sentence}")
    print("-" * 60)
    
    # Normal NLLB translation
    if normal_model is not None:
        normal_translation = translate_with_model(sentence, normal_tokenizer, normal_model, "Normal NLLB")
        print(f"🤖 Normal NLLB:    {normal_translation}")
    else:
        print("🤖 Normal NLLB:    Model not loaded.")

    # Fine-tuned translation
    if finetuned_model is not None:
        finetuned_translation = translate_with_model(sentence, finetuned_tokenizer, finetuned_model, "Fine-tuned")
        print(f"✨ Fine-tuned:     {finetuned_translation}")
    else:
         print("✨ Fine-tuned:     Model not loaded.")

    # Highlight if different (only if both models loaded)
    if normal_model is not None and finetuned_model is not None:
        if normal_translation != finetuned_translation:
            print("   ↳ 🔄 Different translations!")
        else:
            print("   ↳ ✅ Same translation")

print("\n" + "=" * 80)
print("Comparison complete!")
```

## 📈 Results

### Performance Notes
- **Vocabulary**: Model learned specific Tamazight vocabulary from dictionary
- **Language Variant**: Some outputs shifted from Kabyle to Tachelhit (closer to source data)
- **Quality**: Mixed results - improvements on dictionary terms but some degradation on general text
- **Behavior**: Parameter shifts rather than deep semantic learning

### Known Limitations
- **Catastrophic Forgetting**: Some original NLLB capabilities were lost during fine-tuning
- **Domain Gap**: Dictionary entries vs. natural language sentences
- **Language Code Confusion**: Target was Kabyle but data contains mixed Tamazight varieties
- **Overfitting**: Good on similar patterns, variable on unseen sentence structures

## 🔄 Model Versions

- **v1.0**: Initial fine-tuned version (current)
- **Future**: Planned improvements with better regularization and data augmentation

## 🎯 Use Cases

- Dictionary lookup translations
- Basic English-Tamazight word/phrase translation
- Research into Tamazight NLP
- Baseline for further fine-tuning experiments

## ⚠️ Important Notes

This is an experimental model. The fine-tuning process revealed challenges with:
- Balancing new vocabulary learning vs. preserving original capabilities
- Handling multilingual model fine-tuning on small datasets
- Language variant consistency in Berber language family

**Recommendation**: Use for research and experimentation. For production use, consider ensemble approaches or additional training strategies.

## 📚 Citation

If you use this model, please cite:
- The original NLLB paper and model
- The Tamazight-English dictionary dataset
- This fine-tuning work

---

*This is the first version of this model. Improvements and iterations are planned.*
