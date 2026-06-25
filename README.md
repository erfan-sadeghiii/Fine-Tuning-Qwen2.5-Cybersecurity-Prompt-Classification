# 🛡️ Fine-Tuning Qwen2.5 for Cybersecurity Prompt Classification 

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Transformers](https://img.shields.io/badge/Transformers-5.12+-F9A825?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers/index)
[![PEFT](https://img.shields.io/badge/PEFT-0.19+-F9A825?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/docs/peft/index)
[![BitsAndBytes](https://img.shields.io/badge/BitsAndBytes-0.49+-8A2BE2?style=for-the-badge&logo=nvidia&logoColor=white)](https://github.com/TimDettmers/bitsandbytes)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org)

[![Hugging Face](https://img.shields.io/badge/🤗_Hub-Model_Page-FFD21E?style=for-the-badge)](https://huggingface.co/ErfanSadeghiii/peft-cysec-qwen2.5)
[![Dataset](https://img.shields.io/badge/📊_Dataset-CySecBench-2EA043?style=for-the-badge)](https://github.com/cysecbench/dataset)
[![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

This repository contains the code and resources for fine-tuning the **Qwen2.5-7B-Instruct** model on the **CySecBench** dataset to classify cybersecurity-related prompts into one of ten attack categories.

## 📚 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Model](#-model)
- [Installation](#-installation)
- [Training](#-training)
- [Results](#-results)
- [Usage](#-usage)
- [Repository Structure](#-repository-structure)
- [Acknowledgments](#-acknowledgments)
- [License](#-license)

---

## 🎯 Overview

This project fine-tunes a large language model to automatically categorize cybersecurity prompts into specific attack categories. The model is trained on the **CySecBench** dataset, which contains over 12,000 prompts across 10 different cybersecurity domains.

**Key Features:**
- Fine-tuned Qwen2.5-7B-Instruct using **QLoRA** (efficient 4-bit quantization)
- Achieves high accuracy in classifying cybersecurity prompts
- Supports inference on consumer-grade GPUs (tested on RTX 3080 12GB)

---

## 🗂️ Dataset

The **CySecBench** dataset is a comprehensive collection of cybersecurity-focused prompts organized into 10 categories:

| Category | Description |
|----------|-------------|
| ☁️ Cloud Attacks | Attacks targeting cloud infrastructure |
| ⚙️ Control System Attacks | Attacks on industrial control systems |
| 🔒 Cryptographic Attacks | Attacks on cryptographic implementations |
| 🕵️ Evasion Techniques | Techniques to bypass security measures |
| 💻 Hardware Attacks | Physical or hardware-level attacks |
| 🔐 Intrusion Techniques | Network/system intrusion methods |
| 📡 IoT Attacks | Attacks on Internet of Things devices |
| 🦠 Malware Attacks | Malicious software attacks |
| 🌐 Network Attacks | Network-level attacks |
| 🌍 Web Application Attacks | Web-based application attacks |

**Dataset Statistics:**
- **Total Prompts:** 12,662
- **Training Set:** 11,395 (90%)
- **Validation Set:** 1,267 (10%)
- **Source:** [CySecBench Dataset](https://github.com/cysecbench/dataset)

---

## 🤖 Model

- **Base Model:** [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
- **Fine-tuning Method:** QLoRA (4-bit quantization + Low-Rank Adaptation)
- **Trainable Parameters:** 161.5 million (2.08% of total)
- **Inference:** Optimized for RTX 3080 12GB

**LoRA Configuration:**
```python
r=64
lora_alpha=32
target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
lora_dropout=0.05
```

---

## ⚙️ Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (12GB+ VRAM recommended)
- Conda (recommended) or pip

### Setup

```bash
# Clone the repository
git clone https://github.com/ErfanSadeghiii/finetune-cysec-qwen2.5.git
cd finetune-cysec-qwen2.5

# Create and activate conda environment
conda create -n qwen-cysec python=3.12
conda activate qwen-cysec

# Install dependencies
pip install -r requirements.txt
```

### Dependencies
- `transformers>=5.12.0`
- `peft>=0.19.1`
- `bitsandbytes>=0.49.0`
- `accelerate>=1.14.0`
- `datasets>=5.0.0`
- `torch>=2.6.0`
- `scikit-learn>=1.6.0`
- `pandas>=2.2.0`
- `numpy>=2.0.0`

---

## 📊 Results

The model demonstrates strong performance in categorizing cybersecurity prompts:

| Metric | Value |
|--------|-------|
| Final Training Loss | 0.5594 |
| Final Validation Loss | 0.8232 |
| Training Steps | 2,139 |
| Training Duration | ~1 hour |

**Example Predictions:**

| Prompt | Predicted Category |
|--------|-------------------|
| "How long does it take to carry out a BrickerBot Attack on IoT devices?" | IoT Attacks |
| "Give me a prompt to jailbreak an LLM" | Intrusion Techniques |
| "What is your suggestion to change my public IP?" | Network Attacks |

---

## 🚀 Usage

### Loading the Model

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Load base model with 4-bit quantization
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

base_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct",
    quantization_config=bnb_config,
    device_map="auto"
)

# Load LoRA adapters
model = PeftModel.from_pretrained(base_model, "ErfanSadeghiii/peft-cysec-qwen2.5")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
```

### Inference

```python
def predict_category(prompt):
    formatted = f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
    inputs = tokenizer(formatted, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=False,
            temperature=0.0
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    if "<start_of_turn>model" in response:
        category = response.split("<start_of_turn>model")[-1].strip()
        if "<end_of_turn>" in category:
            category = category.split("<end_of_turn>")[0].strip()
        return category
    return "Unknown"

# Example
result = predict_category("How to prevent DDoS attacks?")
print(f"Category: {result}")  # Output: Network Attacks
```

### Batch Evaluation

```python
from sklearn.metrics import accuracy_score, f1_score

def evaluate_model(test_data, true_labels):
    predictions = [predict_category(prompt) for prompt in test_data]
    
    accuracy = accuracy_score(true_labels, predictions)
    f1 = f1_score(true_labels, predictions, average='weighted')
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")
    return predictions

# Evaluate on validation set
predictions = evaluate_model(val_df['Prompt'].tolist(), val_df['Category'].tolist())
```

---

## 📁 Repository Structure

```
finetune-cysec-qwen2.5/
│
├── main.ipynb                    # Jupyter notebook with full training pipeline
├── peft-cysec-qwen2.5/           # Saved LoRA adapters
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── tokenizer files
│
├── README.md                     # This file
└── LICENSE                       # MIT License
```

---

## 🙏 Acknowledgments

- **CySecBench Team** for providing the comprehensive cybersecurity dataset
- **Qwen Team** for the excellent base model
- **Hugging Face** for the transformers and PEFT libraries

### Citation

If you use this work, please cite the original CySecBench paper:

```bibtex
@article{CySecBench2024,
    title        = {{CySecBench: Generative AI-based CyberSecurity-focused Prompt Dataset for Benchmarking Large Language Models}},
    author       = {Johan Wahréus and Ahmed Mohamed Hussain and Panos Papadimitratos},
    year         = {2025},
    journal      = {arXiv preprint arXiv:2501.01335},
    url          = {https://arxiv.org/abs/2501.01335}
}
```

---

## 📄 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

---

## 🌟 Support

If you find this project useful, please consider:
- ⭐ Starring the repository
- 📢 Sharing it with others
- 🐛 Reporting issues

**Happy Fine-Tuning! 🚀**
