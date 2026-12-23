# Autoregressive Large Language Model

DucGPT is a custom, decoder-only Transformer-based autoregressive Large Language Model independently developed using PyTorch


## Why was this built ?

DucGPT was built to explore the underlying mechanisms of GPT-based language models through practical implementation rather than simply relying on existing pretrained models
## What it does 
Training: Prepare conversational datasets, trains the Transformer model, saves model checkpoints

Inference: Accepts a text prompt, predicts the next token repeatedly, and converts the generated token sequence back into readable text
## How it works

How does it work?
1. Input Processing: Receives a text prompt and converts it into token IDs using the tokenizer
2. Embedding: Transforms token IDs into numerical vector representations
3. Transformer Processing: Processes the input through components like Multi-Head Attention, RoPE, RMSNorm, and SwiGLU
4. Next-Token Prediction: Calculates the probability distribution for the next token
5. Token Sampling: Selects the next token using temperature, top-k, top-p, and repetition-control strategies
6. Autoregressive Generation: Repeats the prediction process until an end-of-sequence token is generated
7. Text Decoding: Converts the generated token IDs back into readable text

Note: A detailed workflow diagram is uploaded separately






## Limitations

Although DucGPT demonstrates relatively decent English proficiency, producing grammatically coherent sentences and maintaining basic linguistic structures. However, its ability to understand context and semantic meaning remains extremely limited due to insufficient training and the lack of a sufficiently large and diverse dataset


## Future Vision

Future development of DucGPT will focus on expanding its training with larger and more diverse datasets to improve its language proficiency, contextual understanding, and response quality. Further experiments will explore advanced training techniques and architectural improvements to enhance model performance and reliability. Ultimately, DucGPT is envisioned as the language-processing foundation of an interconnected ecosystem of AI-powered robots, enabling natural-language communication and intelligent interaction across multiple robotic systems
## Run Locally

Install the required dependencies:

```bash
pip install torch transformers sentencepiece
```

Then load DucGPT using the Hugging Face Transformers interface:

```bash
from transformers import AutoTokenizer, AutoModelForCausalLM
tokenizer = AutoTokenizer.from_pretrained(
    "Duc1212/DucGPT-v0.1",
    trust_remote_code=True
)

model = AutoModelForCausalLM.from_pretrained(
    "Duc1212/DucGPT-v0.1",
    trust_remote_code=True
)

inputs = tokenizer(
    "The capital of France is",
    return_tensors="pt"
)

output = model.GENERATE(
    inputs["input_ids"],
    max_length=50
)
print(tokenizer.decode(output))
```




## What I learned

- Python Proficiency: Strengthened my Python programming skills through practical AI development
- Chatbot Mechanisms: Discovered the underlying mechanisms and processes that power everyday AI chatbots
- Transformer Implementation: Gained hands-on experience implementing a Transformer architecture from scratch
- Dataset Quality: Developed a deeper understanding of the importance of dataset quality in real-world AI development
- AI System Engineering: Learned to build reliable model-training and text-generation systems
## Author

Phạm Minh Đức (@PythonicDuc), a high school student
## Copyright

Copyright © 2026 Phạm Minh Đức. All rights reserved.
