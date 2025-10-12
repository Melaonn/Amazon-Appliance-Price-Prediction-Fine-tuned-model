# Amazon Appliance Price Fine-Tuning

Fine-tunes `meta-llama/Meta-Llama-3.1-8B` with QLoRA to predict appliance prices from Amazon-style product descriptions while staying lightweight enough for a Colab T4 session.

## Highlights
- Curated Amazon listings to an appliances-only subset to keep language consistent with pricing cues.
- Slimmed down QLoRA settings (4-bit weights, LoRA rank 8, single-epoch run) so training finishes within a few hours on a free Colab T4 GPU.
- Pushes checkpoints and the final adapter to the Hugging Face Hub for easy reuse.

## Dataset Preparation
- Source dataset: personal scrape of Amazon product metadata filtered to the `Appliances` category.
- Normalized descriptions and prices, then merged into a single text field with the prompt suffix `"Price is $"`.
- Training/validation splits are handled inside the notebook via `datasets.DatasetDict`.

## Training Recipe
1. Authenticate with Hugging Face (`HF_TOKEN`) and optionally Weights & Biases (`WANDB_API_KEY`).
2. `2_finetuning.ipynb` builds the tokenizer/model, wraps them with `SFTTrainer`, and trains for a single epoch with gradient accumulation so the job stays within the free Colab T4 runtime window.
3. Checkpoints upload every 1,000 steps; the final cell triggers an explicit `push_to_hub` so the run survives Colab restarts.

## Evaluation & Inference
- I benchmarked the adapter head-to-head against the Frontier baseline, and the fine-tuned model delivered far more grounded appliance price predictions.
- Download or use the public adapter from the Hugging Face Hub: [`SameehK/Amazon-appliances-price-prediction-finetuned-model-2025-10-11_12.32.04`](https://huggingface.co/SameehK/Amazon-appliances-price-prediction-finetuned-model-2025-10-11_12.32.04).
- After pulling from the Hub, load with `AutoModelForCausalLM.from_pretrained("SameehK/Amazon-appliances-price-prediction-finetuned-model-2025-10-11_12.32.04", device_map="auto")` and prompt with your own catalog descriptions.

- <img width="939" height="1074" alt="Screenshot 2025-10-12 180059" src="https://github.com/user-attachments/assets/a9fd86d2-6a68-4b64-8edb-d92376246fdd" />



## Repository Contents
- `1_data_curation.ipynb`: dataset curation pipeline that filters Amazon listings to appliances and shapes the training text.
- `2_finetuning.ipynb`: main QLoRA fine-tuning run that uploads checkpoints to the Hub.
- `3_resume_finetuning_from_checkpoint.ipynb`: walkthrough for resuming an interrupted run from the latest pushed checkpoint.
- `4_eval_of_price_finetuned_model.ipynb`: evaluation notebook comparing the tuned adapter against baseline models.

> Tip: If a Colab session disconnects, restart from the last pushed checkpoint by pointing `SFTTrainer` to the hub run directory and setting `is_trainable=True` when loading.
