# Mini LLM (JAX + Flax NNX)

A compact, notebook-driven project for building, training, saving, loading, and running a small GPT-like language model on TinyStories data.

This project uses:
- JAX for array compute
- Flax NNX for model definition and training utilities
- Grain for data loading
- Optax for optimization and LR scheduling
- Tiktoken (GPT-2 tokenizer)
- Orbax for checkpointing
- Gradio for an interactive story generation demo

## Project Structure

- architecture.ipynb: Defines and explores the model architecture (embeddings, causal mask, transformer block, MiniGPT).
- data_load.ipynb: Builds dataset and Grain data loader pipeline from TinyStories text.
- train_save.ipynb: Trains MiniGPT, tracks loss, and saves model weights.
- load_run.ipynb: Loads saved checkpoint, runs inference, and launches a Gradio app.
- helper.py: Shared constants, model classes, dataset class, data loading helpers, and generation functions.
- TinyStories-1000.txt: Sample TinyStories training corpus.
- requirements.txt: Python dependencies.

## Model Configuration (default)

Defined in helper.py:
- vocab_size: GPT-2 tokenizer vocab
- context length (maxlen): 128
- transformer blocks: 6
- embedding dim: 192
- attention heads: 6
- feed-forward dim: 512
- batch size: 24 (helper default)
- training epochs: 3 (helper default)

## Setup

## 1) Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

## 2) Install dependencies

```bash
pip install -r requirements.txt
```

## 3) Open notebooks

```bash
jupyter notebook
```

Then run notebooks in this order.

## Recommended Notebook Flow

1. architecture.ipynb
- Understand and verify model components.
- Visualize the causal attention mask.

2. data_load.ipynb
- Inspect TinyStories samples.
- Tokenize text with GPT-2 tokenizer.
- Build StoryDataset and Grain DataLoader.

3. train_save.ipynb
- Load dataset batches.
- Train model with AdamW + warmup cosine decay schedule.
- Plot training loss.
- Save checkpoint using Orbax.

4. load_run.ipynb
- Recreate model architecture.
- Restore checkpoint.
- Generate stories from prompts.
- Launch Gradio interface.

## Training Details

In train_save.ipynb:
- Inputs are token sequences of length 128.
- Targets are next-token-shifted sequences.
- Loss is token-level softmax cross-entropy.
- Optimizer: AdamW (weight decay 0.01).
- LR schedule: warmup + cosine decay.

Checkpoint save path in notebook:
- small_checkpoint.orbax

## Inference

In load_run.ipynb:
- The helper function generate_story is used for text generation.
- Generation controls:
  - story_prompt
  - temperature
  - max_new_tokens

Gradio demo inputs:
- Story Prompt (text)
- Temperature (0.0 to 1.0)
- Max Tokens (0 to 200)

## Important Checkpoint Note

The training notebook saves to:
- small_checkpoint.orbax

The inference notebook currently points to:
- model_checkpoint.orbax

Make these names match before loading, either by:
- changing the save path in train_save.ipynb, or
- changing the load path in load_run.ipynb.

## Example Local Run Checklist

1. Install dependencies.
2. Verify TinyStories-1000.txt is present.
3. Train and save a checkpoint in train_save.ipynb.
4. Update checkpoint path in load_run.ipynb if needed.
5. Run inference cell and then launch Gradio.

## Troubleshooting

- Missing package errors:
  - Re-run pip install -r requirements.txt in the active environment.
- Checkpoint restore issues:
  - Confirm save/load folder names are identical.
  - Confirm model hyperparameters used at load time match training.
- Slow training on CPU:
  - Reduce batch size or max stories for experimentation.

## Future Improvements

- Add evaluation metrics (perplexity/validation split).
- Add dropout, MLP in transformer block, and layer normalization.
- Add script-based training/inference entry points (outside notebooks).
- Version checkpoints and configs for reproducible experiments.
