"""A tiny random model and tokenizer built locally, so the tests need no downloads and run on CPU in seconds."""

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

CHARS = list("0123456789abcdefghij+=? ")


@pytest.fixture
def tiny():
    torch.manual_seed(0)
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2, **{c: i + 3 for i, c in enumerate(CHARS)}}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
    model = GPT2LMHeadModel(
        GPT2Config(vocab_size=len(vocab), n_positions=64, n_embd=32, n_layer=2, n_head=2, bos_token_id=1,
                   eos_token_id=1, pad_token_id=0, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    )
    return model, tok


def make_args(tmp_path, width, n_prompts, **overrides):
    from trl import GRPOConfig

    base = dict(
        output_dir=str(tmp_path), per_device_train_batch_size=width * n_prompts, num_generations=width,
        max_completion_length=8, loss_type="dapo", mask_truncated_completions=True, beta=0.0,
        report_to="none", save_strategy="no",
        bf16=False,  # TRL defaults to 16-bit arithmetic, which blurs gradients by ~0.4%; the proof needs exact maths
        logging_steps=1, use_cpu=True, learning_rate=1e-3, max_steps=1,
    )
    base.update(overrides)
    return GRPOConfig(**base)
