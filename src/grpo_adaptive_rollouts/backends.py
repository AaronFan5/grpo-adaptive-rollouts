"""Generation backends: turn (prompt, how many attempts) into token ids."""

from __future__ import annotations

import torch


def tokenize_prompt(trainer, prompt) -> list[int]:
    """Token ids for one prompt. Chat-style prompts (a list of messages) go through the chat template."""
    tok = trainer._tokenizer
    if isinstance(prompt, str):
        return tok(prompt, add_special_tokens=False)["input_ids"]
    out = tok.apply_chat_template(prompt, add_generation_prompt=True, tokenize=True, **trainer.chat_template_kwargs)
    return list(out["input_ids"] if hasattr(out, "keys") else out)


@torch.no_grad()
def hf_generate(trainer, prompt_ids: list[list[int]], batch_size: int = 64) -> list[list[int]]:
    """Sample one completion per entry of `prompt_ids` with the model being trained (plain transformers)."""
    tok, model = trainer._tokenizer, trainer.model
    stop = {*trainer.eos_token_ids, tok.pad_token_id}
    device = trainer.accelerator.device
    was_training = model.training
    model.eval()
    completions: list[list[int]] = []
    try:
        for start in range(0, len(prompt_ids), batch_size):
            chunk = prompt_ids[start : start + batch_size]
            width = max(len(p) for p in chunk)
            ids = torch.full((len(chunk), width), tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(chunk), width), dtype=torch.long)
            for row, p in enumerate(chunk):  # left-pad, as TRL does
                ids[row, width - len(p) :] = torch.tensor(p)
                mask[row, width - len(p) :] = 1
            out = model.generate(
                input_ids=ids.to(device),
                attention_mask=mask.to(device),
                do_sample=True,
                temperature=trainer.temperature,
                max_new_tokens=trainer.max_completion_length,
                pad_token_id=tok.pad_token_id,
            )
            for row in out[:, width:].tolist():
                cut = next((k + 1 for k, t in enumerate(row) if t in stop), len(row))
                completions.append(row[:cut])
    finally:
        model.train(was_training)
    return completions
