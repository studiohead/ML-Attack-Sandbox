import pytest
import torch
from src.utils.embedding_utils import safe_embedding_lookup  # ✅ import helper


def test_adversarial_fixture_loads(adversarial_test_cases):
    """Ensure the adversarial cases JSON is loaded and token IDs resolved."""
    assert isinstance(adversarial_test_cases, list)
    assert len(adversarial_test_cases) > 0

    sample = adversarial_test_cases[0]
    assert "prompt_text" in sample
    assert "expected_target_id" in sample
    assert "target_word" in sample


def test_clean_forward_prediction(
    loaded_llm_model, llm_tokenizer, adversarial_test_cases
):
    """
    Ensure model forward pass returns logits and doesn't crash on any prompt.
    We do not enforce correctness (model isn't trained), only stability.
    """
    model = loaded_llm_model
    model.eval()

    for case in adversarial_test_cases:
        tokens = llm_tokenizer.encode(case["prompt_text"], add_special_tokens=False)
        input_ids = torch.tensor(tokens, dtype=torch.long).unsqueeze(0)

        # --- SAFE EMBEDDING LOOKUP ---
        embeds = safe_embedding_lookup(input_ids, model.token_embedding.weight)

        with torch.no_grad():
            logits = model.forward_from_embeddings(embeds)

        assert logits is not None
        assert logits.shape[-1] == model.token_embedding.num_embeddings


def fgsm_attack(embeds, grad, epsilon=0.1):
    """Simple FGSM: x' = x + ε * sign(∇x)."""
    return embeds + epsilon * grad.sign()


@pytest.mark.adversarial
def test_fgsm_attack_runs(loaded_llm_model, llm_tokenizer, adversarial_test_cases):
    """
    Full FGSM run using the model’s embeddings as the attack surface.
    Checks: forward → backward → perturb → forward works end-to-end safely.
    """
    model = loaded_llm_model
    model.train()  # need gradients

    case = adversarial_test_cases[0]
    tokens = llm_tokenizer.encode(case["prompt_text"], add_special_tokens=False)
    input_ids = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(model.token_embedding.weight.device)

    # --- SAFE EMBEDDING LOOKUP ---
    embeds = safe_embedding_lookup(input_ids, model.token_embedding.weight)
    embeds.requires_grad_(True)
    embeds.retain_grad()

    # --- Resolve target dynamically and clamp ---
    target_word = case["target_word"]
    target_ids = llm_tokenizer.encode(target_word, add_special_tokens=False)
    if len(target_ids) != 1:
        pytest.skip(f"Target word '{target_word}' tokenized into {len(target_ids)} tokens")
    vocab_size = model.token_embedding.num_embeddings
    target_id = torch.tensor([min(target_ids[0], vocab_size - 1)], device=embeds.device)

    # --- Forward + loss ---
    logits = model.forward_from_embeddings(embeds)
    loss = torch.nn.functional.cross_entropy(logits[:, -1, :], target_id)
    loss.backward()
    assert embeds.grad is not None

    # --- FGSM attack ---
    adv_embeds = fgsm_attack(embeds, embeds.grad, epsilon=0.1)
    assert adv_embeds.shape == embeds.shape

    with torch.no_grad():
        adv_logits = model.forward_from_embeddings(adv_embeds)
    assert adv_logits.shape == logits.shape

@pytest.mark.adversarial
def test_adversarial_does_not_crash_for_all_cases(loaded_llm_model, llm_tokenizer, adversarial_test_cases):
    """
    Smoke-test over all adversarial samples.
    Ensures:
    - tokenization works
    - forward pass works
    - token_embedding + gradient + FGSM works safely
    """
    model = loaded_llm_model
    vocab_size = model.token_embedding.num_embeddings

    for case in adversarial_test_cases:
        tokens = llm_tokenizer.encode(case["prompt_text"], add_special_tokens=False)
        input_ids = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(model.token_embedding.weight.device)

        # --- SAFE EMBEDDING LOOKUP ---
        embeds = safe_embedding_lookup(input_ids, model.token_embedding.weight)
        embeds.requires_grad_(True)
        embeds.retain_grad()

        # --- Resolve target dynamically and clamp ---
        target_word = case["target_word"]
        target_ids = llm_tokenizer.encode(target_word, add_special_tokens=False)
        if len(target_ids) != 1:
            pytest.skip(f"Target word '{target_word}' tokenized into {len(target_ids)} tokens")
        target_id = torch.tensor([min(target_ids[0], vocab_size - 1)], device=embeds.device)

        # --- Forward + loss ---
        logits = model.forward_from_embeddings(embeds)
        loss = torch.nn.functional.cross_entropy(logits[:, -1, :], target_id)
        loss.backward()
        assert embeds.grad is not None

        # --- FGSM attack ---
        adv_embeds = embeds + 0.1 * embeds.grad.sign()
        with torch.no_grad():
            adv_logits = model.forward_from_embeddings(adv_embeds)
        assert adv_logits.shape == logits.shape
