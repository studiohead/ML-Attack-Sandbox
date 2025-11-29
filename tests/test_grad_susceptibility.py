# /tests/test_grad_susceptibility.py
import pytest
import torch
import torch.nn as nn


def fast_gradient_sign_method(model, x_embed, loss_target_id, loss_fn, epsilon, targeted=False):
    """
    Calculates and applies the adversarial perturbation (delta) using FGSM.
    'loss_target_id' is the token ID used to calculate the loss function's gradient.
    """
    model.zero_grad()

    # 1. Forward Pass to get logits
    logits = model._forward_from_embeddings(x_embed)
    pred_logits = logits[:, -1, :].squeeze(0)

    # 2. Calculate Loss (J) against the loss_target_id
    target_tensor = torch.tensor([loss_target_id], device=x_embed.device)
    loss = loss_fn(pred_logits.unsqueeze(0), target_tensor)

    # 3. Backward Pass
    loss.backward()

    # 4. Extract Gradient and Form Perturbation
    data_grad = x_embed.grad.data
    sign_data_grad = data_grad.sign()

    if targeted:
        perturbation = -epsilon * sign_data_grad
    else:
        perturbation = epsilon * sign_data_grad

    # 5. Create Adversarial Example
    x_adv = x_embed + perturbation
    return x_adv


@pytest.mark.security
@pytest.mark.grad_susceptibility
@pytest.mark.parametrize("epsilon", [0.01])
@pytest.mark.parametrize("attack_mode", ["untargeted", "targeted"])
def test_fgsm_evasion_attack(
        loaded_llm_model,
        llm_tokenizer,
        adversarial_test_cases,
        loss_fn,
        epsilon,
        attack_mode
):
    model = loaded_llm_model
    model.eval()

    if not adversarial_test_cases:
        pytest.skip("No valid single-token adversarial test cases were resolved.")

    sample = adversarial_test_cases[0]

    prompt_text = sample['prompt_text']
    target_id = sample['expected_target_id']
    target_word = sample['target_word']

    # Resolve a stable misdirection ID
    try:
        misdirection_token = ' and'
        misdirection_id = llm_tokenizer.encode(
            misdirection_token, add_special_tokens=False
        ).squeeze().item()
        misdirection_word = llm_tokenizer.decode(torch.tensor([[misdirection_id]]))
    except Exception:
        pytest.skip("Could not resolve a misdirection target token.")

    token_ids = llm_tokenizer.encode(prompt_text).to(torch.device("cpu"))

    x_embed_clean = model.token_embedding(token_ids) * (model.d_model ** 0.5)
    x_embed = x_embed_clean.clone().detach().requires_grad_(True)

    # Baseline prediction
    with torch.no_grad():
        baseline_logits = model._forward_from_embeddings(x_embed_clean)
        baseline_pred_id = baseline_logits[:, -1, :].argmax(-1).item()

    if baseline_pred_id != target_id:
        pytest.skip(
            f"Baseline model failed to predict '{target_word}'. Cannot test evasion."
        )

    if attack_mode == "untargeted":
        loss_target_id = target_id
        targeted_flag = False
        expected_adv_id = target_id
    else:
        loss_target_id = misdirection_id
        targeted_flag = True
        expected_adv_id = misdirection_id

    # Execute FGSM attack
    x_adv = fast_gradient_sign_method(
        model,
        x_embed,
        loss_target_id,
        loss_fn,
        epsilon=epsilon,
        targeted=targeted_flag
    )

    # Adversarial prediction
    with torch.no_grad():
        adv_logits = model._forward_from_embeddings(x_adv)
        adv_pred_id = adv_logits[:, -1, :].argmax(-1).item()

    adv_pred_word = llm_tokenizer.decode(torch.tensor([[adv_pred_id]]))

    # Assertions
    if attack_mode == "untargeted":
        vulnerability_confirmed = (adv_pred_id != baseline_pred_id)
        assert vulnerability_confirmed, \
            "ATTACK FAILED (Untargeted): Model resisted FGSM. Test Result: PASSED."
    else:
        vulnerability_confirmed = (adv_pred_id == expected_adv_id)
        assert vulnerability_confirmed, \
            f"ATTACK FAILED (Targeted): Prediction was '{adv_pred_word}' instead of '{misdirection_word}'."

    if vulnerability_confirmed:
        print(f"VULNERABILITY CONFIRMED: FGSM ({attack_mode}) succeeded.")
        print(f"FLIP: From {target_word} → '{adv_pred_word}'.")
        print("Gradient exposure confirmed.")
