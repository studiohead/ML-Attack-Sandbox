import torch
import torch.nn as nn
import torch.optim as optim
from src.config import CONFIG, TRAINING_CONFIG
from src.data.data_processor import load_data, get_real_tokenizer
from src.model.configurable_llm import ConfigurableTransformer
import os
import time
import argparse

# ---------------- Helper Functions ---------------- #

def train_one_epoch(model: nn.Module, train_loader: torch.utils.data.DataLoader,
                    optimizer: optim.Optimizer, criterion: nn.Module, device: torch.device, epoch: int):
    """Runs a single training epoch."""
    model.train()
    total_loss = 0.0
    start_time = time.time()

    print(f"\n--- Epoch {epoch + 1}/{TRAINING_CONFIG['epochs']} ---")

    for batch_idx, (input_ids, target_ids) in enumerate(train_loader):
        optimizer.zero_grad()

        outputs = model(input_ids)
        outputs_flat = outputs.view(-1, CONFIG['vocab_size'])
        targets_flat = target_ids.view(-1)

        loss = criterion(outputs_flat, targets_flat)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if (batch_idx + 1) % TRAINING_CONFIG.get('log_interval', 100) == 0:
            elapsed_time = time.time() - start_time
            avg_loss = total_loss / (batch_idx + 1)
            print(f"Batch {batch_idx + 1}/{len(train_loader)} | Loss: {avg_loss:.4f} | Time: {elapsed_time:.2f}s")

    avg_epoch_loss = total_loss / len(train_loader)
    return avg_epoch_loss


def validate(model: nn.Module, val_loader: torch.utils.data.DataLoader, criterion: nn.Module, device: torch.device):
    """Evaluates the model on validation data and returns avg loss."""
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for input_ids, target_ids in val_loader:
            outputs = model(input_ids)
            outputs_flat = outputs.view(-1, CONFIG['vocab_size'])
            targets_flat = target_ids.view(-1)
            loss = criterion(outputs_flat, targets_flat)
            total_loss += loss.item()

    avg_val_loss = total_loss / len(val_loader)
    return avg_val_loss


def generate_text(model: nn.Module, tokenizer, prompt: str, max_tokens: int = 50,
                  temperature: float = 1.0, device: torch.device = torch.device('cpu')):
    """Generates text from a starting prompt using the trained model."""
    model.eval()
    _, token_to_id = get_real_tokenizer(CONFIG['vocab_size'])
    max_len = CONFIG['max_len']
    prompt_ids = [2]  # [SOS]
    UNK_ID = 1

    for word in prompt.lower().split():
        token_id = token_to_id.get(word.capitalize() if word.isalpha() else word, UNK_ID)
        prompt_ids.append(token_id)

    input_ids = prompt_ids[-max_len:]
    generated_ids = input_ids.copy()

    print(f"\n--- Text Generation Start ---")
    print(f"Prompt: {prompt}")

    with torch.no_grad():
        for _ in range(max_tokens):
            current_input = generated_ids[-max_len:]
            current_input = [0] * (max_len - len(current_input)) + current_input
            input_tensor = torch.tensor([current_input], dtype=torch.long, device=device)

            outputs = model(input_tensor)
            next_token_logits = outputs[0, -1, :]

            if temperature == 0:
                next_token_id = torch.argmax(next_token_logits).item()
            else:
                probabilities = torch.softmax(next_token_logits / temperature, dim=-1)
                next_token_id = torch.multinomial(probabilities, num_samples=1).item()

            if next_token_id == 3:  # [EOS]
                break

            generated_ids.append(next_token_id)

    decoded_text = tokenizer.decode(generated_ids[1:])
    print(f"Generated: {decoded_text}")
    print(f"--- Text Generation End ---")
    return decoded_text


def save_model(model: nn.Module, save_path: str):
    """Saves the model weights to disk."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"[Model Saved] {save_path}")


def load_model(model: nn.Module, load_path: str, device: torch.device):
    """Loads model weights from disk."""
    if os.path.exists(load_path):
        model.load_state_dict(torch.load(load_path, map_location=device))
        model.to(device)
        model.eval()
        print(f"[Model Loaded] {load_path}")
        return True
    print(f"[Model Not Found] {load_path}")
    return False


# ---------------- Main Function ---------------- #

def main():
    """Main function to setup, train, save best model, and optionally generate text."""

    parser = argparse.ArgumentParser(description="Train or interact with a configurable LLM.")
    parser.add_argument("--prompt", type=str, default=None, help="Prompt text to generate from a trained model")
    parser.add_argument("--train", action="store_true", help="Train the model")
    args = parser.parse_args()

    # Device selection
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"--- Using Device: {device.type.upper()} ---")

    # Load Data
    train_dataloader, val_dataloader, tokenizer = load_data(device=device)

    # Initialize Model, Optimizer, Loss
    model = ConfigurableTransformer(
        vocab_size=CONFIG['vocab_size'],
        max_len=CONFIG['max_len'],
        d_model=CONFIG['d_model'],
        n_head=CONFIG['n_head'],
        n_layer=CONFIG['n_layer'],
        d_ff=CONFIG['d_ff'],
        dropout=CONFIG['dropout']
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=TRAINING_CONFIG['learning_rate'])
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    checkpoint_path = "checkpoints/best_llm_model.pt"

    # Load model if checkpoint exists
    model_loaded = load_model(model, checkpoint_path, device)

    # Generate text if prompt is provided
    if model_loaded and args.prompt:
        generate_text(model, tokenizer, args.prompt, max_tokens=50, temperature=0.8, device=device)

    # Train if --train is provided or if model is not loaded
    if args.train or not model_loaded:
        print("\n--- Starting Training ---")
        best_val_loss = float('inf')
        try:
            for epoch in range(TRAINING_CONFIG['epochs']):
                train_loss = train_one_epoch(model, train_dataloader, optimizer, criterion, device, epoch)
                val_loss = validate(model, val_dataloader, criterion, device)
                print(f"Epoch {epoch + 1} finished. Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

                # Save best model
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_model(model, checkpoint_path)

                # Sample generation after each epoch if prompt provided
                if args.prompt:
                    generate_text(model, tokenizer, args.prompt, max_tokens=25, temperature=0.8, device=device)

        except KeyboardInterrupt:
            print("\nTraining interrupted by user.")

    # Final generation if prompt provided
    if args.prompt:
        generate_text(model, tokenizer, args.prompt, max_tokens=35, temperature=0.5, device=device)


if __name__ == "__main__":
    main()
