# src/config.py

# --- Configuration for Model Architecture and Data Dimensions ---
CONFIG = {
    'vocab_size': 20000,
    'n_layers': 6,
    'n_heads': 8,
    'd_model': 320,
    'd_ff': 1280,
    'dropout': 0.0,
    'max_len': 512,

    # Optional dataset loading
    'data_source': 'local',      # 'local' (default) or 'dataset'
    'dataset_name': '/Users/steve/projects/PythonProject/configurable_llm_framework/src/data/lit2.txt'
}

# --- Configuration for Training Loop ---
TRAINING_CONFIG = {
    'batch_size': 8,
    'learning_rate': 1e-5,
    'epochs': 2,
    'weight_decay': 0.01,
    'clip_grad_norm': 1.0,
}
