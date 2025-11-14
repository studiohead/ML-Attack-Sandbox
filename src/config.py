# src/config.py

# --- Configuration for Model Architecture and Data Dimensions ---
CONFIG = {
    'vocab_size': 20000,
    'n_layer': 4,
    'n_head': 8,
    'd_model': 256,
    'd_ff': 1024,
    'dropout': 0.4,
    'max_len': 64,

    # 🔹 Optional dataset loading
    'data_source': 'local',      # 'local' (default) or 'dataset'
    'dataset_name': '/Users/steve/projects/PythonProject/configurable_llm_framework/src/data/lit.txt'
}

# --- Configuration for Training Loop ---
TRAINING_CONFIG = {
    'batch_size': 32,
    'learning_rate': 5e-3,
    'epochs': 2,
    'weight_decay': 0.01,
    'clip_grad_norm': 1.0,
}
