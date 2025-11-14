import torch.nn as nn
import torch
import torch.nn.functional as F  # Needed for softmax
from src.model.transformer_block import TransformerBlock
from src.layers.embeddings import PositionalEncoding, TokenEmbedding
from src.utils import generate_causal_mask  # Import the utility function


class ConfigurableTransformer(nn.Module):
    """
    The full Decoder-only Transformer Model (like GPT).
    Stacks embedding, positional encoding, multiple Transformer Blocks, and an output layer.
    """

    # FIX: Renamed arguments (n_layers -> n_layer, n_heads -> n_head, dropout_rate -> dropout)
    # to match typical configuration keys passed via **kwargs.
    def __init__(self, vocab_size, max_len, d_model, n_layer, n_head, d_ff, dropout=0.1, **kwargs):
        super().__init__()
        self.d_model = d_model

        # 1. Embeddings
        self.token_embedding = TokenEmbedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)

        # 2. Stack multiple Transformer Blocks (Decoder Layers)
        self.layers = nn.ModuleList([
            # Passed the corrected n_head and dropout names
            TransformerBlock(d_model, n_head, d_ff, dropout)
            for _ in range(n_layer) # Uses the corrected name 'n_layer'
        ])

        # 3. Final Projection layer to map back to vocabulary space (Unembedding)
        self.output_layer = nn.Linear(d_model, vocab_size)

        self._init_weights()

    def _init_weights(self):
        # Weight initialization for stability
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src):
        # src shape: (batch_size, seq_len)
        device = src.device
        seq_len = src.size(1)

        # 1. Embeddings and Positional Encoding
        x = self.token_embedding(src) * (self.d_model ** 0.5)  # Scale embeddings
        x = self.positional_encoding(x)
        x = self.dropout(x)

        # 2. Causal Mask Generation (using utility function)
        mask = generate_causal_mask(seq_len, device)

        # 3. Pass through Transformer Blocks
        for layer in self.layers:
            x = layer(x, mask)

        # 4. Final Projection
        output = self.output_layer(x)

        return output

    @torch.no_grad()
    def generate(self, start_tokens, max_new_tokens, temperature=1.0):
        """
        Autoregressively generates new tokens given a starting sequence.
        """
        self.eval()  # Ensure dropout is off
        idx = start_tokens

        for _ in range(max_new_tokens):
            # 1. Forward pass: The model predicts the next token based on the full sequence (idx) so far.
            logits = self.forward(idx)

            # 2. Focus on the logits for the last time step (the next token prediction)
            logits = logits[:, -1, :]  # Shape (B, vocab_size)

            # 3. Apply temperature and softmax to get probabilities
            if temperature == 0:
                # Pure greedy decoding (argmax)
                probabilities = F.softmax(logits, dim=-1)
            else:
                probabilities = F.softmax(logits / temperature, dim=-1)

            # 4. Sample the next token
            next_token = torch.multinomial(probabilities, num_samples=1)  # Shape (B, 1)

            # 5. Append sampled token to the sequence
            idx = torch.cat((idx, next_token), dim=1)

            # Optional: Add break condition if <EOS> token is detected (requires an EOS ID)

        return idx