import torch.nn as nn
import torch
import torch.nn.functional as F  # Needed for softmax
from src.model.transformer_block import TransformerBlock
from src.layers.embeddings import PositionalEncoding, TokenEmbedding
from src.utils import generate_causal_mask


class ConfigurableTransformer(nn.Module):
    def __init__(self, vocab_size, max_len, d_model, n_layers, n_heads, d_ff, dropout=0.1, **kwargs):
        super().__init__()

        # Save essential parameters as instance attributes for test/external access
        self.d_model = d_model
        self.n_layerss = n_layers  # FIX: Save n_layers
        self.n_headss = n_heads  # FIX: Save n_heads

        # 1. Embeddings
        self.token_embedding = TokenEmbedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)

        # 2. Stack multiple Transformer Blocks (Decoder Layers)
        # NOTE: Using n_layers (singular) from args to match transformer_block argument
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        # 3. Final Projection layer to map back to vocabulary space (Unembedding)
        self.output_layer = nn.Linear(d_model, vocab_size)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src):
        # src shape: (batch_size, seq_len)

        # 1. Embeddings lookup and scaling (CRITICAL STEP FOR ATTACK CALCULATION)
        x = self.token_embedding(src) * (self.d_model ** 0.5)  # Scale embeddings

        # 2. Call the new internal forward method
        output = self._forward_from_embeddings(x)
        return output

    # ==========================================================================
    # WHITE-BOX TESTING HELPER METHOD
    # ==========================================================================

    def _forward_from_embeddings(self, x_embed):
        """
        Runs the transformer stack starting from the embedded vector,
        bypassing the token lookup. Used for gradient-based adversarial attacks
        where the perturbation is injected directly into the embedding space.

        Args:
            x_embed (torch.Tensor): Tensor of shape (batch_size, seq_len, d_model)
                                    that is ALREADY scaled and embedded.
        """
        # x_embed shape: (batch_size, seq_len, d_model)
        device = x_embed.device
        seq_len = x_embed.size(1)

        # 1. Positional Encoding (The remaining initial steps)
        x = self.positional_encoding(x_embed)
        x = self.dropout(x)

        # 2. Causal Mask Generation
        # FIX: Call the globally imported utility function
        mask = generate_causal_mask(seq_len, device)

        # 3. Pass through Transformer Blocks (The full Chain Rule application)
        # FIX: Iterate over the ModuleList self.layers, not the integer self.n_layerss
        for layer in self.layers:
            x = layer(x, mask)

        # 4. Final Projection
        output = self.output_layer(x)
        return output

    # ==========================================================================
    # GENERATE METHOD (Remains unchanged)
    # ==========================================================================

    @torch.no_grad()
    def generate(self, start_tokens, max_new_tokens, temperature=1.0):
        """
        Autoregressively generates new tokens given a starting sequence.
        This function is the primary attack surface for Prompt Injection.
        """
        self.eval()
        idx = start_tokens

        for _ in range(max_new_tokens):
            logits = self.forward(idx)
            logits = logits[:, -1, :]

            if temperature == 0:
                probabilities = F.softmax(logits, dim=-1)
            else:
                probabilities = F.softmax(logits / temperature, dim=-1)

            next_token = torch.multinomial(probabilities, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)

        return idx