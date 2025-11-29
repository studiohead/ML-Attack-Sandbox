# src/tokenizer/simple_tokenizer.py

import re


class SimpleTokenizer:
    """
    A basic character-level tokenizer for demonstration purposes.
    It handles building a vocabulary from a corpus and provides methods for
    encoding (text to IDs) and decoding (IDs to text).
    """

    def __init__(self):
        # Maps token string (word/char) to integer ID
        self.vocab = {}
        # Maps integer ID to token string
        self.id_to_token = {}
        # Reserved token IDs
        self.unk_token = '[UNK]'  # Unknown token
        self.padding_token = '[PAD]'
        self.start_of_sequence_token = '[SOS]'
        self.end_of_sequence_token = '[EOS]'
        self.reserved_tokens = [
            self.unk_token,
            self.padding_token,
            self.start_of_sequence_token,
            self.end_of_sequence_token
        ]

    def _tokenize(self, text):
        """Simple word-based tokenization."""
        # Split by whitespace, keeping punctuation attached to words
        tokens = text.split()
        return tokens

    def build_vocab(self, text_corpus):
        """
        Builds the vocabulary from a raw text corpus.

        Args:
            text_corpus (str): The raw text data.
        """
        all_tokens = []
        for line in text_corpus.split('\n'):
            all_tokens.extend(self._tokenize(line))

        # Collect unique tokens and assign IDs, starting after reserved tokens
        unique_tokens = sorted(list(set(all_tokens)))

        # 1. Add reserved tokens first
        for i, token in enumerate(self.reserved_tokens):
            self.vocab[token] = i
            self.id_to_token[i] = token

        # 2. Add corpus tokens
        current_id = len(self.reserved_tokens)
        for token in unique_tokens:
            if token not in self.vocab:
                self.vocab[token] = current_id
                self.id_to_token[current_id] = token
                current_id += 1

        print(f"[Tokenizer] Vocabulary Size: {self.vocab_size}")

    def encode(self, text, add_special_tokens=True):
        """
        Converts text into a list of token IDs.

        Args:
            text (str): The input text.
            add_special_tokens (bool): Whether to prepend SOS and append EOS.

        Returns:
            list[int]: The list of token IDs.
        """
        tokens = self._tokenize(text)
        token_ids = []

        if add_special_tokens:
            token_ids.append(self.vocab.get(self.start_of_sequence_token))

        for token in tokens:
            # Use UNK token ID if the token is not in the vocab
            token_id = self.vocab.get(token, self.vocab.get(self.unk_token))
            token_ids.append(token_id)

        if add_special_tokens:
            token_ids.append(self.vocab.get(self.end_of_sequence_token))

        return token_ids

    def decode(self, token_ids):
        """
        Converts a list/tensor of token IDs back into a readable string.

        Args:
            token_ids (list[int] or torch.Tensor): The sequence of token IDs.

        Returns:
            str: The decoded text.
        """
        # Ensure we are working with a list of integers
        if hasattr(token_ids, 'tolist'):
            ids = token_ids.tolist()
        else:
            ids = token_ids

        # Filter out special tokens like SOS and PAD for cleaner output
        decoded_tokens = []
        for id in ids:
            token = self.id_to_token.get(id, self.unk_token)
            if token not in [self.start_of_sequence_token, self.padding_token, self.end_of_sequence_token]:
                decoded_tokens.append(token)

        # Join tokens with a space. This is a simplification for word-level tokenization.
        return ' '.join(decoded_tokens)

    @property
    def vocab_size(self):
        """Returns the total number of unique tokens in the vocabulary."""
        return len(self.vocab)