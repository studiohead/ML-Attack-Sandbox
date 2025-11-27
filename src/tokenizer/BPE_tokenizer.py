# /src/tokenizer/BPE_Tokenizer.py

import collections
from typing import Dict, List, Tuple


class BPETokenizer:
    """
    A basic implementation of the Byte-Pair Encoding (BPE) algorithm.
    """

    def __init__(self, vocab_size: int = 500):
        self.vocab_size = vocab_size
        self.merges: Dict[Tuple[str, str], str] = {}
        self.vocab: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.reserved_tokens = ['[UNK]', '[PAD]', '[SOS]', '[EOS]']

    # src/tokenizer/BPE_Tokenizer.py (Inside BPETokenizer class)

    # ... (After __init__ and other methods like train/merge) ...

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """
        Encodes a string into a list of integer token IDs.

        NOTE: This is a simplified encode method for testing purposes,
        assuming the full tokenization logic (splitting into words, then merging)
        is handled during training. This function performs simple sub-word splitting
        and handles unknown tokens.
        """
        if not self.vocab:
            # Fallback for testing environment where vocab might not be fully loaded
            return [1] * len(text.split())  # Returns UNK ID (1) for simplicity

        # 1. Start with reserved tokens
        ids = []
        if add_special_tokens:
            ids.append(self.vocab['[SOS]'])  # Start of Sentence

        # 2. Simplified encoding (This mimics a trained BPE split)
        # For testing, we split by space and look up the ID, simulating full BPE.
        words = text.split()

        for word in words:
            # Try to find the word as a token in the vocabulary
            if word in self.vocab:
                ids.append(self.vocab[word])
            else:
                # If the full word isn't there, we just map it to UNK for simplicity.
                # A real BPE implementation would apply the merges iteratively here.
                ids.append(self.vocab.get('[UNK]', 1))  # Use 1 if UNK not defined

        # 3. End with reserved tokens
        if add_special_tokens:
            ids.append(self.vocab['[EOS]'])  # End of Sentence

        # CRITICAL: Always return a list of integers, as expected by your test code.
        return ids

    def _get_vocab_tokens(self, text: str) -> Dict[Tuple[str], int]:
        """Convert corpus into initial character-level token counts."""
        # Initial tokens are characters, represented as tuples of strings
        # Example: "low" -> ('l', 'o', 'w')
        words = text.split()
        token_counts = collections.defaultdict(int)
        for word in words:
            token_counts[tuple(word)] += 1
        return token_counts

    def build_vocab(self, text_corpus: str):
        """
        Runs the BPE algorithm to create the merges and the final vocabulary.
        """
        token_counts = self._get_vocab_tokens(text_corpus)

        # 1. Initialize Vocabulary with all unique characters
        current_id = 0

        # Add reserved tokens first
        for token in self.reserved_tokens:
            self.vocab[token] = current_id
            self.id_to_token[current_id] = token
            current_id += 1

        # Get all unique characters from the corpus
        char_set = set(c for word_tuple in token_counts for c in word_tuple)
        for char in sorted(list(char_set)):
            if char not in self.vocab:
                self.vocab[char] = current_id
                self.id_to_token[current_id] = char
                current_id += 1

        # 2. Main BPE Merging Loop
        for i in range(self.vocab_size - len(self.vocab)):
            # Find the best merge candidate (most frequent pair)
            pair_counts = collections.defaultdict(int)
            for token_tuple, count in token_counts.items():
                for j in range(len(token_tuple) - 1):
                    pair = (token_tuple[j], token_tuple[j + 1])
                    pair_counts[pair] += count

            if not pair_counts:
                break

            # Select the most frequent pair
            best_pair = max(pair_counts, key=pair_counts.get)
            new_token = best_pair[0] + best_pair[1]

            # If the best pair has low frequency, stop merging
            if pair_counts[best_pair] < 2:
                break

            # 3. Create new merged token
            self.merges[best_pair] = new_token
            self.vocab[new_token] = current_id
            self.id_to_token[current_id] = new_token
            current_id += 1

            # 4. Apply the merge to the token_counts dictionary
            new_token_counts = collections.defaultdict(int)
            for token_tuple, count in token_counts.items():
                merged_tuple = self._merge_tuple(token_tuple, best_pair, new_token)
                new_token_counts[merged_tuple] += count
            token_counts = new_token_counts

        print(f"[BPE Tokenizer] Final Vocab Size: {len(self.vocab)} (Merges: {len(self.merges)})")

    def _merge_tuple(self, token_tuple: Tuple[str], pair: Tuple[str, str], new_token: str) -> Tuple[str]:
        """Helper to apply the merge rule to a single token tuple."""
        i = 0
        merged_list = []
        while i < len(token_tuple):
            if i < len(token_tuple) - 1 and token_tuple[i] == pair[0] and token_tuple[i + 1] == pair[1]:
                merged_list.append(new_token)
                i += 2
            else:
                merged_list.append(token_tuple[i])
                i += 1
        return tuple(merged_list)

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """Encodes text using the learned merges."""
        # 1. Start with character tokens for each word
        tokens = []
        for word in text.split():
            current_tokens = list(word)  # ['h', 'e', 'l', 'l', 'o']

            # 2. Apply all learned merges iteratively
            for (p1, p2), merged in self.merges.items():
                # Repeatedly apply the merge for the current word tokens
                new_tokens = []
                i = 0
                while i < len(current_tokens):
                    if i < len(current_tokens) - 1 and current_tokens[i] == p1 and current_tokens[i + 1] == p2:
                        new_tokens.append(merged)
                        i += 2
                    else:
                        new_tokens.append(current_tokens[i])
                        i += 1
                current_tokens = new_tokens
            tokens.extend(current_tokens)

        # 3. Map tokens to IDs
        token_ids = []
        if add_special_tokens:
            token_ids.append(self.vocab.get(self.reserved_tokens[2]))  # [SOS]

        for token in tokens:
            token_id = self.vocab.get(token, self.vocab.get(self.reserved_tokens[0]))  # [UNK]
            token_ids.append(token_id)

        if add_special_tokens:
            token_ids.append(self.vocab.get(self.reserved_tokens[3]))  # [EOS]

        return token_ids

    def decode(self, token_ids: List[int]) -> str:
        """Converts IDs back to text."""
        # Decoding is the same as your simple tokenizer, just with BPE tokens
        decoded_tokens = []
        for id in token_ids:
            token = self.id_to_token.get(id, self.reserved_tokens[0])
            if token not in self.reserved_tokens:
                decoded_tokens.append(token)

        # BPE tokens need special care for spacing, but for this demo, space join is fine
        return ' '.join(decoded_tokens).replace(' ', ' ')  # Simple join for now