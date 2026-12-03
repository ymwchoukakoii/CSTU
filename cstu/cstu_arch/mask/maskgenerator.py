import random

import torch
from torch import nn


class MaskGenerator(nn.Module):
    """Mask generator."""

    def __init__(self, num_tokens, mask_ratio):
        super().__init__()
        self.num_tokens = num_tokens
        self.mask_ratio = mask_ratio
        self.sort = True

    def uniform_rand(self):
        mask = list(range(int(self.num_tokens)))
        random.shuffle(mask)
        mask_len = int(self.num_tokens * self.mask_ratio)
        self.masked_tokens = mask[:mask_len]
        self.unmasked_tokens = mask[mask_len:]
        if self.sort:
            self.masked_tokens = sorted(self.masked_tokens)
            self.unmasked_tokens = sorted(self.unmasked_tokens)
        return self.unmasked_tokens, self.masked_tokens

    def weighted_rand(self, weights):
        """Sample masked tokens without replacement from non-uniform weights."""
        weights = torch.as_tensor(weights, dtype=torch.float32).flatten()
        if weights.numel() != self.num_tokens:
            raise ValueError(
                "Mask weight size {} does not match token count {}.".format(
                    weights.numel(), self.num_tokens
                )
            )
        probabilities = weights.clamp_min(0.0)
        if probabilities.sum() <= 0:
            return self.uniform_rand()

        mask_len = int(self.num_tokens * self.mask_ratio)
        masked_tokens = torch.multinomial(
            probabilities / probabilities.sum(),
            num_samples=mask_len,
            replacement=False,
        ).cpu().tolist()
        masked_token_set = set(masked_tokens)
        self.masked_tokens = sorted(masked_tokens) if self.sort else masked_tokens
        self.unmasked_tokens = [
            token for token in range(self.num_tokens) if token not in masked_token_set
        ]
        if not self.sort:
            random.shuffle(self.unmasked_tokens)
        return self.unmasked_tokens, self.masked_tokens

    def forward(self):
        self.unmasked_tokens, self.masked_tokens = self.uniform_rand()
        return self.unmasked_tokens, self.masked_tokens
