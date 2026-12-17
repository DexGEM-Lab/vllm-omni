# SPDX-License-Identifier: Apache-2.0
"""Request-local single-device GEN refinement for the Nano LIBERO joint policy."""

import torch


class SuffixRefinement:
    """Run live queries/MLPs only, attending cached anchor-step context K/V.

    anchors=-1 skips just committed action rows. With positive anchors, a
    refinement also holds the visual stack at the last joint evaluation. This
    is approximate across denoise timesteps, unlike exact UND text reuse.
    """

    def __init__(self, prefix, horizon, anchors, steps):
        self.prefix, self.horizon = prefix, horizon
        self.anchors, self.steps = anchors, steps
        self.index = 0
        self.cached = []
        self.anchor_output = None
        self.full = self.compact = 0

    def run(self, hidden, freqs, layers, und):
        # Packed order is [video | committed actions | free actions].
        stop = hidden.size(1) - self.horizon + self.prefix
        start = stop - self.prefix if self.anchors == -1 else 0
        i = self.index
        full = i == 0 or (self.anchors > 0 and i * self.anchors // self.steps != (i - 1) * self.anchors // self.steps)
        if full:
            self.cached.clear()
            self.full += 1
        else:
            self.compact += 1

            def live(x):
                return x[:, stop:] if start == 0 else torch.cat((x[:, :start], x[:, stop:]), dim=1)

            hidden = live(hidden)
            freqs = tuple(live(f) for f in freqs)
        for index, (layer, (k, v)) in enumerate(zip(layers, und, strict=True)):
            if not full:
                k, v = self.cached[index]
            hidden = layer(
                hidden,
                k_und=k,
                v_und=v,
                freqs_cos=freqs[0],
                freqs_sin=freqs[1],
                rtc_capture=(self.cached, start, stop) if full else None,
            )
        if full:
            self.anchor_output = hidden[:, start:stop].clone()
            return hidden
        return torch.cat((hidden[:, :start], self.anchor_output, hidden[:, start:]), dim=1)


def guide_prefix(actions, target, epsilon, sigma):
    """Soft, noise-consistent projection, applied only to issued command rows."""
    n = target.shape[1]
    actions[:, :n].lerp_(target * (1.0 - sigma) + epsilon * sigma, 0.8)
