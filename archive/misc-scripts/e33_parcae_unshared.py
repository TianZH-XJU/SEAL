"""E33: Weight-tying ablation - unshared adapter per recurrence step.

Compares:
- Weight-tied: single DiagonalInjection shared across all recurrence steps
- Weight-unshared: per-step DiagonalInjection (one per recurrence step)

This tests the hypothesis that weight-tying is the mechanism causing
token-level credit detectability loss in loop transformers.
"""
import sys
sys.path.insert(0, r"D:\ccar-lab\nano-vllm")
sys.path.insert(0, r"D:\ccar-lab\acl_root")

from nanovllm.models.parcae import ParcaeForCausalLM, DiagonalInjection
from torch import nn


class ParcaeForCausalLMUnshared(ParcaeForCausalLM):
    """Parcae with unshared adapters (one per recurrence step)."""
    
    def __init__(self, config, recurrence_depth=None):
        super().__init__(config, recurrence_depth)
        c = config
        # Replace single adapter with per-step adapters
        # Keep the original as adapter[0] for weight tying comparison
        orig_adapter = self.transformer.adapter
        self.transformer.adapter = nn.ModuleList([
            DiagonalInjection(c.state_dim, c.n_embd)
            for _ in range(self.num_steps)
        ])
        # Initialize all adapters from the original (weight-tied baseline)
        for i in range(self.num_steps):
            self.transformer.adapter[i].load_state_dict(orig_adapter.state_dict())
    
    def core_block_forward(self, x, embeds, positions, step=0):
        """Forward with step-specific adapter."""
        c = self.config
        x = self.transformer.adapter[step](x, embeds)
        for i, block in enumerate(self.transformer.core_block):
            vidx = str(c.n_prelude + i)
            ve = self.value_embeds[vidx](self._input_ids) if vidx in self.value_embeds else None
            x = block(x, positions, self.rotary, ve)
        return x
    
    def forward(self, input_ids, positions):
        """Forward with per-step adapters."""
        c = self.config
        self._input_ids = input_ids
        x = self.transformer.wte(input_ids)
        for i, block in enumerate(self.transformer.prelude):
            vidx = str(i)
            ve = self.value_embeds[vidx](input_ids) if vidx in self.value_embeds else None
            x = block(x, positions, self.rotary, ve)
        if c.prelude_norm:
            x = self.transformer.ln_prelude(x)
        embeds = x
        state = self.initialize_state(embeds)
        for step in range(self.num_steps):
            state = self.core_block_forward(state, embeds, positions, step=step)
        x = self.transformer.C(state)
        for i, block in enumerate(self.coda):
            vidx = str(c.n_prelude + c.n_core + i)
            ve = self.value_embeds[vidx](input_ids) if vidx in self.value_embeds else None
            x = block(x, positions, self.rotary, ve)
        return self.transformer.ln_f(x)
