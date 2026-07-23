import torch
import torch.nn as nn
import torch.nn.functional as F

class GatedSemanticFusion(nn.Module):
    """
    Gated Semantic Fusion (GSF) Module.
    Converts factored branch probability distributions (Base, Tone, Modifier)
    into continuous semantic vectors, projecting them into a soft channel-attention gate.
    
    Crucially: The gate operates on the FORWARD PASS ONLY, eliminating gradient conflict
    between auxiliary CTC heads and the main full-character CTC head.
    """
    def __init__(self, n_base, n_tone=7, n_mod=6, d_model=512, d_embed=128):
        super().__init__()
        
        # Learnable semantic embedding matrices
        self.embed_base = nn.Embedding(n_base, d_embed)
        self.embed_tone = nn.Embedding(n_tone, d_embed)
        self.embed_mod = nn.Embedding(n_mod, d_embed)
        
        # Gate projection network
        self.gate_proj = nn.Sequential(
            nn.Linear(d_model + d_embed, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid()
        )

    def forward(self, s_conf, p_base, p_tone, p_mod):
        """
        s_conf: Deep Conformer features [B, T, d_model]
        p_base: Base branch probabilities [B, T, n_base]
        p_tone: Tone branch probabilities [B, T, n_tone]
        p_mod:  Modifier branch probabilities [B, T, n_mod]
        """
        # Step 1: Semantic Re-projection via soft lookup
        c_base = torch.matmul(p_base, self.embed_base.weight)  # [B, T, d_embed]
        c_tone = torch.matmul(p_tone, self.embed_tone.weight)  # [B, T, d_embed]
        c_mod  = torch.matmul(p_mod,  self.embed_mod.weight)   # [B, T, d_embed]
        
        c_ctx = c_base + c_tone + c_mod  # Combined morphological estimate [B, T, d_embed]
        
        # Step 2: Channel-Attention Gate computation
        gate_input = torch.cat([s_conf, c_ctx], dim=-1)  # [B, T, d_model + d_embed]
        g = self.gate_proj(gate_input)                    # [B, T, d_model]
        
        # Step 3: Non-destructive feature amplification
        s_fused = s_conf * (1.0 + g)  # Residual channel gating
        
        return s_fused, g
