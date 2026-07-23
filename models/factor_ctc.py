import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import ResNet18MultiScale
from .conformer import ConformerEncoder
from .gsf_module import GatedSemanticFusion

class FactorCTC_GSF(nn.Module):
    """
    FactorCTC-GSF: Morphological Decomposition with Multi-Scale Gated Semantic Fusion
    for Vietnamese Handwritten Text Recognition.
    """
    def __init__(self, converter, d_model=512, n_conformer=4, n_heads=8, conv_kernel=31, d_embed=128):
        super().__init__()
        self.converter = converter
        self.d_model = d_model
        
        n_full = len(converter.character_full)
        n_base = len(converter.character_base)
        n_tone = converter.n_tone
        n_mod = converter.n_mod
        
        # 1. Feature Extractor
        self.backbone = ResNet18MultiScale(d_model=d_model)
        
        # 2. Conformer Temporal Encoder
        self.conformer = ConformerEncoder(
            d_model=d_model,
            ff_dim=d_model * 4,
            n_layers=n_conformer,
            n_heads=n_heads,
            conv_kernel_size=conv_kernel
        )
        
        # 3. Factorized Prediction Heads
        # Base Head (Deep Conformer features)
        self.head_base = nn.Linear(d_model, n_base)
        
        # Tone & Modifier Heads (Multi-Scale: Shallow CNN + Deep Conformer)
        self.tone_proj = nn.Sequential(
            nn.Linear(d_model + d_model // 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_tone)
        )
        self.mod_proj = nn.Sequential(
            nn.Linear(d_model + d_model // 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_mod)
        )
        
        # 4. Gated Semantic Fusion (GSF)
        self.gsf = GatedSemanticFusion(
            n_base=n_base,
            n_tone=n_tone,
            n_mod=n_mod,
            d_model=d_model,
            d_embed=d_embed
        )
        
        # 5. Main Full-Character Head
        self.head_full = nn.Linear(d_model, n_full)

    def forward(self, x):
        # x: [B, 1, H, W]
        s_deep, s_shallow = self.backbone(x)     # s_deep: [B, T, d_model], s_shallow: [B, T, d_model//2]
        s_conf = self.conformer(s_deep)          # [B, T, d_model]
        
        # Factored prediction logits & soft distributions
        l_base = self.head_base(s_conf)          # [B, T, n_base]
        p_base = F.softmax(l_base, dim=-1)
        
        # Multi-scale concatenated features for Tone & Modifier
        s_multiscale = torch.cat([s_conf, s_shallow], dim=-1)  # [B, T, d_model + d_model//2]
        
        l_tone = self.tone_proj(s_multiscale)    # [B, T, n_tone]
        p_tone = F.softmax(l_tone, dim=-1)
        
        l_mod  = self.mod_proj(s_multiscale)     # [B, T, n_mod]
        p_mod  = F.softmax(l_mod, dim=-1)
        
        # Gated Semantic Fusion (GSF) forward pass
        s_fused, gate = self.gsf(s_conf, p_base, p_tone, p_mod)  # [B, T, d_model]
        
        # Main Full Character prediction logits
        l_full = self.head_full(s_fused)         # [B, T, n_full]
        
        return {
            'l_full': l_full,
            'l_base': l_base,
            'l_tone': l_tone,
            'l_mod':  l_mod,
            'gate':   gate
        }

    def decode_inference(self, x):
        """Inference mode: returns decoded text string for full character head."""
        self.eval()
        with torch.no_grad():
            out = self.forward(x)
            l_full = out['l_full']
            pred_ids = l_full.argmax(dim=-1).cpu().numpy()
            
            decoded_texts = []
            for batch_idx in range(len(pred_ids)):
                text = self.converter.decode_ctc(pred_ids[batch_idx], branch='full')
                decoded_texts.append(text)
            return decoded_texts
