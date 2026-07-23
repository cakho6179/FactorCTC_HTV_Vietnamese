import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiTaskFactorLoss(nn.Module):
    """
    Total Loss Function for FactorCTC:
      L = L_CTC(Full) + lambda_aux * (L_CTC(Base) + L_CTC(Tone) + L_CTC(Mod)) + mu * L_align
    """
    def __init__(self, lambda_aux=0.3, mu_align=0.1, blank_idx=0):
        super().__init__()
        self.lambda_aux = lambda_aux
        self.mu_align = mu_align
        self.blank_idx = blank_idx
        self.ctc_loss = nn.CTCLoss(blank=blank_idx, zero_infinity=True)

    def forward(self, outputs, input_lengths, f_targets, b_targets, t_targets, m_targets, target_lengths):
        """
        outputs: Dict containing 'l_full', 'l_base', 'l_tone', 'l_mod'
        input_lengths: [B] tensor of sequence time steps
        *_targets: Target label tensors [B, L]
        target_lengths: [B] tensor of ground truth label lengths
        """
        # PyTorch CTC Loss expects logits shape: [T, B, C]
        lf = outputs['l_full'].log_softmax(dim=-1).permute(1, 0, 2)
        lb = outputs['l_base'].log_softmax(dim=-1).permute(1, 0, 2)
        lt = outputs['l_tone'].log_softmax(dim=-1).permute(1, 0, 2)
        lm = outputs['l_mod'].log_softmax(dim=-1).permute(1, 0, 2)
        
        # CTC Losses for main and auxiliary branches
        loss_full = self.ctc_loss(lf, f_targets, input_lengths, target_lengths)
        loss_base = self.ctc_loss(lb, b_targets, input_lengths, target_lengths)
        loss_tone = self.ctc_loss(lt, t_targets, input_lengths, target_lengths)
        loss_mod  = self.ctc_loss(lm, m_targets, input_lengths, target_lengths)
        
        loss_aux = loss_base + loss_tone + loss_mod
        
        # Temporal Blank Alignment Loss (KL Divergence between blank probabilities)
        p_full_blank = outputs['l_full'].softmax(dim=-1)[:, :, self.blank_idx]
        p_base_blank = outputs['l_base'].softmax(dim=-1)[:, :, self.blank_idx]
        p_tone_blank = outputs['l_tone'].softmax(dim=-1)[:, :, self.blank_idx]
        p_mod_blank  = outputs['l_mod'].softmax(dim=-1)[:, :, self.blank_idx]
        
        loss_align = (
            F.mse_loss(p_base_blank, p_full_blank) +
            F.mse_loss(p_tone_blank, p_full_blank) +
            F.mse_loss(p_mod_blank,  p_full_blank)
        )
        
        total_loss = loss_full + self.lambda_aux * loss_aux + self.mu_align * loss_align
        
        return {
            'total_loss': total_loss,
            'loss_full': loss_full,
            'loss_aux': loss_aux,
            'loss_align': loss_align
        }
