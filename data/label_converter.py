import torch
from .decomposer import VietnameseDecomposer

class FactorCTCLabelConverter:
    """
    Converts between text labels and numerical label tensors for 4 parallel branches:
      1. Full Character CTC Head (Full vocabulary: ~160 classes + blank)
      2. Base CTC Head (Base character vocabulary: ~76 classes + blank)
      3. Tone CTC Head (6 tones + blank)
      4. Modifier CTC Head (5 modifiers + blank)
    """
    def __init__(self, character_full):
        self.decomposer = VietnameseDecomposer()
        
        # CTC Blank token is at index 0 for all vocabularies
        self.character_full = ['[blank]'] + list(character_full)
        self.dict_full = {char: idx for idx, char in enumerate(self.character_full)}
        
        # Build Base character vocabulary
        bases_set = set()
        for char in character_full:
            b, _, _ = self.decomposer.decompose_char(char)
            if b:
                bases_set.add(b)
        self.character_base = ['[blank]'] + sorted(list(bases_set))
        self.dict_base = {char: idx for idx, char in enumerate(self.character_base)}
        
        # Fixed indices for Tone and Modifier
        # Tone: 0=blank, 1=None, 2=Acute, 3=Grave, 4=Hook, 5=Tilde, 6=Dot-below
        self.n_tone = 7
        # Modifier: 0=blank, 1=None, 2=Circumflex, 3=Breve, 4=Horn, 5=Bar
        self.n_mod = 6

    def encode(self, text):
        """Converts a text string to (full_ids, base_ids, tone_ids, mod_ids)."""
        full_ids, base_ids, tone_ids, mod_ids = [], [], [], []
        
        for ch in text:
            if ch in self.dict_full:
                full_ids.append(self.dict_full[ch])
                b, t, m = self.decomposer.decompose_char(ch)
                base_ids.append(self.dict_base.get(b, 0))
                tone_ids.append(t + 1)  # Shift by 1 for CTC blank at 0
                mod_ids.append(m + 1)   # Shift by 1 for CTC blank at 0

        return (
            torch.tensor(full_ids, dtype=torch.long),
            torch.tensor(base_ids, dtype=torch.long),
            torch.tensor(tone_ids, dtype=torch.long),
            torch.tensor(mod_ids, dtype=torch.long)
        )

    def decode_ctc(self, logit_ids, branch='full'):
        """Decodes CTC greedy output (collapses consecutive duplicates and removes blanks)."""
        res = []
        prev = 0
        vocab = self.character_full if branch == 'full' else self.character_base
        
        for idx in logit_ids:
            if idx != 0 and idx != prev:
                if idx < len(vocab):
                    res.append(vocab[idx])
            prev = idx
        return ''.join(res)
