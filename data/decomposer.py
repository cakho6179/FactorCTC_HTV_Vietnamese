import unicodedata

class VietnameseDecomposer:
    """
    Decomposes any Vietnamese Unicode character into a (base, tone, modifier) triple:
      - base: Latin base character (a-z, A-Z, 0-9, etc.) or modified base symbol
      - tone: 0 (None), 1 (Acute/Sắc), 2 (Grave/Huyền), 3 (Hook/Hỏi), 4 (Tilde/Ngã), 5 (Dot-below/Nặng)
      - modifier: 0 (None), 1 (Circumflex/Mũ: â,ê,ô), 2 (Breve/Trăng: ă), 3 (Horn/Móc: ơ,ư), 4 (Bar/Gạch: đ)
    """
    TONE_MAP = {
        '\u0301': 1,  # Acute (Sắc)
        '\u0300': 2,  # Grave (Huyền)
        '\u0309': 3,  # Hook-above (Hỏi)
        '\u0303': 4,  # Tilde (Ngã)
        '\u0323': 5   # Dot-below (Nặng)
    }
    
    MODIFIER_MAP = {
        '\u0302': 1,  # Circumflex (â, ê, ô)
        '\u0306': 2,  # Breve (ă)
        '\u031b': 3,  # Horn (ơ, ư)
    }

    def __init__(self):
        self._build_recompose_map()

    def decompose_char(self, char):
        if not char:
            return '', 0, 0
        
        if char == 'đ':
            return 'd', 0, 4
        if char == 'Đ':
            return 'D', 0, 4

        nfd = unicodedata.normalize('NFD', char)
        base = ''
        tone = 0
        mod = 0

        for ch in nfd:
            if ch in self.TONE_MAP:
                tone = self.TONE_MAP[ch]
            elif ch in self.MODIFIER_MAP:
                mod = self.MODIFIER_MAP[ch]
            else:
                base += ch

        base = unicodedata.normalize('NFC', base)
        return base, tone, mod

    def _build_recompose_map(self):
        self.recompose_map = {}
        viet_chars = (
            "aàáảãạâầấẩẫậăằắẳẵặ"
            "eèéẻẽẹêềếểễệ"
            "iìíỉĩị"
            "oòóỏõọôồốổỗộơờớởỡợ"
            "uùúủũụưừứửữự"
            "yỳýỷỹỵ"
            "đ"
        )
        viet_chars += viet_chars.upper()
        for ch in viet_chars:
            b, t, m = self.decompose_char(ch)
            self.recompose_map[(b, t, m)] = ch

    def recompose_char(self, base, tone, mod):
        if (base, tone, mod) in self.recompose_map:
            return self.recompose_map[(base, tone, mod)]
        
        if mod == 4:
            if base == 'd': return 'đ'
            if base == 'D': return 'Đ'

        nfd_str = base
        inv_mod = {v: k for k, v in self.MODIFIER_MAP.items()}
        inv_tone = {v: k for k, v in self.TONE_MAP.items()}
        
        if mod in inv_mod:
            nfd_str += inv_mod[mod]
        if tone in inv_tone:
            nfd_str += inv_tone[tone]

        return unicodedata.normalize('NFC', nfd_str)

    def decompose(self, text):
        bases, tones, mods = [], [], []
        for ch in text:
            b, t, m = self.decompose_char(ch)
            bases.append(b)
            tones.append(t)
            mods.append(m)
        return ''.join(bases), tones, mods
