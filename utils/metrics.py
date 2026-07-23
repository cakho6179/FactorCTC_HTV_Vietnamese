import editdistance

def compute_cer(predictions, targets):
    """Computes Character Error Rate (CER %)."""
    total_dist = 0
    total_len = 0
    for pred, target in zip(predictions, targets):
        total_dist += editdistance.eval(pred, target)
        total_len += max(1, len(target))
    return (total_dist / total_len) * 100.0

def compute_wer(predictions, targets):
    """Computes Word Error Rate (WER %)."""
    total_dist = 0
    total_len = 0
    for pred, target in zip(predictions, targets):
        pred_words = pred.strip().split()
        target_words = target.strip().split()
        total_dist += editdistance.eval(pred_words, target_words)
        total_len += max(1, len(target_words))
    return (total_dist / total_len) * 100.0

def compute_dcer(predictions, targets, decomposer):
    """
    Computes Diacritic Character Error Rate (D-CER %).
    Measures error rate specifically on tone and modification marks.
    """
    total_dist = 0
    total_len = 0
    for pred, target in zip(predictions, targets):
        _, pred_t, pred_m = decomposer.decompose(pred)
        _, target_t, target_m = decomposer.decompose(target)
        
        pred_diac = list(zip(pred_t, pred_m))
        target_diac = list(zip(target_t, target_m))
        
        total_dist += editdistance.eval(pred_diac, target_diac)
        total_len += max(1, len(target_diac))
        
    return (total_dist / total_len) * 100.0
