import os
import argparse
import pandas as pd
import torch

from config import Config
from data.label_converter import FactorCTCLabelConverter
from data.dataset import HTRDataset, pad_collate_fn
from models.factor_ctc import FactorCTC_GSF
from utils.metrics import compute_cer, compute_wer, compute_dcer
from data.decomposer import VietnameseDecomposer
from torch.utils.data import DataLoader

def main():
    parser = argparse.ArgumentParser(description="Evaluate FactorCTC-GSF Model Checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint .pth")
    parser.add_argument("--test_csv", type=str, required=True, help="Path to test CSV")
    parser.add_argument("--img_dir", type=str, default="", help="Directory containing test images")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading checkpoint from: {args.checkpoint}")
    
    checkpoint = torch.load(args.checkpoint, map_location=device)
    vocab_full = checkpoint['vocab_full']
    
    converter = FactorCTCLabelConverter(vocab_full)
    decomposer = VietnameseDecomposer()
    
    model = FactorCTC_GSF(converter=converter).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    
    test_df = pd.read_csv(args.test_csv)
    test_ds = HTRDataset(test_df, img_dir=args.img_dir, converter=converter, is_train=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=pad_collate_fn)
    
    all_preds = []
    all_targets = []
    
    print(f"Evaluating {len(test_ds)} test samples...")
    with torch.no_grad():
        for batch in test_loader:
            imgs, _, _, _, _, _, _, texts = batch
            imgs = imgs.to(device)
            preds = model.decode_inference(imgs)
            all_preds.extend(preds)
            all_targets.extend(texts)
            
    cer = compute_cer(all_preds, all_targets)
    wer = compute_wer(all_preds, all_targets)
    dcer = compute_dcer(all_preds, all_targets, decomposer)
    
    print(f"\n==========================================")
    print(f" EVALUATION RESULTS")
    print(f"==========================================")
    print(f" Character Error Rate (CER): {cer:.2f}%")
    print(f" Word Error Rate (WER):      {wer:.2f}%")
    print(f" Diacritic Error Rate (D-CER): {dcer:.2f}%")
    print(f"==========================================\n")

if __name__ == "__main__":
    main()
