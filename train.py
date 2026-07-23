import os
import time
import argparse
import pandas as pd
import torch
from tqdm import tqdm

from config import Config
from data.label_converter import FactorCTCLabelConverter
from data.dataset import build_dataloaders
from models.factor_ctc import FactorCTC_GSF
from utils.losses import MultiTaskFactorLoss
from utils.metrics import compute_cer, compute_wer, compute_dcer
from data.decomposer import VietnameseDecomposer

def train_one_epoch(model, loader, loss_fn, optimizer, scheduler, cfg, device):
    model.train()
    total_loss = 0.0
    pbar = tqdm(loader, desc="Training")
    
    for batch in pbar:
        imgs, widths, f_l, b_l, t_l, m_l, lens, _ = batch
        imgs = imgs.to(device)
        widths = widths.to(device)
        f_l, b_l, t_l, m_l = f_l.to(device), b_l.to(device), t_l.to(device), m_l.to(device)
        lens = lens.to(device)
        
        # Calculate time step length after backbone 4x horizontal downsampling
        factor = imgs.size(3) / (widths.float() / 4.0)
        in_lens = torch.clamp(torch.ceil(widths.float() / 4.0).long(), min=1)
        in_lens = torch.max(in_lens, lens)
        
        optimizer.zero_grad()
        outputs = model(imgs)
        
        loss_dict = loss_fn(outputs, in_lens, f_l, b_l, t_l, m_l, lens)
        loss = loss_dict['total_loss']
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
            
        total_loss += loss.item()
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
    return total_loss / len(loader)

@torch.no_grad()
def evaluate(model, loader, converter, decomposer, device):
    model.eval()
    all_preds = []
    all_targets = []
    
    for batch in loader:
        imgs, _, _, _, _, _, _, texts = batch
        imgs = imgs.to(device)
        
        preds = model.decode_inference(imgs)
        all_preds.extend(preds)
        all_targets.extend(texts)
        
    cer = compute_cer(all_preds, all_targets)
    wer = compute_wer(all_preds, all_targets)
    dcer = compute_dcer(all_preds, all_targets, decomposer)
    
    return {'cer': cer, 'wer': wer, 'dcer': dcer, 'preds': all_preds, 'targets': all_targets}

def main():
    parser = argparse.ArgumentParser(description="Train FactorCTC-GSF Model")
    parser.add_argument("--train_csv", type=str, required=True, help="Path to train CSV")
    parser.add_argument("--val_csv", type=str, required=True, help="Path to validation CSV")
    parser.add_argument("--test_csv", type=str, required=True, help="Path to test CSV")
    parser.add_argument("--img_dir", type=str, default="", help="Directory containing images")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    args = parser.parse_args()
    
    cfg = Config()
    cfg.train_csv = args.train_csv
    cfg.val_csv = args.val_csv
    cfg.test_csv = args.test_csv
    cfg.img_dir = args.img_dir
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.lr = args.lr
    
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load dataset dataframes
    train_df = pd.read_csv(cfg.train_csv)
    val_df = pd.read_csv(cfg.val_csv)
    test_df = pd.read_csv(cfg.test_csv)
    
    # Build vocabulary from full character labels
    all_texts = train_df['label'].dropna().tolist() + val_df['label'].dropna().tolist()
    vocab_full = sorted(list(set("".join([str(t) for t in all_texts]))))
    
    converter = FactorCTCLabelConverter(vocab_full)
    decomposer = VietnameseDecomposer()
    
    train_loader, val_loader, test_loader = build_dataloaders(
        train_df, val_df, test_df, converter,
        batch_size=cfg.batch_size, num_workers=cfg.num_workers,
        img_h=cfg.img_h, img_w_max=cfg.img_w_max
    )
    
    model = FactorCTC_GSF(
        converter=converter,
        d_model=cfg.d_model,
        n_conformer=cfg.n_conformer,
        n_heads=cfg.n_heads,
        conv_kernel=cfg.conv_kernel,
        d_embed=cfg.d_embed
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    loss_fn = MultiTaskFactorLoss(lambda_aux=cfg.lambda_aux, mu_align=cfg.mu_align)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg.lr, steps_per_epoch=len(train_loader),
        epochs=cfg.epochs, pct_start=cfg.warmup_pct
    )
    
    best_cer = float('inf')
    save_path = os.path.join(cfg.output_dir, f"best_{cfg.exp_name}.pth")
    
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, scheduler, cfg, device)
        val_metrics = evaluate(model, val_loader, converter, decomposer, device)
        elapsed = time.time() - t0
        
        print(f"Epoch [{epoch:3d}/{cfg.epochs}] ({elapsed:.1f}s) | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val CER: {val_metrics['cer']:.2f}% | "
              f"Val WER: {val_metrics['wer']:.2f}% | "
              f"Val D-CER: {val_metrics['dcer']:.2f}%")
              
        if val_metrics['cer'] < best_cer:
            best_cer = val_metrics['cer']
            torch.save({
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'val_metrics': val_metrics,
                'vocab_full': vocab_full
            }, save_path)
            print(f" --> Saved best checkpoint (Val CER: {best_cer:.2f}%) to {save_path}")
            
    print("\n--- Final Test Evaluation ---")
    checkpoint = torch.load(save_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    test_metrics = evaluate(model, test_loader, converter, decomposer, device)
    print(f"Test Set Results -> CER: {test_metrics['cer']:.2f}% | WER: {test_metrics['wer']:.2f}% | D-CER: {test_metrics['dcer']:.2f}%")

if __name__ == "__main__":
    main()
