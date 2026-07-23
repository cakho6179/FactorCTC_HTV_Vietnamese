import os
import cv2
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

try:
    import albumentations as A
    HAS_ALBUMENTATIONS = True
except ImportError:
    HAS_ALBUMENTATIONS = False


class HTRDataset(Dataset):
    """
    PyTorch Dataset for Line-Level Vietnamese Handwritten Text Recognition.
    Fixes height to target H (e.g. 64px) and dynamically scales width to preserve aspect ratio.
    """
    def __init__(self, df_or_csv, img_dir=None, converter=None, img_h=64, img_w_max=1024, is_train=True):
        if isinstance(df_or_csv, str):
            self.df = pd.read_csv(df_or_csv)
        else:
            self.df = df_or_csv.copy()
            
        self.img_dir = img_dir
        self.converter = converter
        self.img_h = img_h
        self.img_w_max = img_w_max
        self.is_train = is_train
        
        self.transform = self._build_transforms(is_train)

    def _build_transforms(self, is_train):
        if is_train and HAS_ALBUMENTATIONS:
            return A.Compose([
                A.ShiftScaleRotate(shift_limit=0.03, scale_limit=0.05, rotate_limit=3, border_mode=cv2.BORDER_CONSTANT, value=255, p=0.5),
                A.Perspective(scale=(0.02, 0.05), p=0.3),
                A.GaussianNoise(var_limit=(10.0, 30.0), p=0.3),
                A.MotionBlur(blur_limit=3, p=0.2),
            ])
        else:
            return None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row['image_path'] if self.img_dir is None else os.path.join(self.img_dir, row['image_path'])
        text = str(row['label']) if pd.notna(row['label']) else ""
        
        # Load grayscale image
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            # Fallback for missing/corrupted image
            img = np.ones((self.img_h, 128), dtype=np.uint8) * 255
            
        # Apply albumentations
        if self.transform is not None:
            augmented = self.transform(image=img)
            img = augmented['image']
            
        # Aspect ratio resize
        h, w = img.shape
        aspect = w / float(h)
        new_w = int(self.img_h * aspect)
        new_w = max(16, min(new_w, self.img_w_max))
        
        img_resized = cv2.resize(img, (new_w, self.img_h), interpolation=cv2.INTER_AREA)
        
        # Normalize to [0, 1] range & invert if background is light (ink=1, bg=0)
        img_norm = (255.0 - img_resized.astype(np.float32)) / 255.0
        img_tensor = torch.tensor(img_norm).unsqueeze(0)  # Shape: [1, H, W]
        
        if self.converter is not None:
            f_l, b_l, t_l, m_l = self.converter.encode(text)
            return img_tensor, new_w, f_l, b_l, t_l, m_l, text
        else:
            return img_tensor, new_w, text

def pad_collate_fn(batch):
    """Custom collate function for variable-width text line images."""
    imgs, widths, f_labels, b_labels, t_labels, m_labels, texts = zip(*batch)
    
    batch_size = len(imgs)
    max_w = max(w for w in widths)
    img_h = imgs[0].size(1)
    
    # Pad images to max width in batch
    padded_imgs = torch.zeros(batch_size, 1, img_h, max_w, dtype=torch.float32)
    for i, img in enumerate(imgs):
        w = img.size(2)
        padded_imgs[i, :, :, :w] = img

    f_lens = torch.tensor([len(l) for l in f_labels], dtype=torch.long)
    max_f_len = max(f_lens)
    
    padded_f = torch.zeros(batch_size, max_f_len, dtype=torch.long)
    padded_b = torch.zeros(batch_size, max_f_len, dtype=torch.long)
    padded_t = torch.zeros(batch_size, max_f_len, dtype=torch.long)
    padded_m = torch.zeros(batch_size, max_f_len, dtype=torch.long)
    
    for i in range(batch_size):
        padded_f[i, :len(f_labels[i])] = f_labels[i]
        padded_b[i, :len(b_labels[i])] = b_labels[i]
        padded_t[i, :len(t_labels[i])] = t_labels[i]
        padded_m[i, :len(m_labels[i])] = m_labels[i]
        
    return (
        padded_imgs,
        torch.tensor(widths, dtype=torch.long),
        padded_f,
        padded_b,
        padded_t,
        padded_m,
        f_lens,
        texts
    )

def build_dataloaders(train_df, val_df, test_df, converter, batch_size=32, num_workers=2, img_h=64, img_w_max=1024):
    train_ds = HTRDataset(train_df, converter=converter, img_h=img_h, img_w_max=img_w_max, is_train=True)
    val_ds = HTRDataset(val_df, converter=converter, img_h=img_h, img_w_max=img_w_max, is_train=False)
    test_ds = HTRDataset(test_df, converter=converter, img_h=img_h, img_w_max=img_w_max, is_train=False)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=pad_collate_fn, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=pad_collate_fn, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=pad_collate_fn, num_workers=num_workers)
    
    return train_loader, val_loader, test_loader
