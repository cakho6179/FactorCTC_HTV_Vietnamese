import os
import cv2
import argparse
import numpy as np
import torch

from data.label_converter import FactorCTCLabelConverter
from models.factor_ctc import FactorCTC_GSF

def predict_single_image(image_path, model, converter, img_h=64, img_w_max=1024, device="cuda"):
    model.eval()
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not load image at {image_path}")
        
    h, w = img.shape
    aspect = w / float(h)
    new_w = int(img_h * aspect)
    new_w = max(16, min(new_w, img_w_max))
    
    img_resized = cv2.resize(img, (new_w, img_h), interpolation=cv2.INTER_AREA)
    img_norm = (255.0 - img_resized.astype(np.float32)) / 255.0
    img_tensor = torch.tensor(img_norm).unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, H, W]
    
    with torch.no_grad():
        out = model(img_tensor)
        l_full = out['l_full']
        pred_ids = l_full.argmax(dim=-1).cpu().numpy()[0]
        text = converter.decode_ctc(pred_ids, branch='full')
        
    return text

def main():
    parser = argparse.ArgumentParser(description="Predict Vietnamese text line image using FactorCTC")
    parser.add_argument("--image", type=str, required=True, help="Path to input line image")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    converter = FactorCTCLabelConverter(checkpoint['vocab_full'])
    
    model = FactorCTC_GSF(converter=converter).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    
    predicted_text = predict_single_image(args.image, model, converter, device=device)
    print(f"Predicted Text: {predicted_text}")

if __name__ == "__main__":
    main()
