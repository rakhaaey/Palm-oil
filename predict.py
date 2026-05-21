import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import pywt
import numpy as np
import os

# --- KODE ARSITEKTUR (Harus sama dengan di train.py) ---
class SawitDWTNet(nn.Module):
    def __init__(self, num_classes):
        super(SawitDWTNet, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16 * 16, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

# --- FUNGSI DWT (Harus sama dengan di train.py) ---
def dwt_transform(img_tensor):
    img_np = img_tensor.numpy().transpose(1, 2, 0)
    channels = []
    for i in range(3):
        coeffs = pywt.dwt2(img_np[:, :, i], 'haar')
        LL, (LH, HL, HH) = coeffs
        channels.append(LL)
    LL_combined = np.stack(channels, axis=2)
    return torch.from_numpy(LL_combined).permute(2, 0, 1).float()

# --- PREDIKSI ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class_names = ['0Immature', '1PartiallyRipe', '2FullyRipe', '3OverRipe', '4Decayed']

# 1. Load Model
model = SawitDWTNet(num_classes=5).to(device)
model.load_state_dict(torch.load('model_sawit_dwt.pth'))
model.eval()

# 2. Fungsi Prediksi Gambar
def predict_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Lambda(dwt_transform)
    ])
    
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img_tensor)
        _, predicted = torch.max(output, 1)
        
    print(f"Hasil Prediksi untuk {os.path.basename(image_path)} : {class_names[predicted.item()]}")

# --- COBA TEST SATU GAMBAR ---
# Masukkan path salah satu gambar dari folder val kamu di sini
test_img_path = 'dataset/val/2FullyRipe/FullyRipe0.jpg' 

# Pastikan file gambarnya ada sebelum di-run!
if os.path.exists(test_img_path):
    predict_image(test_img_path)
else:
    print(f"Ganti 'test_img_path' di dalam kode dengan salah satu path foto sawit yang ada di folder val kamu!")