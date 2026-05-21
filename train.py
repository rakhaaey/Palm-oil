import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
import pywt
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os

# --- KONFIGURASI ---
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- CUSTOM DATASET UNTUK FEATURE FUSION ---
# Dataset ini akan mengeluarkan dua output: Gambar RGB asli dan Gambar hasil DWT
class SawitFusionDataset(Dataset):
    def __init__(self, root_dir, transform_rgb=None, transform_dwt=None):
        self.base_dataset = datasets.ImageFolder(root_dir)
        self.transform_rgb = transform_rgb
        self.transform_dwt = transform_dwt
        self.classes = self.base_dataset.classes

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        path, label = self.base_dataset.samples[idx]
        img = Image.open(path).convert('RGB')
        
        img_rgb = self.transform_rgb(img)
        img_dwt = self.transform_dwt(img)
        
        return img_rgb, img_dwt, label

# --- FUNGSI DWT ---
def dwt_transform(img_tensor):
    img_np = img_tensor.numpy().transpose(1, 2, 0)
    channels = []
    for i in range(3):
        coeffs = pywt.dwt2(img_np[:, :, i], 'haar')
        LL, (LH, HL, HH) = coeffs
        channels.append(LL)
    LL_combined = np.stack(channels, axis=2)
    return torch.from_numpy(LL_combined).permute(2, 0, 1).float()

# --- TRANSFORMASI ---
rgb_transforms = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor()
])

dwt_transforms = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Lambda(dwt_transform)
])

# Load Dataset
train_dataset = SawitFusionDataset('dataset/train', transform_rgb=rgb_transforms, transform_dwt=dwt_transforms)
val_dataset = SawitFusionDataset('dataset/val', transform_rgb=rgb_transforms, transform_dwt=dwt_transforms)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

# --- ARSITEKTUR FEATURE FUSION (SESUAI JUDUL DOSBIM) ---
class SawitFusionNet(nn.Module):
    def __init__(self, num_classes):
        super(SawitFusionNet, self).__init__()
        
        # Cabang 1: RGB-CNN
        self.branch_rgb = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Flatten()
        )
        
        # Cabang 2: DWT-CNN
        self.branch_dwt = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Flatten()
        )
        
        # Gabungkan Fitur (Fusion)
        # RGB: 64 * 32 * 32 = 65536 | DWT: 64 * 16 * 16 = 16384
        self.classifier = nn.Sequential(
            nn.Linear((64 * 32 * 32) + (64 * 16 * 16), 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x_rgb, x_dwt):
        f_rgb = self.branch_rgb(x_rgb)
        f_dwt = self.branch_dwt(x_dwt)
        combined = torch.cat((f_rgb, f_dwt), dim=1)
        return self.classifier(combined)

# --- TRAINING LOOP ---
model = SawitFusionNet(num_classes=len(train_dataset.classes)).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

history = {'train_loss': [], 'train_acc': [], 'val_acc': []}

print(f"Memulai Training FEATURE FUSION pada device: {DEVICE}")

for epoch in range(EPOCHS):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for img_rgb, img_dwt, labels in train_loader:
        img_rgb, img_dwt, labels = img_rgb.to(DEVICE), img_dwt.to(DEVICE), labels.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(img_rgb, img_dwt) # Dua input sekaligus
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    # Validasi
    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for img_rgb, img_dwt, labels in val_loader:
            img_rgb, img_dwt, labels = img_rgb.to(DEVICE), img_dwt.to(DEVICE), labels.to(DEVICE)
            outputs = model(img_rgb, img_dwt)
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()
            
    train_acc = 100. * correct / total
    val_acc = 100. * val_correct / val_total
    history['train_loss'].append(running_loss/len(train_loader))
    history['train_acc'].append(train_acc)
    history['val_acc'].append(val_acc)
    
    print(f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {history['train_loss'][-1]:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

# Plotting
plt.figure(figsize=(10, 5))
plt.plot(range(1, EPOCHS+1), history['train_acc'], label='Train Acc')
plt.plot(range(1, EPOCHS+1), history['val_acc'], label='Val Acc')
plt.title('Akurasi Model Feature Fusion (RGB + DWT)')
plt.legend()
plt.savefig('grafik_fusion.png')
plt.show()

torch.save(model.state_dict(), 'model_sawit_fusion.pth')
print("Model Fusion Berhasil Disimpan!")