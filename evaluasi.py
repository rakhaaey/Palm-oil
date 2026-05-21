import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import pywt
import numpy as np
from PIL import Image

# --- SESUAIKAN DENGAN TRAIN.PY ---
class SawitFusionDataset(Dataset):
    def __init__(self, root_dir, transform_rgb=None, transform_dwt=None):
        self.base_dataset = datasets.ImageFolder(root_dir)
        self.transform_rgb = transform_rgb
        self.transform_dwt = transform_dwt
        self.classes = self.base_dataset.classes
    def __len__(self): return len(self.base_dataset)
    def __getitem__(self, idx):
        path, label = self.base_dataset.samples[idx]
        img = Image.open(path).convert('RGB')
        return self.transform_rgb(img), self.transform_dwt(img), label

def dwt_transform(img_tensor):
    img_np = img_tensor.numpy().transpose(1, 2, 0)
    channels = [pywt.dwt2(img_np[:,:,i], 'haar')[0] for i in range(3)]
    return torch.from_numpy(np.stack(channels, axis=2)).permute(2, 0, 1).float()

class SawitFusionNet(nn.Module):
    def __init__(self, num_classes):
        super(SawitFusionNet, self).__init__()
        self.branch_rgb = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2), nn.Flatten()
        )
        self.branch_dwt = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2), nn.Flatten()
        )
        self.classifier = nn.Sequential(
            nn.Linear((64*32*32) + (64*16*16), 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, num_classes)
        )
    def forward(self, x_rgb, x_dwt):
        return self.classifier(torch.cat((self.branch_rgb(x_rgb), self.branch_dwt(x_dwt)), dim=1))

# --- PROSES EVALUASI ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
t_rgb = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor()])
t_dwt = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor(), transforms.Lambda(dwt_transform)])

test_dataset = SawitFusionDataset('dataset/val', transform_rgb=t_rgb, transform_dwt=t_dwt)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

model = SawitFusionNet(num_classes=5).to(DEVICE)
model.load_state_dict(torch.load('model_sawit_fusion.pth'))
model.eval()

y_true, y_pred = [], []
with torch.no_grad():
    for img_rgb, img_dwt, labels in test_loader:
        outputs = model(img_rgb.to(DEVICE), img_dwt.to(DEVICE))
        y_true.extend(labels.numpy()); y_pred.extend(torch.max(outputs, 1)[1].cpu().numpy())

print(classification_report(y_true, y_pred, target_names=test_dataset.classes))
sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt='d', cmap='Blues', xticklabels=test_dataset.classes, yticklabels=test_dataset.classes)
plt.savefig('confusion_matrix_fusion.png'); plt.show()