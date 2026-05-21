import os

base_dir = 'dataset'
for split in ['train', 'val']:
    print(f"--- Folder {split} ---")
    split_path = os.path.join(base_dir, split)
    if os.path.exists(split_path):
        for kelas in os.listdir(split_path):
            jumlah = len(os.listdir(os.path.join(split_path, kelas)))
            print(f"Kelas {kelas}: {jumlah} gambar")
    else:
        print(f"Folder {split} tidak ditemukan!")