import os
from glob import glob
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.transforms.functional as F

class IRDataset(Dataset):
    def __init__(self, root_dir, task_names=None, transform=None, patch_size=128, return_dataset_name=False):
        self.root_dir = root_dir
        self.transform = transform
        self.patch_size = patch_size
        self.return_dataset_name = return_dataset_name

        self.lq_paths = []
        self.gt_paths = []
        self.dataset_names = [] 

        if task_names is None:
            task_names = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        
        self.task_names = task_names
        self.task_to_id = {name: i for i, name in enumerate(task_names)}
        self.num_tasks = len(task_names)
        print(f"Found {self.num_tasks} tasks. Task-to-ID mapping: {self.task_to_id}")

        print(f"Aggregating data from tasks: {task_names} in '{self.root_dir}'")

        for task_name in task_names:
            task_folder = os.path.join(self.root_dir, task_name)
            lq_folder = os.path.join(task_folder, 'LQ')
            gt_folder = os.path.join(task_folder, 'GT')

            current_lq = sorted(glob(os.path.join(lq_folder, '*.*')))
            current_gt = sorted(glob(os.path.join(gt_folder, '*.*')))
            
            if not current_lq or not current_gt:
                print(f"Warning: No images found for task '{task_name}'. Skipping.")
                continue

            self.lq_paths.extend(current_lq)
            self.gt_paths.extend(current_gt)
            self.dataset_names.extend([task_name] * len(current_lq))

        if not self.lq_paths:
            raise FileNotFoundError(f"No image files found in '{root_dir}' for specified tasks.")
        
        print(f"Successfully aggregated {len(self.lq_paths)} image pairs.")

    def __len__(self):
        return len(self.lq_paths)

    def __getitem__(self, idx):
        lq_path = self.lq_paths[idx]
        gt_path = self.gt_paths[idx]

        lq_img = Image.open(lq_path).convert('RGB')
        gt_img = Image.open(gt_path).convert('RGB')
        
        if self.patch_size and self.patch_size > 0:

            w, h = lq_img.size
            if w < self.patch_size or h < self.patch_size:

                scale = max(self.patch_size / w, self.patch_size / h)
                new_w = max(int(w * scale), self.patch_size)
                new_h = max(int(h * scale), self.patch_size)
                
                lq_img = lq_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
                gt_img = gt_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

            w, h = lq_img.size
            if w < self.patch_size or h < self.patch_size:

                lq_img = lq_img.resize((self.patch_size, self.patch_size), Image.Resampling.LANCZOS)
                gt_img = gt_img.resize((self.patch_size, self.patch_size), Image.Resampling.LANCZOS)
            else:

                i, j, th, tw = transforms.RandomCrop.get_params(lq_img, output_size=(self.patch_size, self.patch_size))
                lq_img = F.crop(lq_img, i, j, th, tw)
                gt_img = F.crop(gt_img, i, j, th, tw)

        if self.transform:
            lq_img = self.transform(lq_img)
            gt_img = self.transform(gt_img)

        task_name = self.dataset_names[idx]
        task_id = torch.tensor(self.task_to_id[task_name], dtype=torch.long)

        if self.return_dataset_name:
            return lq_img, gt_img, task_name, task_id
        else:
            return lq_img, gt_img, task_id

def get_data_loaders(root_dir, task_names=None, batch_size=16, patch_size=128, num_workers=4, shuffle=True, return_dataset_name=False):
    transform = transforms.Compose([
        transforms.ToTensor()
    ])
    
    dataset = IRDataset(root_dir, task_names=task_names, transform=transform, patch_size=patch_size, return_dataset_name=return_dataset_name)
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, persistent_workers=True if num_workers > 0 else False)
    
    return data_loader, dataset.num_tasks, dataset.task_to_id