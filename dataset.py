import os
import re
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF


class MultiModalFusionDataset(Dataset):
    """Load registered pairs and apply the same transformation to all channels."""

    def __init__(self, ir_dir, vi_dir, dataset_type='MSRS', patch_size=256, is_train=True):
        super(MultiModalFusionDataset, self).__init__()
        self.ir_dir = ir_dir
        self.vi_dir = vi_dir
        self.dataset_type = dataset_type.upper()
        self.patch_size = patch_size
        self.is_train = is_train

        self.ir_paths = []
        self.vi_paths = []

        self._build_dataset_paths()

    def _build_dataset_paths(self):
        ir_filenames = sorted(os.listdir(self.ir_dir))
        for fn in ir_filenames:
            if not fn.endswith(('.png', '.jpg', '.tif', '.bmp')):
                continue
            ir_path = os.path.join(self.ir_dir, fn)
            vi_path = None

            if self.dataset_type in ['M3FD', 'MSRS']:
                vi_path = os.path.join(self.vi_dir, fn)
            elif self.dataset_type == 'TNO':
                match = re.search(r'IR(\d+)\.tif', fn, re.IGNORECASE)
                if match:
                    idx = match.group(1)
                    vi_path = os.path.join(self.vi_dir, f"VIS{idx}.tif")

            if vi_path and os.path.exists(vi_path):
                self.ir_paths.append(ir_path)
                self.vi_paths.append(vi_path)

        if len(self.ir_paths) == 0:
            raise ValueError(f"Dataset loading failed: No paired images found.")

    def _apply_shared_transforms(self, image_list):
        """Use random crops and flips in training and reflection padding for evaluation."""
        pad_params = (0, 0, 0, 0)

        if self.is_train:

            w, h = image_list[0].size
            if w < self.patch_size or h < self.patch_size:
                pad_w = max(0, self.patch_size - w)
                pad_h = max(0, self.patch_size - h)
                image_list = [TF.pad(img, (0, 0, pad_w, pad_h), padding_mode='reflect') for img in image_list]
                w, h = image_list[0].size

            i = torch.randint(0, h - self.patch_size + 1, (1,)).item() if h > self.patch_size else 0
            j = torch.randint(0, w - self.patch_size + 1, (1,)).item() if w > self.patch_size else 0
            image_list = [TF.crop(img, i, j, self.patch_size, self.patch_size) for img in image_list]

            if torch.rand(1).item() > 0.5:
                image_list = [TF.hflip(img) for img in image_list]
            if torch.rand(1).item() > 0.5:
                image_list = [TF.vflip(img) for img in image_list]

        else:

            w, h = image_list[0].size
            multiple = 8
            pad_w = (multiple - w % multiple) % multiple
            pad_h = (multiple - h % multiple) % multiple

            if pad_w != 0 or pad_h != 0:
                pad_left = pad_w // 2
                pad_right = pad_w - pad_left
                pad_top = pad_h // 2
                pad_bottom = pad_h - pad_top
                pad_params = (pad_left, pad_top, pad_right, pad_bottom)
                image_list = [TF.pad(img, pad_params, padding_mode='reflect') for img in image_list]

        return image_list, pad_params

    def __getitem__(self, idx):
        ir_img = Image.open(self.ir_paths[idx]).convert('RGB')
        vi_img = Image.open(self.vi_paths[idx]).convert('RGB')

        ir_ycbcr = ir_img.convert('YCbCr')
        vi_ycbcr = vi_img.convert('YCbCr')

        ir_y, _, _ = ir_ycbcr.split()
        vi_y, vi_cb, vi_cr = vi_ycbcr.split()

        is_color = self.dataset_type in ['M3FD', 'MSRS']

        images_to_transform = [ir_y, vi_y]
        if is_color:
            images_to_transform.extend([vi_cb, vi_cr])

        transformed_images, pad_params = self._apply_shared_transforms(images_to_transform)

        output_dict = {
            'ir': TF.to_tensor(transformed_images[0]),
            'vi': TF.to_tensor(transformed_images[1]),
            'filename': os.path.basename(self.ir_paths[idx]),
            'is_color': is_color,
            'pad_params': pad_params
        }

        if is_color:
            output_dict['cb'] = TF.to_tensor(transformed_images[2])
            output_dict['cr'] = TF.to_tensor(transformed_images[3])
        else:
            output_dict['cb'] = torch.empty(0)
            output_dict['cr'] = torch.empty(0)

        return output_dict

    def __len__(self):
        return len(self.ir_paths)
