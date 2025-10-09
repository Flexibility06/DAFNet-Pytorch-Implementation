import os
import numpy as np
import torch
import torch.utils.data as Data
from torch.utils.data import DataLoader
from typing import Dict, Optional
import pytorch_lightning as pl
from sklearn.model_selection import train_test_split
from functions.utils_code import NormalDistribution
from .utils import AffineAugmentation, normalize_array


norm = NormalDistribution()


class PreprocessedNPYDataset(Data.Dataset):
    def __init__(self, cine, psir, cine_mask, sample_identifiers, 
                 modality_vec_dim, num_masks, augmentation_mode):

        self.cine = cine
        self.psir = psir
        self.cine_mask = cine_mask
        self.sample_identifiers = sample_identifiers
        self.modality_vec_dim = modality_vec_dim
        self.num_masks = num_masks
        self.augmentation_mode = augmentation_mode
        self.T = AffineAugmentation(mode=augmentation_mode, bbox_using=False)
        
    def __len__(self):
        return len(self.cine)
    
    def _mask_channel2class(self, mask):
        # mask: [num_masks, H, W]
        # mask_class: [H, W]
        # channel0: lv, channel1: myo, channel2: rv
        if isinstance(mask, torch.Tensor):
            mask_class = torch.argmax(mask, dim=0)
        else:
            mask_class = torch.from_numpy(mask).float()
            mask_class = mask_class.argmax(dim=0)
            
        mask_class = mask_class.numpy()
        return mask_class
    
    def _mask_class2channel(self, mask_class):
        mask = np.zeros((self.num_masks, mask_class.shape[-2], mask_class.shape[-1]), dtype=np.float32)
        
        for i in range(self.num_masks):
            mask[i] = (mask_class == i).astype(np.float32)
            
        return mask
    
    def __getitem__(self, idx):
        sample_identifier = str(self.sample_identifiers[idx])
        
        cine = self.cine[idx].copy()  # [1, H, W]
        cine = normalize_array(cine, mode='minmax_zero2one')
        psir = self.psir[idx].copy()
        psir = normalize_array(psir, mode='minmax_zero2one')  # [1, H, W]
        
        t_images = np.stack([cine, psir], axis=0).squeeze(1)  # [2, 1, H, W] -> [2, H, W]
        
        mask = self.cine_mask[idx].copy()  # [num_masks, H, W]

        z1_input = norm.sample(self.modality_vec_dim)
        z2_input = norm.sample(self.modality_vec_dim)
        
        t_images, t_masks = self.T(t_images, mask=mask)
        cine = normalize_array(t_images[0], mode='minmax_zero2one')[None, :, :]
        psir = normalize_array(t_images[1], mode='minmax_zero2one')[None, :, :]
        
        return {
            'sample_identifier': sample_identifier,
            'cine': cine.astype(np.float32, copy=False),
            'psir': psir.astype(np.float32, copy=False),
            'cine_mask': t_masks[:self.num_masks].astype(np.float32, copy=False),
            'cine_z_input': z1_input.astype(np.float32, copy=False),
            'psir_z_input': z2_input.astype(np.float32, copy=False),
        }


class DataModule(pl.LightningDataModule):
    def __init__(self,
                 data_root,
                 batch_size=32,
                 num_workers=4,
                 modality_vec_dim=8,
                 test_size=0.2,
                 val_size=0.1,
                 random_seed=42,
                 num_masks=2,
                 use_mmap=True,
                 train=None,
                 validation=None,
                 test=None):
        super().__init__()
        self.data_root = data_root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.modality_vec_dim = modality_vec_dim
        self.test_size = test_size
        self.val_size = val_size
        self.random_seed = random_seed
        self.use_mmap = use_mmap
        self.num_masks = num_masks
        
        self.dataset_configs = {}
        if train is not None:
            self.dataset_configs['train'] = train
        if validation is not None:
            self.dataset_configs['validation'] = validation
        if test is not None:
            self.dataset_configs['test'] = test
            
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        
        mmap_mode = 'r' if use_mmap else None
        
        print(f"{'='*60}")
        print(f"load preprocessed data (mmap={use_mmap})...")
        
        hcm_cine = np.load(
            os.path.join(data_root, 'hcm_testing_group_cine_array.npy'),
            mmap_mode=mmap_mode
        )
        hcm_psir = np.load(
            os.path.join(data_root, 'hcm_testing_group_psir_array.npy'),
            mmap_mode=mmap_mode
        )
        hcm_mask = np.load(
            os.path.join(data_root, 'hcm_testing_group_mask_array.npy'),
            mmap_mode=mmap_mode
        )
        hcm_identifiers = np.load(
            os.path.join(data_root, 'hcm_testing_group_sample_identifiers.npy'),
            allow_pickle=True
        )
        
        dcm_cine = np.load(
            os.path.join(data_root, 'dcm_testing_group_cine_array.npy'),
            mmap_mode=mmap_mode
        )
        dcm_psir = np.load(
            os.path.join(data_root, 'dcm_testing_group_psir_array.npy'),
            mmap_mode=mmap_mode
        )
        dcm_mask = np.load(
            os.path.join(data_root, 'dcm_testing_group_mask_array.npy'),
            mmap_mode=mmap_mode
        )
        dcm_identifiers = np.load(
            os.path.join(data_root, 'dcm_testing_group_sample_identifiers.npy'),
            allow_pickle=True
        )
        
        # combine hcm and dcm data
        self.total_cine = np.concatenate([hcm_cine, dcm_cine], axis=0)
        self.total_psir = np.concatenate([hcm_psir, dcm_psir], axis=0)
        self.total_mask = np.concatenate([hcm_mask, dcm_mask], axis=0)
        self.total_identifiers = np.concatenate([hcm_identifiers, dcm_identifiers], axis=0)
        
        print(f"  total data: {self.total_cine.shape}")
        
        # split data into training, validation and testing
        total_indices = np.arange(len(self.total_cine))
        train_val_indices, test_indices = train_test_split(
            total_indices, 
            test_size=test_size, 
            random_state=random_seed
        )
        train_indices, val_indices = train_test_split(
            train_val_indices, 
            test_size=val_size, 
            random_state=random_seed
        )
        
        self.train_indices = train_indices
        self.val_indices = val_indices
        self.test_indices = test_indices
        
        print(f"  Training set: {len(train_indices)} samples")
        print(f"  Validation set: {len(val_indices)} samples")
        print(f"  Testing set: {len(test_indices)} samples")
        print(f"{'='*60}\n")
    
    def setup(self, stage: Optional[str] = None):
        if stage == 'fit' or stage is None:
            if self.dataset_configs.get('train') is not None or stage is None:
                self.train_dataset = self._build_dataset(
                    self.train_indices, 
                    augmentation_mode='hvflip_affine'  # 训练集使用数据增强
                )
                
            if self.dataset_configs.get('validation') is not None or stage is None:
                self.val_dataset = self._build_dataset(
                    self.val_indices,
                    augmentation_mode=None
                )
        
        if stage == 'test' or stage is None:
            if self.dataset_configs.get('test') is not None or stage is None:
                self.test_dataset = self._build_dataset(
                    self.test_indices,
                    augmentation_mode=None
                )
        
    def _build_dataset(self, indices, augmentation_mode=None):

        cine_subset = self.total_cine[indices]
        psir_subset = self.total_psir[indices]
        mask_subset = self.total_mask[indices]
        identifiers_subset = self.total_identifiers[indices]
        
        dataset = PreprocessedNPYDataset(
            cine=cine_subset,
            psir=psir_subset,
            cine_mask=mask_subset,
            sample_identifiers=identifiers_subset,
            modality_vec_dim=self.modality_vec_dim,
            num_masks=self.num_masks,
            augmentation_mode=augmentation_mode
        )
        
        return dataset

    def _build_loader(self, dataset, is_train=False, **kwargs4loader):

        if dataset is None:
            return None
        
        default_kwargs = {
            'batch_size': self.batch_size,
            'shuffle': is_train,
            'num_workers': self.num_workers,
            'pin_memory': True,
            'persistent_workers': True if self.num_workers > 0 else False,
            'prefetch_factor': 2 if self.num_workers > 0 else None,
            'drop_last': is_train
        }
        
        default_kwargs.update(kwargs4loader)
        
        loader = DataLoader(dataset, **default_kwargs)
        return loader
    
    def train_dataloader(self):
        if self.train_dataset is None:
            return None
        
        train_params = self.dataset_configs.get('train', {}).get('params', {})
        return self._build_loader(self.train_dataset, is_train=True, **train_params)
    
    def val_dataloader(self):
        if self.val_dataset is None:
            return None
        
        val_params = self.dataset_configs.get('validation', {}).get('params', {})
        return self._build_loader(self.val_dataset, is_train=False, **val_params)
    
    def test_dataloader(self):
        if self.test_dataset is None:
            return None
        
        test_params = self.dataset_configs.get('test', {}).get('params', {})
        return self._build_loader(self.test_dataset, is_train=False, **test_params)