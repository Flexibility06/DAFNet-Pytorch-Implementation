import glob
import matplotlib.pyplot as plt
from pathlib import Path
import os
import pandas as pd
import numpy as np
import h5py
import argparse
from omegaconf import OmegaConf
import torch
import sys
import pathlib
sys.path.append('/public_bme2/bme-qihk/liaohx/PROJECTS/Multimodality_Segmentation/Models/DAFNet')
from functions.utils_code import instantiate_from_config, NormalDistribution

from torch.utils.data import DataLoader, Dataset

test_root = '/public_bme2/bme-qihk/liaohx/PROJECTS/Cine_Generated_Enhancement/Experiment_Results/CGEBackbone/h5_files/v01_02_dcm_smallscale_newpartition_20250915_finetune/20250923_finetune_last'

class CGEDataset(Dataset):
    def __init__(self, data_root: str):
        self.data_root = Path(data_root)
        self.h5_files = list(self.data_root.glob('*.h5'))
        self.h5_files.sort()
        self.norm = NormalDistribution()
            
    def __len__(self, ):
        return len(self.h5_files)
    
    def __getitem__(self, index: int):
        h5_file = self.h5_files[index]
        with h5py.File(h5_file, 'r') as f:
            data_dict = {}
            data_dict['cine'] = np.array(f['/closest_cine_image']).astype(np.float32, copy=False)  # 1, 128, 128
            data_dict['psir'] = np.array(f['/psir_image']).astype(np.float32, copy=False)  # 1, 128, 128
            data_dict['cge'] = np.array(f['/result']).astype(np.float32, copy=False)  # 1, 128, 128
            
            data_dict['sample_identifier'] = str(h5_file.stem)
            
            data_dict['cine_z_input'] = self.norm.sample(8).astype(np.float32)  # 8
            data_dict['psir_z_input'] = self.norm.sample(8).astype(np.float32)  # 8
            data_dict['cge_z_input'] = self.norm.sample(8).astype(np.float32)  # 8
        return data_dict
        
test_loader = DataLoader(CGEDataset(test_root), batch_size=12, shuffle=False, drop_last=False, num_workers=12, pin_memory=True, persistent_workers=True)

def load_model_from_config(config, ckpt, verbose=False):
    print(f"Loading model from {ckpt}")
    pl_sd = torch.load(ckpt, map_location="cpu")
    if "global_step" in pl_sd:
        print(f"Global Step: {pl_sd['global_step']}")  # pl_sd means the "pylightening state_dict"
    sd = pl_sd["state_dict"]
    model = instantiate_from_config(config.model)
    m, u = model.load_state_dict(sd, strict=False)
    if len(m) > 0 and verbose:
        print("missing keys:")
        print(m)
    if len(u) > 0 and verbose:
        print("unexpected keys:")
        print(u)

    model.cuda()
    model.eval()
    return model


def test(config, opt):
    
    model = load_model_from_config(config, f"{opt.ckpt}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    modalities = model.modalities
    
    for batch in test_loader:
        
        # data preparation
        
        identifier = batch.get('sample_identifier')
        
        x1 = batch.get(modalities[0], None).to(device)
        x2 = batch.get(modalities[1], None).to(device)
        x3 = batch.get('cge', None).to(device)
        z1_input = batch.get(f'{modalities[0]}_z_input', None).to(device)
        z2_input = batch.get(f'{modalities[1]}_z_input', None).to(device)
        z3_input = batch.get('cge_z_input', None).to(device)
        
        b = x1.shape[0]
        
        results1 = model(x1, x2, z1_input, z2_input)
        results2 = model(x1, x3, z1_input, z3_input)
        
        results_to_store = {}
        
        results_to_store.update({
            # input image
            f'{modalities[0]}_input': x1.detach().cpu().numpy(),
            f'{modalities[1]}_input': x2.detach().cpu().numpy(),
            'cge_input': x3.detach().cpu().numpy(),
            
            # input modality vector
            f'{modalities[0]}_z_input': z1_input.detach().cpu().numpy(),
            f'{modalities[1]}_z_input': z2_input.detach().cpu().numpy(),
            'cge_z_input': z3_input.detach().cpu().numpy(),
            
            # reconstruction
            f'{modalities[0]}_recon': results1[f'reconstruction_1'].detach().cpu().numpy(),
            f'{modalities[1]}_recon': results1[f'reconstruction_2'].detach().cpu().numpy(),
            'cge_recon': results2[f'reconstruction_2'].detach().cpu().numpy(),  
            
            # output segmentation
            f'{modalities[0]}_mask_pred': results1[f'segmentation_1'].detach().cpu().numpy(),
            f'{modalities[1]}_mask_pred': results1[f'segmentation_2'].detach().cpu().numpy(),
            'cge_mask_pred': results2[f'segmentation_2'].detach().cpu().numpy(),
    
        })
        
        for i in range(b):
            sample_identifier = str(identifier[i]).replace('/', '_').replace(' ', '_')
            h5_file_path = os.path.join(opt.output_dir, f'{sample_identifier}.h5')
            with h5py.File(h5_file_path, 'w') as h5_file:
                for key, value in results_to_store.items():
                    if key.startswith('kl_'):
                        pass
                    if torch.is_tensor(value):
                        value = value.detach().cpu().numpy()
                
                    if isinstance(value, np.ndarray):
                        if len(value.shape) > 0 and value.shape[0] == b:
                            v = value[i]
                            h5_file.create_dataset(key, data=v)
                        else:
                            h5_file.create_dataset(key, data=value)
                    elif isinstance(value, (int, float, np.integer, np.floating, bool)):
                        h5_file.create_dataset(key, data=value)
                    elif isinstance(value, (list, tuple)) and len(value) == b:
                        v = value[i]
                        if isinstance(v, str):
                            dt = h5py.string_dtype(encoding='utf-8')
                            h5_file.create_dataset(key, data=v, dtype=dt)
                        else:
                            h5_file.create_dataset(key, data=v)
                    else:
                        if isinstance(value, str):
                            dt = h5py.string_dtype(encoding='utf-8')
                            h5_file.create_dataset(key, data=value, dtype=dt)
                        else:
                            h5_file.create_dataset(key, data=value)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, help='path to config which constructs model')
    parser.add_argument('--ckpt', type=str, help='path to checkpoint of model')
    parser.add_argument('--output_dir', type=str, help='path to store results')
    opt = parser.parse_args()
    
    config = OmegaConf.load(f"{opt.config}")
    
    os.makedirs(opt.output_dir, exist_ok=True)
    test(config, opt)             