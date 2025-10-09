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
from functions.utils_code import instantiate_from_config


def load_model_from_config(config, ckpt, verbose=False):
    print(f"Loading model from {ckpt}")
    pl_sd = torch.load(ckpt, map_location="cpu")
    if "global_step" in pl_sd:
        print(f"Global Step: {pl_sd['global_step']}")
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
    
    data = instantiate_from_config(config.data)
    data.prepare_data()
    data.setup(stage='test')
    
    test_loader = data.test_dataloader()
    
    modalities = model.modalities
    
    for batch in test_loader:
        
        # data preparation
        
        identifier = batch.get('sample_identifier')
        
        x1 = batch.get(modalities[0], None).to(device)
        x2 = batch.get(modalities[1], None).to(device)
        mask1 = batch.get(modalities[0] + '_mask')  # B, num_class, H, W
        mask1 = model.add_residual(mask1)  # B, num_class+1, H, W
        mask2 = batch.get(modalities[1] + '_mask') if len(modalities) > 1 else None
        mask2 = model.add_residual(mask2) if mask2 is not None else None
        
        z1_input = batch.get(f'{modalities[0]}_z_input', None).to(device)
        z2_input = batch.get(f'{modalities[1]}_z_input', None).to(device)
        
        b = x1.shape[0]
        
        results = model(x1, x2, z1_input, z2_input)
        results.update({
            f'{modalities[0]}_input': x1.detach().cpu().numpy(),
            f'{modalities[1]}_input': x2.detach().cpu().numpy(),
            f'{modalities[0]}_mask': mask1.detach().cpu().numpy(),
        })
        
        for i in range(b):
            sample_identifier = str(identifier[i]).replace('/', '_').replace(' ', '_')
            h5_file_path = os.path.join(opt.output_dir, f'{sample_identifier}.h5')
            with h5py.File(h5_file_path, 'w') as h5_file:
                for key, value in results.items():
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
                    