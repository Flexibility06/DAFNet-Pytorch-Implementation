# AGENTS.md

## Cursor Cloud specific instructions

### Project Overview

DAFNet (Domain Adaptation/Fusion Network) is a PyTorch Lightning-based deep learning model for multimodal cardiac MRI segmentation. It segments the left ventricle (LV), myocardium (MYO), and right ventricle (RV) from different MRI modalities (CINE, PSIR/LGE, T1 native).

### Key Dependencies

- **Python 3.12**, **PyTorch** (CPU-only in cloud), **PyTorch Lightning 1.9.5**, **torchmetrics 0.11.4**
- See update script for pip install command covering all required packages.
- `setuptools>=70.0,<82` is required for PL 1.9.5 compatibility with Python 3.12.

### Running the Application

- **Training entry point**: `python3 main.py --base configs/<config>.yaml -t True`
- **Config files**: Located in `configs/`. Two model variants:
  - `daf_net.dafnet.DAFNetLightning` — requires dual modalities (e.g., `dafnet_newdata_128x128.yaml`)
  - `daf_net.dafnet_single_modality_supporting.DAFNetLightning` — supports single or dual modalities
- **Dummy training test** (no dataset needed):
  ```
  python3 -c "
  import torch, pytorch_lightning as pl
  from pytorch_lightning import Trainer
  from omegaconf import OmegaConf
  from functions.utils_code import instantiate_from_config
  from torch.utils.data import DataLoader, Dataset
  config = OmegaConf.load('configs/dafnet_newdata_128x128.yaml')
  model = instantiate_from_config(config.model)
  class D(Dataset):
      def __init__(s): s.d=[{'cine':torch.randn(1,128,128),'psir':torch.randn(1,128,128),'cine_mask':torch.randn(2,128,128),'psir_mask':torch.randn(2,128,128),'cine_z_input':torch.randn(8),'psir_z_input':torch.randn(8)} for _ in range(10)]
      def __len__(s): return len(s.d)
      def __getitem__(s,i): return s.d[i]
  class DM(pl.LightningDataModule):
      def train_dataloader(s): return DataLoader(D(),batch_size=2)
      def val_dataloader(s): return DataLoader(D(),batch_size=2)
  Trainer(max_epochs=1,accelerator='cpu',logger=False,enable_checkpointing=False,fast_dev_run=True).fit(model,DM())
  "
  ```

### Important Caveats

- **No dataset ships with the repo.** The HDF5 cardiac MRI datasets referenced in configs point to external paths (e.g., `/public_bme2/...`). Use dummy data for pipeline testing.
- **`main.py` uses `TestTubeLogger`** which is not available in PL 1.9.5+. Running `main.py` directly will fail at logger instantiation. For training tests, use the Trainer API directly as shown above.
- **No GPU in cloud environment.** Use `accelerator='cpu'` for all training/testing. Real training requires GPU.
- **No `requirements.txt`** exists in the repo. Dependencies are inferred from imports.
- **No lint or automated test suite** is defined in the repo. Verification is done by running model instantiation + forward pass + dummy training.
