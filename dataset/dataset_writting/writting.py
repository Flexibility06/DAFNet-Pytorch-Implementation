import sys
sys.path.append('/public_bme2/bme-qihk/liaohx/PROJECTS/Multimodality_Segmentation/Models/DAFNet')
import numpy as np
import yaml
import tqdm
from functions.utils_code import instantiate_from_config
import os


config_path = '/public_bme2/bme-qihk/liaohx/PROJECTS/Multimodality_Segmentation/Models/DAFNet/configs/dafnet_dcm_128x128.yaml'
with open(config_path, 'r') as f:
    config = yaml.safe_load(f)
    
dataloader = instantiate_from_config(config['data'])
dataloader.setup()

training_dataset = dataloader.train_dataloader().dataset
testing_dataset = dataloader.test_dataloader().dataset

print(f"The length of training dataset is {len(training_dataset)}")
print(f"The length of testing dataset is {len(testing_dataset)}")

######################## 
dataset = testing_dataset
h, w = 128, 128
########################


num_samples = len(dataset)
num_masks = 3
cine_array = np.zeros((num_samples, 1, h, w), dtype=np.float32)
psir_array = np.zeros((num_samples, 1, h, w), dtype=np.float32)
mask_array = np.zeros((num_samples, num_masks, h, w), dtype=np.float32)
sample_identifiers = []

for i in tqdm.tqdm(range(num_samples), desc="Processing samples", total=num_samples):
    sample = dataset[i]
    cine_array[i] = sample['cine']
    psir_array[i] = sample['psir']
    mask_array[i] = sample['cine_mask']
    sample_identifiers.append(sample['sample_identifier'])
    

ex_name = 'dcm_testing_group'
target_root = './processed_data'
os.makedirs(target_root, exist_ok=True)
np.save(os.path.join(target_root, f'{ex_name}_cine_array.npy'), cine_array)
np.save(os.path.join(target_root, f'{ex_name}_psir_array.npy'), psir_array)
np.save(os.path.join(target_root, f'{ex_name}_mask_array.npy'), mask_array)
np.save(os.path.join(target_root, f'{ex_name}_sample_identifiers.npy'), sample_identifiers)