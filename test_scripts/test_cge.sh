# python testscript.py  \
# --config /public_bme2/bme-qihk/liaohx/PROJECTS/Multimodality_Segmentation/Models/DAFNet/configs/dafnet_newdata_128x128_hcm_test.yaml  \
# --ckpt /public_bme2/bme-qihk/liaohx/PROJECTS/Multimodality_Segmentation/Experiment_Results/2025-10-02T13-43-27_newdata_128x128/checkpoints/epoch=007608.ckpt  \
# --output_dir /public_bme2/bme-qihk/liaohx/PROJECTS/Multimodality_Segmentation/Experiment_Results/20251008_hcm_testing

python cge_results_testscript.py  \
--config /public_bme2/bme-qihk/liaohx/PROJECTS/Multimodality_Segmentation/Models/DAFNet/configs/dafnet_newdata_128x128_dcm_test.yaml  \
--ckpt /public_bme2/bme-qihk/liaohx/PROJECTS/Multimodality_Segmentation/Experiment_Results/2025-10-02T13-43-27_newdata_128x128/checkpoints/epoch=007608.ckpt  \
--output_dir /public_bme2/bme-qihk/liaohx/PROJECTS/Multimodality_Segmentation/Experiment_Results/20251009_dcm_cge_testing_finetune
