# Burnt Area Segmentation

## General usage

1. Install uv
2. ```git clone 
## Data 

https://www.kaggle.com/datasets/bingolo/wildfire-burned-area-segmentation-dataset

"It contains 517 multispectral satellite image–mask pairs for wildfire burned area segmentation, designed for reproducible deep learning experiments."

- Number of samples: 517 image–mask pairs
- Image format: .tif / .tiff (multispectral)
- Number of bands: 12
- Task: Binary semantic segmentation (burned area vs background)

```text
dataset/
├── images/
│   ├── XXXX.tif
│   ├── YYYY.tif
│   └── ...
└── masks/
    ├── XXXX.tif
    ├── YYYY.tif
    └── ...
```
✅ Pairing rule: each image file has the exact matching mask file with the same filename:

images/XXXX.tif ↔ masks/XXXX.tif

## Model And Implementation

This experiment uses a TorchGeo UNet.
Some utilities are defined in the seperate "embedTorch" repo:
https://github.com/kwundram2602/embedTorch