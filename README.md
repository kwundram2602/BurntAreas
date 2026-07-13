# Burnt Area Segmentation

## General usage

1. Install uv    e.g. in PowerShell:
``` powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex" ```
2. ```git clone https://github.com/kwundram2602/BurntAreas.git ```
3. ```cd path/to/BurntAreas ```
4. ``` uv sync ```
5. Get a Kaggle API Key : https://www.kaggle.com/settings/api
6. Use this command under Windows for Saving (Kaggle will recommend the command for Linux): ``` New-Item -ItemType Directory -Force "$env:USERPROFILE\.kaggle" | Out-Null
Set-Content -Path "$env:USERPROFILE\.kaggle\access_token" -Value 'KGAT_dein_neuer_token' -Encoding ascii -NoNewline ```

6. Download the data: ``` uv run scripts/download_data.py ```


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