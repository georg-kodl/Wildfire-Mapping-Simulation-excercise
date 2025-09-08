#### Burned Area model and validation

Built a validation pipeline for wildfire burned area detection using Sentinel-2 satellite imagery and ground truth masks.
The Dataset

Source: Zenodo burned area dataset (73 fire events)
Structure: Each event folder contains 2-6 Sentinel-2 images + 1 mask
Ground Truth: Mask values [0, 64, 192, 255] where 255 = burned areas

The Process

Load: Parse CSV metadata, organize files by event folder
Match: Link each mask to temporally appropriate S2 image using fire dates
Analyse: Compute spectral indices (NBR, NBR2, BAI, BAIS2)
Validate: Apply Otsu thresholding, calculate performance metrics
