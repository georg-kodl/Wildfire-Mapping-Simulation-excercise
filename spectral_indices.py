"""
Spectral indices calculation for wildfire analysis.
Supports NDVI, NBR, BAI for Sentinel-2 data.
"""

import numpy as np
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)

class SpectralIndices:
    """
    Calculate spectral indices from Sentinel-2 imagery.
    
    Sentinel-2 band mapping (0-indexed):
    0: B1 - Coastal aerosol (443nm)
    1: B2 - Blue (490nm) 
    2: B3 - Green (560nm)
    3: B4 - Red (665nm)
    4: B5 - Vegetation Red Edge (705nm)
    5: B6 - Vegetation Red Edge (740nm)
    6: B7 - Vegetation Red Edge (783nm)
    7: B8 - NIR (842nm)
    8: B8A - Vegetation Red Edge (865nm)
    9: B9 - Water vapour (945nm)
    10: B10 - SWIR - Cirrus (1375nm)
    11: B11 - SWIR (1610nm)
    12: B12 - SWIR (2190nm)
    """
    
    @staticmethod
    def ndvi(image: np.ndarray) -> np.ndarray:
        """
        Normalized Difference Vegetation Index.
        NDVI = (NIR - Red) / (NIR + Red)
        
        Args:
            image: Sentinel-2 image (H, W, C) with 13 bands
            
        Returns:
            NDVI array (H, W)
        """
        red = image[:, :, 3].astype(np.float32)    # B4
        nir = image[:, :, 7].astype(np.float32)    # B8
        
        # Avoid division by zero
        denominator = nir + red
        ndvi = np.where(denominator != 0, 
                       (nir - red) / denominator, 
                       0)
        
        return ndvi
    
    @staticmethod
    def nbr(image: np.ndarray) -> np.ndarray:
        """
        Normalized Burn Ratio.
        NBR = (NIR - SWIR2) / (NIR + SWIR2)
        
        Args:
            image: Sentinel-2 image (H, W, C) with 13 bands
            
        Returns:
            NBR array (H, W)
        """
        nir = image[:, :, 7].astype(np.float32)     # B8
        swir2 = image[:, :, 12].astype(np.float32)  # B12
        
        # Avoid division by zero
        denominator = nir + swir2
        nbr = np.where(denominator != 0,
                      (nir - swir2) / denominator,
                      0)
        
        return nbr
    
    @staticmethod
    def bai(image: np.ndarray) -> np.ndarray:
        """
        Burned Area Index.
        BAI = 1 / ((0.1 - Red)^2 + (0.06 - NIR)^2)
        
        Args:
            image: Sentinel-2 image (H, W, C) with 13 bands
            
        Returns:
            BAI array (H, W)
        """
        red = image[:, :, 3].astype(np.float32)    # B4
        nir = image[:, :, 7].astype(np.float32)    # B8
        
        # BAI calculation
        red_term = (0.1 - red) ** 2
        nir_term = (0.06 - nir) ** 2
        denominator = red_term + nir_term
        
        # Avoid division by zero
        bai = np.where(denominator != 0,
                      1.0 / denominator,
                      0)
        
        return bai
    
    @staticmethod
    def calculate_all(image: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Calculate all spectral indices.
        
        Args:
            image: Sentinel-2 image (H, W, C) with 13 bands
            
        Returns:
            Dictionary with index names and arrays
        """
        return {
            'ndvi': SpectralIndices.ndvi(image),
            'nbr': SpectralIndices.nbr(image),
            'bai': SpectralIndices.bai(image)
        }

def analyze_sample_indices(loader, sample_name: str):
    """
    Analyze spectral indices for a sample and compare pre/post fire.
    
    Args:
        loader: BurnedAreaLoader instance
        sample_name: Sample folder name
    """
    print(f"Analyzing spectral indices for: {sample_name}")
    print("=" * 60)
    
    # Load sample
    sample = loader.get_sample(sample_name, include_pre=True)
    
    if 'pre' not in sample:
        print("No pre-fire image available")
        return
    
    pre_img = sample['pre']
    post_img = sample['post']
    mask = sample['mask']
    
    # Calculate indices
    pre_indices = SpectralIndices.calculate_all(pre_img)
    post_indices = SpectralIndices.calculate_all(post_img)
    
    # Analyze by burn severity
    burn_classes = {
        0: "Unburned",
        64: "Low severity", 
        192: "Medium severity",
        255: "High severity"
    }
    
    print("\nSpectral Index Analysis by Burn Severity:")
    print("-" * 60)
    
    for class_val, class_name in burn_classes.items():
        if not np.any(mask == class_val):
            continue
            
        mask_pixels = mask == class_val
        pixel_count = np.sum(mask_pixels)
        
        print(f"\n{class_name} ({class_val}) - {pixel_count} pixels:")
        
        for index_name in ['ndvi', 'nbr', 'bai']:
            pre_vals = pre_indices[index_name][mask_pixels]
            post_vals = post_indices[index_name][mask_pixels]
            
            # Calculate statistics
            pre_mean = np.mean(pre_vals)
            post_mean = np.mean(post_vals)
            change = post_mean - pre_mean
            
            print(f"  {index_name.upper()}:")
            print(f"    Pre:  {pre_mean:.3f} ± {np.std(pre_vals):.3f}")
            print(f"    Post: {post_mean:.3f} ± {np.std(post_vals):.3f}")
            print(f"    Δ:    {change:+.3f}")
    
    # Calculate dNBR (differenced NBR) - key for burn severity
    dnbr = pre_indices['nbr'] - post_indices['nbr']
    
    print(f"\ndNBR (Differenced NBR) Analysis:")
    print("-" * 40)
    
    for class_val, class_name in burn_classes.items():
        if not np.any(mask == class_val):
            continue
            
        mask_pixels = mask == class_val
        dnbr_vals = dnbr[mask_pixels]
        
        print(f"{class_name}: {np.mean(dnbr_vals):.3f} ± {np.std(dnbr_vals):.3f}")
    
    return {
        'pre_indices': pre_indices,
        'post_indices': post_indices,
        'dnbr': dnbr,
        'mask': mask
    }

# Test with your sample
if __name__ == "__main__":
    from burned_area_loader import BurnedAreaLoader, BurnedAreaConfig
    
    config = BurnedAreaConfig(
        data_path="../Data/validation_wildfire/"
    )
    
    loader = BurnedAreaLoader(config)
    sample_name = "EMSR214_05LELAVANDOU_02GRADING_MAP_v1_vector"
    
    results = analyze_sample_indices(loader, sample_name)