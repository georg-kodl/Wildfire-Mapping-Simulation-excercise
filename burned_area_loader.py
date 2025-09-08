"""
Clean data loader for satellite burned area validation dataset.
Follows Zen principles: simple, minimal, functional.
"""

import pandas as pd
import numpy as np
import rasterio
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import yaml
from dataclasses import dataclass
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class BurnedAreaConfig:
    """Configuration for burned area data loading."""
    data_path: str
    csv_file: str = "satellite_data.csv"
    products: List[str] = None
    mask_intervals: List[Tuple[int, int]] = None
    mask_one_hot: bool = False
    
    def __post_init__(self):
        if self.products is None:
            self.products = ['sentinel2']
        if self.mask_intervals is None:
            self.mask_intervals = [(0, 36), (37, 255)]  # unburned, burned

class BurnedAreaLoader:
    """
    Simple loader for satellite burned area dataset.
    Handles Sentinel-2 imagery and burn masks.
    """
    
    def __init__(self, config: Union[BurnedAreaConfig, str, Path]):
        if isinstance(config, (str, Path)):
            config = self._load_config(config)
        
        self.config = config
        self.data_path = Path(config.data_path)
        self.csv_path = self.data_path / config.csv_file
        
        # Load metadata
        self.df = self._load_metadata()
        logger.info(f"Loaded {len(self.df)} samples from {self.csv_path}")
    
    def _load_config(self, config_path: Union[str, Path]) -> BurnedAreaConfig:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return BurnedAreaConfig(**config_dict)
    
    def _load_metadata(self) -> pd.DataFrame:
        """Load and validate CSV metadata."""
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {self.csv_path}")
        
        df = pd.read_csv(self.csv_path)
        logger.info(f"CSV columns: {list(df.columns)}")
        
        return df
    
    def _find_data_folder(self, folder_name: str) -> Path:
        """Find folder across multiple dataset parts."""
        for part_dir in self.data_path.glob("Satellite_burned_area_dataset_part*"):
            folder_path = part_dir / folder_name
            if folder_path.exists():
                return folder_path
        
        raise FileNotFoundError(f"Folder {folder_name} not found in any dataset part")
    
    def _parse_date(self, date_str):
        """Parse date from DD/MM/YYYY HH:MM format to YYYY-MM-DD."""
        if pd.isna(date_str):
            return None
        
        if isinstance(date_str, str):
            # Try DD/MM/YYYY HH:MM format
            try:
                dt = datetime.strptime(date_str.split()[0], '%d/%m/%Y')
                return dt.strftime('%Y-%m-%d')
            except:
                # If that fails, assume it's already in YYYY-MM-DD format
                return date_str.split()[0]
        return str(date_str)
    
    def _find_closest_image(self, folder_path: Path, product: str, target_date: str, mode: str):
        """Find the closest available image to the target date."""
        
        # Get all available images for this product
        available_files = list(folder_path.glob(f"{product}_*.tiff"))
        if not available_files:
            available_files = list(folder_path.glob(f"{product}_*.tif"))
        
        if not available_files:
            raise FileNotFoundError(f"No {product} images found in {folder_path}")
        
        # Parse target date
        try:
            target_dt = datetime.strptime(target_date, '%Y-%m-%d')
        except:
            raise ValueError(f"Invalid target date format: {target_date}")
        
        # Find closest date
        best_file = None
        best_diff = float('inf')
        
        for file_path in available_files:
            # Extract date from filename: sentinel2_2017-06-19.tiff
            try:
                date_part = file_path.stem.split('_')[1]  # Get '2017-06-19'
                file_dt = datetime.strptime(date_part, '%Y-%m-%d')
                
                # For pre-fire, we want dates before or close to target
                # For post-fire, we want dates after or close to target
                if mode == 'pre':
                    if file_dt <= target_dt:
                        diff = (target_dt - file_dt).days
                    else:
                        diff = (file_dt - target_dt).days + 1000  # Penalty for future dates
                else:  # post
                    if file_dt >= target_dt:
                        diff = (file_dt - target_dt).days
                    else:
                        diff = (target_dt - file_dt).days + 1000  # Penalty for past dates
                
                if diff < best_diff:
                    best_diff = diff
                    best_file = file_path
                    
            except (IndexError, ValueError):
                continue
        
        if best_file is None:
            raise FileNotFoundError(f"No suitable {product} image found for {mode}-fire near {target_date}")
        
        logger.info(f"Using {best_file.name} for {mode}-fire (target: {target_date})")
        return best_file

    def get_image(self, folder_name: str, product: str = 'sentinel2', 
                  mode: str = 'post') -> np.ndarray:
        """
        Load satellite image based on closest available date to CSV target.
        
        Args:
            folder_name: Sample folder name from CSV
            product: Product type ('sentinel2' or 'sentinel1')
            mode: 'pre' or 'post' fire
        
        Returns:
            Image array (H, W, C)
        """
        folder_path = self._find_data_folder(folder_name)
        
        # Get the target date from CSV
        row = self.df[self.df['folder'] == folder_name]
        if row.empty:
            raise ValueError(f"Folder {folder_name} not found in CSV")
        
        date_col = f"{mode}_date"
        if date_col not in row.columns:
            raise ValueError(f"Column {date_col} not found in CSV")
        
        target_date_raw = row[date_col].iloc[0]
        if pd.isna(target_date_raw):
            raise ValueError(f"No {mode} date specified for {folder_name}")
        
        # Parse date to YYYY-MM-DD format
        target_date = self._parse_date(target_date_raw)
        
        # Find closest available image
        image_path = self._find_closest_image(folder_path, product, target_date, mode)
        
        # Load with rasterio
        with rasterio.open(image_path) as src:
            image = src.read()  # (C, H, W)
            image = np.transpose(image, (1, 2, 0))  # (H, W, C)
        
        return image.astype(np.float32)
    
    def get_mask(self, folder_name: str) -> np.ndarray:
        """
        Load burn mask.
        
        Args:
            folder_name: Sample folder name from CSV
        
        Returns:
            Mask array (H, W) with burn classes
        """
        folder_path = self._find_data_folder(folder_name)
        
        # Find mask file - use the folder name pattern
        mask_pattern = f"{folder_name}_mask.tiff"
        mask_path = folder_path / mask_pattern
        
        if not mask_path.exists():
            # Try alternative patterns
            alt_patterns = [
                f"{folder_name}_mask.tif",
                "*mask.tiff",
                "*mask.tif", 
                "mask.tiff",
                "mask.tif"
            ]
            
            for pattern in alt_patterns:
                matches = list(folder_path.glob(pattern))
                if matches:
                    mask_path = matches[0]
                    break
            else:
                available_files = list(folder_path.glob("*"))
                raise FileNotFoundError(
                    f"No mask found in {folder_path}. "
                    f"Available files: {[f.name for f in available_files if f.is_file()]}"
                )
        
        # Load mask
        with rasterio.open(mask_path) as src:
            mask = src.read(1)  # Single band
        
        return mask.astype(np.uint8)
    
    def get_sample(self, folder_name: str, include_pre: bool = True) -> Dict:
        """
        Get complete sample with image(s) and mask.
        
        Args:
            folder_name: Sample folder name
            include_pre: Whether to include pre-fire image
        
        Returns:
            Dictionary with 'post', optionally 'pre', and 'mask'
        """
        sample = {}
        
        # Load post-fire image
        sample['post'] = self.get_image(folder_name, mode='post')
        
        # Load pre-fire image if requested
        if include_pre:
            try:
                sample['pre'] = self.get_image(folder_name, mode='pre')
            except Exception as e:
                logger.warning(f"No pre-fire image for {folder_name}: {e}")
        
        # Load mask
        sample['mask'] = self.get_mask(folder_name)
        
        # Validate shapes
        post_shape = sample['post'].shape[:2]
        mask_shape = sample['mask'].shape
        
        if post_shape != mask_shape:
            raise ValueError(f"Shape mismatch: image {post_shape}, mask {mask_shape}")
        
        return sample
    
    def list_samples(self, fold: Optional[str] = None) -> List[str]:
        """
        List available samples, optionally filtered by fold.
        
        Args:
            fold: Cross-validation fold name (if column exists)
        
        Returns:
            List of folder names
        """
        df = self.df
        
        if fold is not None and 'fold' in df.columns:
            df = df[df['fold'] == fold]
        
        return df['folder'].tolist() if 'folder' in df.columns else []
    
    def get_data_info(self) -> Dict:
        """Get dataset information."""
        info = {
            'total_samples': len(self.df),
            'csv_columns': list(self.df.columns),
            'data_path': str(self.data_path),
        }
        
        # Add fold information if available
        if 'fold' in self.df.columns:
            info['folds'] = sorted(self.df['fold'].unique())
            info['samples_per_fold'] = self.df['fold'].value_counts().to_dict()
        
        return info

# Simple usage example
def test_loader():
    """Test the data loader with first sample."""
    
    # Create config
    config = BurnedAreaConfig(
        data_path="../Data/validation_wildfire/",
        csv_file="satellite_data.csv"
    )
    
    # Initialize loader
    loader = BurnedAreaLoader(config)
    
    # Print dataset info
    info = loader.get_data_info()
    print("Dataset info:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    # Load first sample
    samples = loader.list_samples()
    if samples:
        first_sample = samples[0]
        print(f"\nLoading sample: {first_sample}")
        
        try:
            data = loader.get_sample(first_sample)
            print(f"Post-fire image shape: {data['post'].shape}")
            if 'pre' in data:
                print(f"Pre-fire image shape: {data['pre'].shape}")
            print(f"Mask shape: {data['mask'].shape}")
            print(f"Mask values: {np.unique(data['mask'])}")
            
        except Exception as e:
            print(f"Error loading sample: {e}")

if __name__ == "__main__":
    test_loader()