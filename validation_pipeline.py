"""
Complete validation pipeline for wildfire CA model.
Tests calibrated parameters across multiple samples and metrics.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
from typing import Dict, List, Tuple
import seaborn as sns
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from scipy.spatial.distance import directed_hausdorff

from burned_area_loader import BurnedAreaLoader, BurnedAreaConfig
from spectral_indices import SpectralIndices
from wildfire_cellular_automaton import WildfireCA, FireParams, BURNED
from scipy import ndimage

class WildfireValidator:
    """Complete validation system for wildfire CA model."""
    
    def __init__(self, loader: BurnedAreaLoader, downsample_factor: int = 10):
        self.loader = loader
        self.downsample_factor = downsample_factor
        self.results = []
        
        # Optimized parameters from calibration
        self.best_params = FireParams(
            p0=0.0641,
            ndvi_coeff=2.5905,
            ndvi_threshold=0.4486,
            burn_duration=5,
            neighbor_coeff=1.5939,
            slope_coeff=1.9023,
            wind_coeff=0.9318
        )
    
    def _find_ignition_points(self, burned_mask: np.ndarray, max_points: int = 3) -> List[Tuple[int, int]]:
        """Find ignition points from burned area perimeter."""
        if np.sum(burned_mask) == 0:
            return []
        
        # Get fire perimeter
        eroded = ndimage.binary_erosion(burned_mask)
        perimeter = burned_mask & ~eroded
        
        perimeter_coords = np.where(perimeter)
        if len(perimeter_coords[0]) == 0:
            # Fallback to burned area center
            burned_coords = np.where(burned_mask)
            if len(burned_coords[0]) > 0:
                center_idx = len(burned_coords[0]) // 2
                return [(burned_coords[0][center_idx], burned_coords[1][center_idx])]
            return []
        
        # Sample ignition points
        n_points = min(max_points, len(perimeter_coords[0]))
        if n_points == 1:
            idx = len(perimeter_coords[0]) // 2
            return [(perimeter_coords[0][idx], perimeter_coords[1][idx])]
        
        indices = np.linspace(0, len(perimeter_coords[0])-1, n_points, dtype=int)
        return [(perimeter_coords[0][i], perimeter_coords[1][i]) for i in indices]
    
    def _calculate_metrics(self, simulated: np.ndarray, true: np.ndarray) -> Dict[str, float]:
        """Calculate comprehensive metrics."""
        # Binary classification metrics
        sim_flat = simulated.flatten()
        true_flat = true.flatten()
        
        precision = precision_score(true_flat, sim_flat, zero_division=0)
        recall = recall_score(true_flat, sim_flat, zero_division=0)
        f1 = f1_score(true_flat, sim_flat, zero_division=0)
        
        # Intersection over Union (IoU)
        intersection = np.sum(simulated & true)
        union = np.sum(simulated | true)
        iou = intersection / union if union > 0 else 0
        
        # Hausdorff distance (spatial similarity)
        try:
            sim_coords = np.column_stack(np.where(simulated))
            true_coords = np.column_stack(np.where(true))
            
            if len(sim_coords) > 0 and len(true_coords) > 0:
                hausdorff_dist = max(
                    directed_hausdorff(sim_coords, true_coords)[0],
                    directed_hausdorff(true_coords, sim_coords)[0]
                )
            else:
                hausdorff_dist = np.inf
        except:
            hausdorff_dist = np.inf
        
        # Area metrics
        true_area = np.sum(true)
        sim_area = np.sum(simulated)
        area_ratio = sim_area / true_area if true_area > 0 else np.inf
        
        return {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'iou': iou,
            'hausdorff_distance': hausdorff_dist,
            'area_ratio': area_ratio,
            'true_area': true_area,
            'simulated_area': sim_area
        }
    
    def validate_sample(self, sample_name: str) -> Dict:
        """Validate CA on a single sample."""
        print(f"Validating: {sample_name}")
        
        try:
            # Load sample
            sample = self.loader.get_sample(sample_name, include_pre=True)
            if 'pre' not in sample:
                return {'error': 'No pre-fire image'}
            
            # Calculate NDVI
            ndvi = SpectralIndices.ndvi(sample['pre'])
            true_mask = sample['mask']
            
            # Downsample
            s = self.downsample_factor
            ndvi_small = ndvi[::s, ::s]
            true_mask_small = true_mask[::s, ::s]
            
            # Binary burned mask (any severity > 0)
            true_burned = (true_mask_small > 0).astype(np.uint8)
            
            # Find ignition points
            ignition_points = self._find_ignition_points(true_burned)
            if len(ignition_points) == 0:
                return {'error': 'No ignition points found'}
            
            # Run CA simulation
            ca = WildfireCA(self.best_params)
            ca.initialize(ndvi_small.shape, ndvi_small)
            results = ca.run(max_timesteps=50, ignition_points=ignition_points)
            
            # Get simulated burned area
            simulated_burned = (results['final_state'] == BURNED).astype(np.uint8)
            
            # Calculate metrics
            metrics = self._calculate_metrics(simulated_burned, true_burned)
            
            # Add sample info
            metrics.update({
                'sample_name': sample_name,
                'shape': ndvi_small.shape,
                'ignition_points': len(ignition_points),
                'simulation_timesteps': len(results['history']),
                'error': None
            })
            
            return metrics
            
        except Exception as e:
            return {'sample_name': sample_name, 'error': str(e)}
    
    def validate_multiple_samples(self, sample_names: List[str]) -> pd.DataFrame:
        """Validate CA on multiple samples."""
        print(f"Validating {len(sample_names)} samples...")
        
        results = []
        for i, sample_name in enumerate(sample_names):
            print(f"Progress: {i+1}/{len(sample_names)}")
            result = self.validate_sample(sample_name)
            results.append(result)
        
        # Convert to DataFrame
        df = pd.DataFrame(results)
        
        # Filter out errors
        valid_results = df[df['error'].isna()]
        error_results = df[df['error'].notna()]
        
        print(f"\nValidation Summary:")
        print(f"  Successful: {len(valid_results)}")
        print(f"  Errors: {len(error_results)}")
        
        if len(valid_results) > 0:
            print(f"\nMetrics Summary:")
            print(f"  F1 Score: {valid_results['f1_score'].mean():.3f} ± {valid_results['f1_score'].std():.3f}")
            print(f"  Precision: {valid_results['precision'].mean():.3f} ± {valid_results['precision'].std():.3f}")
            print(f"  Recall: {valid_results['recall'].mean():.3f} ± {valid_results['recall'].std():.3f}")
            print(f"  IoU: {valid_results['iou'].mean():.3f} ± {valid_results['iou'].std():.3f}")
        
        self.results = valid_results
        return df
    
    def create_validation_report(self, save_path: str = "validation_report.png"):
        """Create comprehensive validation report with visualizations."""
        if len(self.results) == 0:
            print("No validation results available")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # F1 Score distribution
        axes[0,0].hist(self.results['f1_score'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0,0].set_xlabel('F1 Score')
        axes[0,0].set_ylabel('Frequency')
        axes[0,0].set_title('F1 Score Distribution')
        axes[0,0].axvline(self.results['f1_score'].mean(), color='red', linestyle='--', 
                         label=f'Mean: {self.results["f1_score"].mean():.3f}')
        axes[0,0].legend()
        
        # Precision vs Recall
        axes[0,1].scatter(self.results['recall'], self.results['precision'], alpha=0.6)
        axes[0,1].set_xlabel('Recall')
        axes[0,1].set_ylabel('Precision')
        axes[0,1].set_title('Precision vs Recall')
        axes[0,1].plot([0, 1], [0, 1], 'k--', alpha=0.5)
        
        # IoU distribution
        axes[0,2].hist(self.results['iou'], bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
        axes[0,2].set_xlabel('IoU (Intersection over Union)')
        axes[0,2].set_ylabel('Frequency')
        axes[0,2].set_title('IoU Distribution')
        axes[0,2].axvline(self.results['iou'].mean(), color='red', linestyle='--',
                         label=f'Mean: {self.results["iou"].mean():.3f}')
        axes[0,2].legend()
        
        # Area ratio analysis
        area_ratios_clipped = np.clip(self.results['area_ratio'], 0, 5)  # Clip for visualization
        axes[1,0].hist(area_ratios_clipped, bins=20, alpha=0.7, color='orange', edgecolor='black')
        axes[1,0].set_xlabel('Area Ratio (Simulated/True)')
        axes[1,0].set_ylabel('Frequency')
        axes[1,0].set_title('Area Ratio Distribution')
        axes[1,0].axvline(1.0, color='black', linestyle='-', label='Perfect match')
        axes[1,0].axvline(area_ratios_clipped.mean(), color='red', linestyle='--',
                         label=f'Mean: {area_ratios_clipped.mean():.2f}')
        axes[1,0].legend()
        
        # Hausdorff distance
        hausdorff_finite = self.results['hausdorff_distance'][np.isfinite(self.results['hausdorff_distance'])]
        if len(hausdorff_finite) > 0:
            axes[1,1].hist(hausdorff_finite, bins=20, alpha=0.7, color='purple', edgecolor='black')
            axes[1,1].set_xlabel('Hausdorff Distance')
            axes[1,1].set_ylabel('Frequency')
            axes[1,1].set_title('Hausdorff Distance Distribution')
            axes[1,1].axvline(hausdorff_finite.mean(), color='red', linestyle='--',
                             label=f'Mean: {hausdorff_finite.mean():.2f}')
            axes[1,1].legend()
        else:
            axes[1,1].text(0.5, 0.5, 'No finite Hausdorff distances', 
                          transform=axes[1,1].transAxes, ha='center', va='center')
        
        # Metrics correlation heatmap
        metric_cols = ['f1_score', 'precision', 'recall', 'iou', 'area_ratio']
        correlation_matrix = self.results[metric_cols].corr()
        
        im = axes[1,2].imshow(correlation_matrix, cmap='coolwarm', vmin=-1, vmax=1)
        axes[1,2].set_xticks(range(len(metric_cols)))
        axes[1,2].set_yticks(range(len(metric_cols)))
        axes[1,2].set_xticklabels(metric_cols, rotation=45)
        axes[1,2].set_yticklabels(metric_cols)
        axes[1,2].set_title('Metrics Correlation')
        
        # Add correlation values
        for i in range(len(metric_cols)):
            for j in range(len(metric_cols)):
                axes[1,2].text(j, i, f'{correlation_matrix.iloc[i, j]:.2f}',
                              ha='center', va='center')
        
        plt.colorbar(im, ax=axes[1,2])
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print summary statistics
        print("\n" + "="*60)
        print("VALIDATION REPORT SUMMARY")
        print("="*60)
        print(f"Samples validated: {len(self.results)}")
        print(f"Mean F1 Score: {self.results['f1_score'].mean():.3f} ± {self.results['f1_score'].std():.3f}")
        print(f"Mean Precision: {self.results['precision'].mean():.3f} ± {self.results['precision'].std():.3f}")
        print(f"Mean Recall: {self.results['recall'].mean():.3f} ± {self.results['recall'].std():.3f}")
        print(f"Mean IoU: {self.results['iou'].mean():.3f} ± {self.results['iou'].std():.3f}")
        print(f"Mean Area Ratio: {self.results['area_ratio'].mean():.2f} ± {self.results['area_ratio'].std():.2f}")
        
        # Best and worst performing samples
        best_sample = self.results.loc[self.results['f1_score'].idxmax()]
        worst_sample = self.results.loc[self.results['f1_score'].idxmin()]
        
        print(f"\nBest performing sample:")
        print(f"  {best_sample['sample_name']} (F1: {best_sample['f1_score']:.3f})")
        print(f"Worst performing sample:")
        print(f"  {worst_sample['sample_name']} (F1: {worst_sample['f1_score']:.3f})")

def run_full_validation():
    """Run complete validation pipeline."""
    
    # Load data
    config = BurnedAreaConfig(data_path="../Data/validation_wildfire/")
    loader = BurnedAreaLoader(config)
    
    # Get test samples (different from calibration)
    all_samples = loader.list_samples()
    
    # Use samples from folds not used in calibration
    test_samples = []
    for fold in ['grey', 'lime', 'magenta', 'purple']:  # Different from calibration folds
        fold_samples = loader.list_samples(fold=fold)
        test_samples.extend(fold_samples[:3])  # 3 samples per fold
    
    print(f"Testing on {len(test_samples)} samples from validation folds")
    
    # Run validation
    validator = WildfireValidator(loader, downsample_factor=12)  # Slightly more aggressive downsampling
    
    # Validate all test samples
    results_df = validator.validate_multiple_samples(test_samples)
    
    # Create report
    validator.create_validation_report("wildfire_ca_validation_report.png")
    
    # Save detailed results
    results_df.to_csv("wildfire_ca_validation_results.csv", index=False)
    
    return validator, results_df

if __name__ == "__main__":
    validator, results = run_full_validation()