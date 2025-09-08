"""
Parameter calibration for wildfire CA using Optuna.
Optimizes F1-score against validation data.
"""

import optuna
import numpy as np
from typing import Dict, Tuple
import logging
from burned_area_loader import BurnedAreaLoader, BurnedAreaConfig
from spectral_indices import SpectralIndices
from wildfire_cellular_automaton import WildfireCA, FireParams, BURNED
from scipy import ndimage

logger = logging.getLogger(__name__)

class WildfireCalibrator:
    """Calibrate wildfire CA parameters using Optuna."""
    
    def __init__(self, 
                 loader: BurnedAreaLoader,
                 sample_names: list,
                 downsample_factor: int = 10):
        """
        Initialize calibrator.
        
        Args:
            loader: Data loader
            sample_names: List of samples for calibration
            downsample_factor: Downsample images by this factor for speed
        """
        self.loader = loader
        self.sample_names = sample_names
        self.downsample_factor = downsample_factor
        
        # Preload and process data
        self.validation_data = []
        self._prepare_validation_data()
    
    def _prepare_validation_data(self):
        """Preload and preprocess validation samples."""
        print(f"Preparing {len(self.sample_names)} validation samples...")
        
        for sample_name in self.sample_names:
            try:
                sample = self.loader.get_sample(sample_name, include_pre=True)
                if 'pre' not in sample:
                    continue
                
                # Calculate NDVI
                ndvi = SpectralIndices.ndvi(sample['pre'])
                true_mask = sample['mask']
                
                # Downsample
                s = self.downsample_factor
                ndvi_small = ndvi[::s, ::s]
                true_mask_small = true_mask[::s, ::s]
                
                # Binary burned mask
                true_burned = (true_mask_small > 0).astype(np.uint8)
                
                # Find ignition points from fire perimeter
                ignition_points = self._find_ignition_points(true_burned)
                
                if len(ignition_points) == 0:
                    continue
                
                self.validation_data.append({
                    'name': sample_name,
                    'ndvi': ndvi_small,
                    'true_burned': true_burned,
                    'ignition_points': ignition_points,
                    'burned_fraction': np.sum(true_burned) / true_burned.size
                })
                
                print(f"  {sample_name}: {ndvi_small.shape}, "
                      f"{len(ignition_points)} ignitions, "
                      f"{np.sum(true_burned)/true_burned.size*100:.1f}% burned")
                
            except Exception as e:
                print(f"  Skipping {sample_name}: {e}")
        
        print(f"Prepared {len(self.validation_data)} samples for calibration")
    
    def _find_ignition_points(self, burned_mask: np.ndarray, max_points: int = 3) -> list:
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
    
    def _calculate_f1_score(self, simulated: np.ndarray, true: np.ndarray) -> float:
        """Calculate F1 score between simulated and true burned areas."""
        true_pos = np.sum(simulated & true)
        false_pos = np.sum(simulated & ~true)
        false_neg = np.sum(~simulated & true)
        
        precision = true_pos / (true_pos + false_pos) if (true_pos + false_pos) > 0 else 0
        recall = true_pos / (true_pos + false_neg) if (true_pos + false_neg) > 0 else 0
        
        if precision + recall == 0:
            return 0.0
        
        return 2 * precision * recall / (precision + recall)
    
    def objective(self, trial: optuna.Trial) -> float:
        """
        Optuna objective function to maximize F1 score.
        
        Args:
            trial: Optuna trial object
            
        Returns:
            Mean F1 score across validation samples
        """
        # Sample parameters
        params = FireParams(
            p0=trial.suggest_float('p0', 0.001, 0.1, log=True),
            ndvi_coeff=trial.suggest_float('ndvi_coeff', 0.1, 5.0),
            ndvi_threshold=trial.suggest_float('ndvi_threshold', 0.1, 0.6),
            burn_duration=trial.suggest_int('burn_duration', 1, 5),
            neighbor_coeff=trial.suggest_float('neighbor_coeff', 0.1, 2.0),
            slope_coeff=trial.suggest_float('slope_coeff', 0.5, 3.0),
            wind_coeff=trial.suggest_float('wind_coeff', 0.5, 2.0)
        )
        
        f1_scores = []
        
        for data in self.validation_data:
            try:
                # Initialize CA
                ca = WildfireCA(params)
                ca.initialize(data['ndvi'].shape, data['ndvi'])
                
                # Run simulation
                results = ca.run(
                    max_timesteps=50,
                    ignition_points=data['ignition_points']
                )
                
                # Get simulated burned area
                simulated_burned = (results['final_state'] == BURNED).astype(np.uint8)
                
                # Calculate F1 score
                f1 = self._calculate_f1_score(simulated_burned, data['true_burned'])
                f1_scores.append(f1)
                
                # Early stopping if simulation burns too much or too little
                sim_fraction = np.sum(simulated_burned) / simulated_burned.size
                true_fraction = data['burned_fraction']
                
                # Penalize if simulation is way off
                if sim_fraction > true_fraction * 10 or sim_fraction < true_fraction * 0.1:
                    f1_scores.append(0.0)  # Heavy penalty
                
            except Exception as e:
                # Handle simulation failures
                f1_scores.append(0.0)
        
        # Return mean F1 score
        mean_f1 = np.mean(f1_scores) if f1_scores else 0.0
        
        # Log progress occasionally
        if trial.number % 10 == 0:
            print(f"Trial {trial.number}: F1 = {mean_f1:.3f}, params = {params}")
        
        return mean_f1
    
    def calibrate(self, 
                  n_trials: int = 100,
                  study_name: str = "wildfire_ca_calibration") -> Dict:
        """
        Run parameter calibration.
        
        Args:
            n_trials: Number of optimization trials
            study_name: Name for the study
            
        Returns:
            Best parameters and results
        """
        print(f"Starting calibration with {n_trials} trials...")
        
        # Create study
        study = optuna.create_study(
            direction='maximize',
            study_name=study_name,
            sampler=optuna.samplers.TPESampler(seed=42)
        )
        
        # Run optimization
        study.optimize(self.objective, n_trials=n_trials)
        
        # Get best parameters
        best_params = FireParams(**study.best_params)
        best_f1 = study.best_value
        
        print(f"\nCalibration complete!")
        print(f"Best F1 score: {best_f1:.3f}")
        print(f"Best parameters:")
        for key, value in study.best_params.items():
            print(f"  {key}: {value:.4f}")
        
        return {
            'best_params': best_params,
            'best_f1': best_f1,
            'study': study,
            'all_trials': study.trials
        }

def run_calibration():
    """Run parameter calibration on validation data."""
    
    # Load data
    config = BurnedAreaConfig(data_path="../Data/validation_wildfire/")
    loader = BurnedAreaLoader(config)
    
    # Get samples for calibration (use a subset for speed)
    all_samples = loader.list_samples()
    
    # Use first few samples from different folds for diversity
    calibration_samples = []
    for fold in ['pink', 'coral', 'cyan']:
        fold_samples = loader.list_samples(fold=fold)
        if fold_samples:
            calibration_samples.extend(fold_samples[:2])  # 2 samples per fold
    
    print(f"Using {len(calibration_samples)} samples for calibration:")
    for sample in calibration_samples:
        print(f"  - {sample}")
    
    # Initialize calibrator
    calibrator = WildfireCalibrator(
        loader=loader,
        sample_names=calibration_samples,
        downsample_factor=15  # More aggressive downsampling for speed
    )
    
    # Run calibration
    results = calibrator.calibrate(n_trials=50)
    
    return results

if __name__ == "__main__":
    calibration_results = run_calibration()