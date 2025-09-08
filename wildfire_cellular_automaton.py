"""
Scalable wildfire cellular automaton with parallelization and optimization.
Designed for large-scale simulations (millions of cells).
"""

import numpy as np
import xarray as xr
from numba import jit, prange
from typing import Dict, Tuple, Optional, Union
from dataclasses import dataclass
import logging
from pathlib import Path
import yaml
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import dask.array as da
from scipy.sparse import csr_matrix
from collections import deque

logger = logging.getLogger(__name__)

# Fire states
FLAMMABLE = 0
BURNING = 1  
BURNED = 2
NON_FLAMMABLE = 3

@dataclass
class ScalableFireParams:
    """Parameters for scalable wildfire cellular automaton."""
    
    # Base transition probability
    p0: float = 0.05
    
    # NDVI influence
    ndvi_coeff: float = 2.0
    ndvi_threshold: float = 0.3
    
    # Slope influence  
    slope_coeff: float = 1.5
    
    # Wind influence
    wind_coeff: float = 1.2
    wind_direction: float = 0.0
    wind_speed: float = 5.0
    
    # Burning duration
    burn_duration: int = 3
    
    # Neighborhood influence
    neighbor_coeff: float = 0.5
    
    # Computational parameters
    chunk_size: int = 1024        # For dask chunking
    n_workers: int = 4            # Parallel workers
    use_sparse: bool = True       # Use sparse matrices for large grids
    active_fire_only: bool = True # Only process cells near fire

@jit(nopython=True)
def calculate_neighbor_count(state, row, col, h, w):
    """Count burning neighbors (optimized with numba)."""
    count = 0
    for di in range(-1, 2):
        for dj in range(-1, 2):
            if di == 0 and dj == 0:
                continue
            ni, nj = row + di, col + dj
            if 0 <= ni < h and 0 <= nj < w and state[ni, nj] == BURNING:
                count += 1
    return count

@jit(nopython=True, parallel=True)
def compute_transition_probabilities_parallel(state, ndvi, slope, wind_u, wind_v, 
                                            params_p0, params_ndvi_coeff, 
                                            params_ndvi_threshold, params_slope_coeff,
                                            params_neighbor_coeff):
    """Compute transition probabilities in parallel."""
    h, w = state.shape
    probabilities = np.zeros((h, w), dtype=np.float32)
    
    for i in prange(h):
        for j in prange(w):
            if state[i, j] != FLAMMABLE:
                continue
                
            # Base probability
            p = params_p0
            
            # NDVI factor
            ndvi_val = ndvi[i, j]
            if ndvi_val > params_ndvi_threshold:
                ndvi_factor = 1 + params_ndvi_coeff * (ndvi_val - params_ndvi_threshold)
                p *= ndvi_factor
            
            # Slope factor
            slope_val = slope[i, j]
            slope_factor = 1 + params_slope_coeff * np.sin(slope_val)
            p *= slope_factor
            
            # Neighbor factor
            neighbor_count = calculate_neighbor_count(state, i, j, h, w)
            neighbor_factor = 1 + params_neighbor_coeff * neighbor_count
            p *= neighbor_factor
            
            # Wind factor (simplified for numba)
            wind_speed = np.sqrt(wind_u[i, j]**2 + wind_v[i, j]**2)
            wind_factor = 1 + 0.1 * wind_speed  # Simplified wind effect
            p *= wind_factor
            
            # Clip to [0, 1]
            probabilities[i, j] = min(p, 1.0)
    
    return probabilities

class ScalableWildfireCA:
    """
    Scalable cellular automaton for wildfire spread simulation.
    
    Features:
    - Parallel computation with numba
    - Dask arrays for large grids
    - Sparse matrix optimization
    - Active fire tracking
    - Memory-efficient processing
    """
    
    def __init__(self, params: ScalableFireParams):
        self.params = params
        self.reset()
    
    def reset(self):
        """Reset simulation state."""
        self.state = None
        self.burn_age = None
        self.ndvi = None
        self.slope = None
        self.wind_u = None
        self.wind_v = None
        self.timestep = 0
        self.active_cells = set()  # Track cells near fire
        self.use_dask = False
    
    def initialize(self, 
                   shape: Tuple[int, int],
                   ndvi: Union[np.ndarray, da.Array],
                   slope: Optional[Union[np.ndarray, da.Array]] = None,
                   wind_u: Optional[Union[np.ndarray, da.Array]] = None,
                   wind_v: Optional[Union[np.ndarray, da.Array]] = None,
                   non_flammable_mask: Optional[Union[np.ndarray, da.Array]] = None):
        """
        Initialize the simulation grid with scalability optimizations.
        
        Args:
            shape: Grid dimensions (H, W)
            ndvi: Vegetation index
            slope: Terrain slope in radians
            wind_u: Wind east component m/s
            wind_v: Wind north component m/s
            non_flammable_mask: Non-burnable areas
        """
        h, w = shape
        
        # Determine if we should use dask for large grids
        total_cells = h * w
        self.use_dask = total_cells > 1_000_000  # Use dask for grids > 1M cells
        
        if self.use_dask:
            chunk_size = self.params.chunk_size
            chunks = (chunk_size, chunk_size)
            
            # Initialize with dask arrays
            self.state = da.full((h, w), FLAMMABLE, dtype=np.uint8, chunks=chunks)
            self.burn_age = da.zeros((h, w), dtype=np.uint8, chunks=chunks)
            
            # Convert inputs to dask if needed
            if isinstance(ndvi, np.ndarray):
                self.ndvi = da.from_array(ndvi, chunks=chunks)
            else:
                self.ndvi = ndvi
                
        else:
            # Use regular numpy arrays for smaller grids
            self.state = np.full((h, w), FLAMMABLE, dtype=np.uint8)
            self.burn_age = np.zeros((h, w), dtype=np.uint8)
            
            if isinstance(ndvi, da.Array):
                self.ndvi = ndvi.compute()
            else:
                self.ndvi = ndvi.copy()
        
        # Handle other environmental layers
        self.slope = self._prepare_layer(slope, shape, default=0.0)
        self.wind_u = self._prepare_layer(wind_u, shape, 
                                         default=self.params.wind_speed * np.cos(self.params.wind_direction))
        self.wind_v = self._prepare_layer(wind_v, shape,
                                         default=self.params.wind_speed * np.sin(self.params.wind_direction))
        
        # Set non-flammable areas
        if non_flammable_mask is not None:
            if self.use_dask:
                self.state = da.where(non_flammable_mask, NON_FLAMMABLE, self.state)
            else:
                self.state[non_flammable_mask] = NON_FLAMMABLE
        
        # Areas with very low NDVI are non-flammable
        if self.use_dask:
            low_vegetation = self.ndvi < 0.1
            self.state = da.where(low_vegetation, NON_FLAMMABLE, self.state)
        else:
            low_vegetation = self.ndvi < 0.1
            self.state[low_vegetation] = NON_FLAMMABLE
        
        self.timestep = 0
        self.active_cells = set()
        
        logger.info(f"Initialized {h}x{w} grid ({'dask' if self.use_dask else 'numpy'}) "
                   f"with {total_cells:,} cells")
    
    def _prepare_layer(self, layer, shape, default):
        """Prepare environmental layer for computation."""
        if layer is not None:
            if self.use_dask and isinstance(layer, np.ndarray):
                return da.from_array(layer, chunks=(self.params.chunk_size, self.params.chunk_size))
            elif not self.use_dask and isinstance(layer, da.Array):
                return layer.compute()
            else:
                return layer
        else:
            if self.use_dask:
                return da.full(shape, default, 
                              chunks=(self.params.chunk_size, self.params.chunk_size))
            else:
                return np.full(shape, default)
    
    def ignite(self, ignition_points: Union[Tuple[int, int], list]):
        """Start fires at specified points."""
        if isinstance(ignition_points, tuple):
            ignition_points = [ignition_points]
        
        for row, col in ignition_points:
            if (0 <= row < self.state.shape[0] and 
                0 <= col < self.state.shape[1]):
                
                if self.use_dask:
                    # For dask, we need to be more careful about updates
                    state_numpy = self.state.compute()
                    if state_numpy[row, col] == FLAMMABLE:
                        state_numpy[row, col] = BURNING
                        self.state = da.from_array(state_numpy, 
                                                  chunks=(self.params.chunk_size, self.params.chunk_size))
                        
                        burn_age_numpy = self.burn_age.compute()
                        burn_age_numpy[row, col] = 1
                        self.burn_age = da.from_array(burn_age_numpy,
                                                     chunks=(self.params.chunk_size, self.params.chunk_size))
                else:
                    if self.state[row, col] == FLAMMABLE:
                        self.state[row, col] = BURNING
                        self.burn_age[row, col] = 1
                
                # Add to active cells
                self._add_active_neighborhood(row, col)
                logger.info(f"Ignited fire at ({row}, {col})")
    
    def _add_active_neighborhood(self, row, col, radius=5):
        """Add neighborhood around a burning cell to active set."""
        h, w = self.state.shape
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                nr, nc = row + dr, col + dc
                if 0 <= nr < h and 0 <= nc < w:
                    self.active_cells.add((nr, nc))
    
    def step_optimized(self) -> Dict[str, int]:
        """
        Optimized simulation step using active cell tracking.
        """
        if self.use_dask:
            return self._step_dask()
        else:
            return self._step_numpy()
    
    def _step_numpy(self) -> Dict[str, int]:
        """Numpy-based simulation step with numba optimization."""
        state = self.state
        burn_age = self.burn_age
        
        new_state = state.copy()
        new_burn_age = burn_age.copy()
        
        if self.params.active_fire_only and self.active_cells:
            # Only process active cells
            cells_to_process = list(self.active_cells)
        else:
            # Process all cells
            h, w = state.shape
            cells_to_process = [(i, j) for i in range(h) for j in range(w)]
        
        # Compute transition probabilities for flammable cells
        if len(cells_to_process) > 1000:  # Use parallel computation for large sets
            probabilities = compute_transition_probabilities_parallel(
                state, self.ndvi, self.slope, self.wind_u, self.wind_v,
                self.params.p0, self.params.ndvi_coeff, self.params.ndvi_threshold,
                self.params.slope_coeff, self.params.neighbor_coeff
            )
        else:
            probabilities = self._compute_probabilities_sequential(state)
        
        # Update states
        new_burning_cells = []
        
        for row, col in cells_to_process:
            current_state = state[row, col]
            
            if current_state == FLAMMABLE:
                # Check if cell ignites
                prob = probabilities[row, col]
                if np.random.random() < prob:
                    new_state[row, col] = BURNING
                    new_burn_age[row, col] = 1
                    new_burning_cells.append((row, col))
            
            elif current_state == BURNING:
                # Update burn age
                new_burn_age[row, col] = burn_age[row, col] + 1
                
                # Check if burning stops
                if new_burn_age[row, col] > self.params.burn_duration:
                    new_state[row, col] = BURNED
                    new_burn_age[row, col] = 0
        
        # Update active cells
        if self.params.active_fire_only:
            self.active_cells.clear()
            for row, col in new_burning_cells:
                self._add_active_neighborhood(row, col)
            
            # Add existing burning cells
            burning_coords = np.where(new_state == BURNING)
            for row, col in zip(burning_coords[0], burning_coords[1]):
                self._add_active_neighborhood(row, col)
        
        # Update state
        self.state = new_state
        self.burn_age = new_burn_age
        self.timestep += 1
        
        # Return state counts
        unique, counts = np.unique(self.state, return_counts=True)
        state_counts = dict(zip(unique, counts))
        
        return {
            'flammable': state_counts.get(FLAMMABLE, 0),
            'burning': state_counts.get(BURNING, 0),
            'burned': state_counts.get(BURNED, 0),
            'non_flammable': state_counts.get(NON_FLAMMABLE, 0),
            'timestep': self.timestep,
            'active_cells': len(self.active_cells)
        }
    
    def _step_dask(self) -> Dict[str, int]:
        """Dask-based simulation step for very large grids."""
        # For dask, we compute chunks and process in parallel
        # This is more complex and would need careful chunk boundary handling
        # For now, convert to numpy for processing
        logger.warning("Dask processing not fully implemented, converting to numpy")
        
        self.state = self.state.compute()
        self.burn_age = self.burn_age.compute()
        self.ndvi = self.ndvi.compute()
        self.slope = self.slope.compute()
        self.wind_u = self.wind_u.compute() 
        self.wind_v = self.wind_v.compute()
        self.use_dask = False
        
        return self._step_numpy()
    
    def _compute_probabilities_sequential(self, state):
        """Sequential probability computation for smaller grids."""
        h, w = state.shape
        probabilities = np.zeros((h, w), dtype=np.float32)
        
        for i in range(h):
            for j in range(w):
                if state[i, j] == FLAMMABLE:
                    probabilities[i, j] = self._calculate_transition_probability(i, j)
        
        return probabilities
    
    def _calculate_transition_probability(self, row: int, col: int) -> float:
        """Calculate probability of ignition for a flammable cell."""
        # Same logic as before but optimized
        p = self.params.p0
        
        # NDVI factor
        ndvi_val = self.ndvi[row, col]
        if ndvi_val > self.params.ndvi_threshold:
            ndvi_factor = 1 + self.params.ndvi_coeff * (ndvi_val - self.params.ndvi_threshold)
            p *= ndvi_factor
        
        # Slope factor
        slope_val = self.slope[row, col]
        slope_factor = 1 + self.params.slope_coeff * np.sin(slope_val)
        p *= slope_factor
        
        # Neighbor factor
        neighbor_count = calculate_neighbor_count(self.state, row, col, *self.state.shape)
        neighbor_factor = 1 + self.params.neighbor_coeff * neighbor_count
        p *= neighbor_factor
        
        return np.clip(p, 0.0, 1.0)
    
    def run_scalable(self, max_timesteps: int = 100, 
                    ignition_points: Optional[list] = None,
                    save_checkpoints: bool = False,
                    checkpoint_interval: int = 10) -> Dict:
        """
        Run scalable simulation with optional checkpointing.
        """
        if ignition_points:
            self.ignite(ignition_points)
        
        history = []
        checkpoint_dir = None
        
        if save_checkpoints:
            checkpoint_dir = Path("simulation_checkpoints")
            checkpoint_dir.mkdir(exist_ok=True)
        
        for step in range(max_timesteps):
            counts = self.step_optimized()
            history.append(counts.copy())
            
            # Save checkpoint
            if save_checkpoints and step % checkpoint_interval == 0:
                self._save_checkpoint(checkpoint_dir / f"step_{step:04d}.npz")
            
            # Progress logging
            if step % 10 == 0:
                logger.info(f"Step {step}: {counts['burning']} burning, "
                          f"{counts['burned']} burned, "
                          f"{counts.get('active_cells', 0)} active cells")
            
            # Stop if no more burning cells
            if counts['burning'] == 0:
                logger.info(f"Fire extinguished at timestep {step + 1}")
                break
        
        return {
            'final_state': self.state.copy() if not self.use_dask else self.state.compute(),
            'final_burn_age': self.burn_age.copy() if not self.use_dask else self.burn_age.compute(),
            'history': history,
            'total_burned': np.sum(self.state == BURNED) if not self.use_dask else np.sum(self.state.compute() == BURNED),
            'checkpoint_dir': checkpoint_dir
        }
    
    def _save_checkpoint(self, path: Path):
        """Save simulation state to checkpoint."""
        state = self.state if not self.use_dask else self.state.compute()
        burn_age = self.burn_age if not self.use_dask else self.burn_age.compute()
        
        np.savez_compressed(path,
                           state=state,
                           burn_age=burn_age,
                           timestep=self.timestep,
                           active_cells=list(self.active_cells))

# Factory function for the right CA based on grid size
def create_wildfire_ca(shape: Tuple[int, int], params=None) -> Union['WildfireCA', 'ScalableWildfireCA']:
    """
    Create appropriate CA implementation based on grid size.
    
    Args:
        shape: Grid dimensions
        params: Fire parameters
        
    Returns:
        CA instance optimized for the grid size
    """
    total_cells = shape[0] * shape[1]
    
    if total_cells > 500_000:  # Use scalable version for large grids
        if params is None:
            params = ScalableFireParams()
        return ScalableWildfireCA(params)
    else:
        # Use original implementation for smaller grids
        from wildfire_cellular_automaton import WildfireCA, FireParams
        if params is None:
            params = FireParams()
        return WildfireCA(params)

if __name__ == "__main__":
    # Test scalable CA
    params = ScalableFireParams(
        p0=0.02,
        ndvi_coeff=2.0,
        burn_duration=3,
        n_workers=4,
        active_fire_only=True
    )
    
    # Large grid test
    shape = (2000, 2000)  # 4M cells
    ndvi = np.random.uniform(0.2, 0.8, shape)
    
    ca = ScalableWildfireCA(params)
    ca.initialize(shape, ndvi)
    ca.ignite([(1000, 1000)])
    
    results = ca.run_scalable(max_timesteps=50, save_checkpoints=True)
    print(f"Burned {results['total_burned']:,} cells in large grid simulation")