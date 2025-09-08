"""
Cellular Automaton for wildfire simulation.
4-state model: flammable, burning, burned, non-flammable.
"""

import numpy as np
import xarray as xr
from typing import Dict, Tuple, Optional, Union
from dataclasses import dataclass
import logging
from pathlib import Path
import yaml

logger = logging.getLogger(__name__)

# Fire states
FLAMMABLE = 0
BURNING = 1  
BURNED = 2
NON_FLAMMABLE = 3

@dataclass
class FireParams:
    """Parameters for wildfire cellular automaton."""
    
    # Base transition probability
    p0: float = 0.1
    
    # NDVI influence (vegetation density)
    ndvi_coeff: float = 2.0
    ndvi_threshold: float = 0.3
    
    # Slope influence  
    slope_coeff: float = 1.5
    
    # Wind influence
    wind_coeff: float = 1.2
    wind_direction: float = 0.0  # radians, 0 = east
    wind_speed: float = 5.0      # m/s
    
    # Burning duration
    burn_duration: int = 3       # timesteps
    
    # Neighborhood influence
    neighbor_coeff: float = 0.5
    
    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> 'FireParams':
        """Load parameters from YAML file."""
        with open(path, 'r') as f:
            config = yaml.safe_load(f)
        return cls(**config)

class WildfireCA:
    """
    Cellular Automaton for wildfire spread simulation.
    
    Implements 4-state model with environmental factors:
    - Vegetation (NDVI)
    - Topography (slope) 
    - Weather (wind)
    - Neighborhood burning
    """
    
    def __init__(self, params: FireParams):
        self.params = params
        self.reset()
    
    def reset(self):
        """Reset simulation state."""
        self.state = None
        self.burn_age = None  # How long each cell has been burning
        self.ndvi = None
        self.slope = None
        self.wind_u = None  # Wind components
        self.wind_v = None
        self.timestep = 0
    
    def initialize(self, 
                   shape: Tuple[int, int],
                   ndvi: np.ndarray,
                   slope: Optional[np.ndarray] = None,
                   wind_u: Optional[np.ndarray] = None,
                   wind_v: Optional[np.ndarray] = None,
                   non_flammable_mask: Optional[np.ndarray] = None):
        """
        Initialize the simulation grid.
        
        Args:
            shape: Grid dimensions (H, W)
            ndvi: Vegetation index (H, W)
            slope: Terrain slope in radians (H, W)
            wind_u: Wind east component m/s (H, W) 
            wind_v: Wind north component m/s (H, W)
            non_flammable_mask: Non-burnable areas like water (H, W)
        """
        h, w = shape
        
        # Initialize state grid
        self.state = np.full((h, w), FLAMMABLE, dtype=np.uint8)
        self.burn_age = np.zeros((h, w), dtype=np.uint8)
        
        # Store environmental layers
        self.ndvi = ndvi.copy()
        self.slope = slope if slope is not None else np.zeros((h, w))
        
        # Wind (default to uniform if not provided)
        if wind_u is not None and wind_v is not None:
            self.wind_u = wind_u.copy()
            self.wind_v = wind_v.copy()
        else:
            # Uniform wind from parameters
            speed = self.params.wind_speed
            direction = self.params.wind_direction
            self.wind_u = np.full((h, w), speed * np.cos(direction))
            self.wind_v = np.full((h, w), speed * np.sin(direction))
        
        # Set non-flammable areas
        if non_flammable_mask is not None:
            self.state[non_flammable_mask] = NON_FLAMMABLE
        
        # Areas with very low NDVI are non-flammable (bare soil, water)
        low_vegetation = self.ndvi < 0.1
        self.state[low_vegetation] = NON_FLAMMABLE
        
        self.timestep = 0
        logger.info(f"Initialized {h}x{w} grid with {np.sum(self.state == FLAMMABLE)} flammable cells")
    
    def ignite(self, ignition_points: Union[Tuple[int, int], list]):
        """
        Start fires at specified points.
        
        Args:
            ignition_points: (row, col) or list of (row, col) tuples
        """
        if isinstance(ignition_points, tuple):
            ignition_points = [ignition_points]
        
        for row, col in ignition_points:
            if (0 <= row < self.state.shape[0] and 
                0 <= col < self.state.shape[1] and
                self.state[row, col] == FLAMMABLE):
                
                self.state[row, col] = BURNING
                self.burn_age[row, col] = 1
                logger.info(f"Ignited fire at ({row}, {col})")
    
    def _calculate_transition_probability(self, row: int, col: int) -> float:
        """
        Calculate probability of ignition for a flammable cell.
        
        Based on:
        - Base probability p0
        - Vegetation density (NDVI)
        - Slope (fire spreads faster uphill)  
        - Wind direction and speed
        - Number of burning neighbors
        """
        if self.state[row, col] != FLAMMABLE:
            return 0.0
        
        # Base probability
        p = self.params.p0
        
        # Vegetation factor - more vegetation = higher probability
        ndvi_val = self.ndvi[row, col]
        if ndvi_val > self.params.ndvi_threshold:
            ndvi_factor = 1 + self.params.ndvi_coeff * (ndvi_val - self.params.ndvi_threshold)
            p *= ndvi_factor
        
        # Slope factor - fire spreads faster uphill
        slope_val = self.slope[row, col]
        slope_factor = 1 + self.params.slope_coeff * np.sin(slope_val)
        p *= slope_factor
        
        # Wind factor - directional influence
        wind_factor = self._calculate_wind_factor(row, col)
        p *= wind_factor
        
        # Neighbor factor - more burning neighbors = higher probability
        neighbor_factor = self._calculate_neighbor_factor(row, col)
        p *= neighbor_factor
        
        # Ensure probability stays in [0, 1]
        return np.clip(p, 0.0, 1.0)
    
    def _calculate_wind_factor(self, row: int, col: int) -> float:
        """Calculate wind influence on fire spread."""
        # Get wind at this location
        wind_u = self.wind_u[row, col]  
        wind_v = self.wind_v[row, col]
        wind_speed = np.sqrt(wind_u**2 + wind_v**2)
        
        if wind_speed == 0:
            return 1.0
        
        # Wind direction (radians)
        wind_dir = np.arctan2(wind_v, wind_u)
        
        # Calculate influence from burning neighbors in wind direction
        h, w = self.state.shape
        wind_factor = 1.0
        
        # Check 8-connected neighbors
        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:
                if di == 0 and dj == 0:
                    continue
                
                ni, nj = row + di, col + dj
                if 0 <= ni < h and 0 <= nj < w and self.state[ni, nj] == BURNING:
                    # Direction from neighbor to current cell
                    neighbor_dir = np.arctan2(-di, dj)  # Note: -di because row increases downward
                    
                    # Angle difference with wind
                    angle_diff = abs(wind_dir - neighbor_dir)
                    angle_diff = min(angle_diff, 2*np.pi - angle_diff)  # Use smaller angle
                    
                    # Wind boost if neighbor is upwind
                    if angle_diff < np.pi/2:  # Within 90 degrees
                        boost = self.params.wind_coeff * (1 - angle_diff/(np.pi/2)) * (wind_speed/10.0)
                        wind_factor += boost
        
        return wind_factor
    
    def _calculate_neighbor_factor(self, row: int, col: int) -> float:
        """Calculate influence of burning neighbors."""
        h, w = self.state.shape
        burning_neighbors = 0
        
        # Count burning neighbors (8-connected)
        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:
                if di == 0 and dj == 0:
                    continue
                
                ni, nj = row + di, col + dj
                if 0 <= ni < h and 0 <= nj < w and self.state[ni, nj] == BURNING:
                    burning_neighbors += 1
        
        # More neighbors = higher probability
        factor = 1 + self.params.neighbor_coeff * burning_neighbors
        return factor
    
    def step(self) -> Dict[str, int]:
        """
        Advance simulation by one timestep.
        
        Returns:
            Dictionary with counts of each state
        """
        new_state = self.state.copy()
        new_burn_age = self.burn_age.copy()
        
        h, w = self.state.shape
        
        # Process each cell
        for row in range(h):
            for col in range(w):
                current_state = self.state[row, col]
                
                if current_state == FLAMMABLE:
                    # Check if cell ignites
                    prob = self._calculate_transition_probability(row, col)
                    if np.random.random() < prob:
                        new_state[row, col] = BURNING
                        new_burn_age[row, col] = 1
                
                elif current_state == BURNING:
                    # Update burn age
                    new_burn_age[row, col] = self.burn_age[row, col] + 1
                    
                    # Check if burning stops
                    if new_burn_age[row, col] > self.params.burn_duration:
                        new_state[row, col] = BURNED
                        new_burn_age[row, col] = 0
        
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
            'timestep': self.timestep
        }
    
    def run(self, max_timesteps: int = 100, ignition_points: Optional[list] = None) -> Dict:
        """
        Run complete simulation.
        
        Args:
            max_timesteps: Maximum simulation steps
            ignition_points: List of (row, col) ignition points
            
        Returns:
            Simulation results and final state
        """
        if ignition_points:
            self.ignite(ignition_points)
        
        # Track simulation
        history = []
        
        for step in range(max_timesteps):
            counts = self.step()
            history.append(counts.copy())
            
            # Stop if no more burning cells
            if counts['burning'] == 0:
                logger.info(f"Fire extinguished at timestep {step + 1}")
                break
        
        return {
            'final_state': self.state.copy(),
            'final_burn_age': self.burn_age.copy(),
            'history': history,
            'total_burned': np.sum(self.state == BURNED),
            'total_flammable': np.sum(self.state == FLAMMABLE) + np.sum(self.state == BURNED)
        }

# Example configuration
def create_default_config():
    """Create default parameter configuration."""
    return FireParams(
        p0=0.05,
        ndvi_coeff=2.0,
        ndvi_threshold=0.3,
        slope_coeff=1.5,
        wind_coeff=1.2,
        wind_direction=0.0,
        wind_speed=5.0,
        burn_duration=3,
        neighbor_coeff=0.5
    )

if __name__ == "__main__":
    # Simple test
    params = create_default_config()
    ca = WildfireCA(params)
    
    # Create test grid
    shape = (50, 50)
    ndvi = np.random.uniform(0.2, 0.8, shape)
    
    ca.initialize(shape, ndvi)
    ca.ignite([(25, 25)])  # Center ignition
    
    results = ca.run(max_timesteps=20)
    print(f"Burned {results['total_burned']} cells")