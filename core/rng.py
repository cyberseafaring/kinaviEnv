"""Random number generation utilities for waterway_env.

Provides deterministic random number generation with proper seed management
to ensure reproducibility across runs.
"""

import numpy as np


class RNGManager:
    """Manages random number generation for reproducibility.

    Uses numpy's Generator API for better statistical properties and
    provides seed derivation for different components.
    """

    def __init__(self, seed: int | None = None):
        """Initialize RNG manager.

        Args:
            seed: Base seed. If None, uses a random seed.
        """
        if seed is None:
            # Generate a random seed for non-reproducible runs
            seed = np.random.default_rng().integers(0, 2**31)
        self._base_seed = seed
        self._rng = np.random.default_rng(seed)

        # Component seeds (derived from base)
        self._seed_counter = 0

    @property
    def base_seed(self) -> int:
        """Get the base seed used to initialize this manager."""
        return self._base_seed

    @property
    def rng(self) -> np.random.Generator:
        """Get the primary random generator."""
        return self._rng

    def reset(self, seed: int | None = None) -> int:
        """Reset the RNG with a new seed.

        Args:
            seed: New seed. If None, keeps the current base seed.

        Returns:
            The seed that was used.
        """
        if seed is not None:
            self._base_seed = seed
        self._rng = np.random.default_rng(self._base_seed)
        self._seed_counter = 0
        return self._base_seed

    def derive_seed(self, component_name: str) -> int:
        """Derive a deterministic seed for a named component.

        This allows different components (e.g., AIS sampling, ego initialization)
        to have their own independent random streams while maintaining overall
        reproducibility.

        Args:
            component_name: Name of the component (for documentation)

        Returns:
            A derived seed.
        """
        # Use a sequence seed spawning approach
        self._seed_counter += 1
        child_seed = self._rng.integers(0, 2**31)
        return int(child_seed)

    def spawn_generator(self, component_name: str) -> np.random.Generator:
        """Spawn an independent random generator for a component.

        Args:
            component_name: Name of the component.

        Returns:
            A new numpy Generator with a derived seed.
        """
        derived_seed = self.derive_seed(component_name)
        return np.random.default_rng(derived_seed)

    # ==========================================================================
    # Convenience random sampling methods
    # ==========================================================================

    def random(self) -> float:
        """Generate a random float in [0, 1)."""
        return float(self._rng.random())

    def uniform(self, low: float, high: float) -> float:
        """Generate a random float in [low, high)."""
        return float(self._rng.uniform(low, high))

    def integers(self, low: int, high: int) -> int:
        """Generate a random integer in [low, high)."""
        return int(self._rng.integers(low, high))

    def normal(self, mean: float = 0.0, std: float = 1.0) -> float:
        """Generate a random float from normal distribution."""
        return float(self._rng.normal(mean, std))

    def choice(self, options: list, size: int | None = None):
        """Choose random element(s) from options."""
        return self._rng.choice(options, size=size)

    def shuffle(self, array: np.ndarray) -> None:
        """Shuffle array in-place."""
        self._rng.shuffle(array)

    def permutation(self, n: int) -> np.ndarray:
        """Generate a random permutation of [0, n)."""
        return self._rng.permutation(n)


# Global default RNG for convenience
_default_rng: RNGManager | None = None


def get_default_rng() -> RNGManager:
    """Get the default global RNG manager."""
    global _default_rng
    if _default_rng is None:
        _default_rng = RNGManager()
    return _default_rng


def set_global_seed(seed: int) -> RNGManager:
    """Set the global random seed for all waterway_env operations.

    Args:
        seed: The seed to use.

    Returns:
        The global RNG manager.
    """
    global _default_rng
    _default_rng = RNGManager(seed)

    # Also set numpy's legacy random state for compatibility
    np.random.seed(seed)

    return _default_rng


def derive_seeds(base_seed: int, n_seeds: int) -> list:
    """Derive multiple independent seeds from a base seed.

    Useful for running multiple parallel environments with different seeds.

    Args:
        base_seed: The base seed.
        n_seeds: Number of seeds to derive.

    Returns:
        List of derived seeds.
    """
    rng = np.random.default_rng(base_seed)
    return [int(rng.integers(0, 2**31)) for _ in range(n_seeds)]


def get_seeding_tuple(seed: int | None = None) -> tuple[int, np.random.Generator]:
    """Get a seed and generator tuple for Gymnasium compatibility.

    Args:
        seed: Optional seed. If None, generates a random seed.

    Returns:
        Tuple of (seed, generator).
    """
    if seed is None:
        seed = np.random.default_rng().integers(0, 2**31)
    seed = int(seed)
    generator = np.random.default_rng(seed)
    return seed, generator
