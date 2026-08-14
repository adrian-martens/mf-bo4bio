import numpy as np

from mfbo4bio.utils import sampling


def test_factorial_mid_uses_three_levels_per_continuous_dim():
    mbr_level = 7
    feeding_max = 50.0
    constraints = {
        "feeding_max": feeding_max,
        "feeding_dims": ["feeding1", "feeding2", "feeding3"],
        "mtp_feed_mode": "none",
    }
    dimensions_dict = {
        "temperature": ("continuous", (30.0, 40.0)),
        "ph": ("continuous", (6.0, 8.0)),
        "feeding1": ("continuous", (0, feeding_max)),
        "feeding2": ("continuous", (0, feeding_max)),
        "feeding3": ("continuous", (0, feeding_max)),
        "fidelity": ("discrete", [0, mbr_level, 10]),
        "clone": ("discrete", [3]),
    }

    samples = sampling(
        method="factorial",
        dimensions_dict=dimensions_dict,
        num_samples=40,
        constraints=constraints,
        fidelity_distribution={0: 0, mbr_level: 1, 10: 0},
        seed=0,
    )

    assert samples.shape == (40, 7)
    assert np.allclose(np.unique(samples[:, 0]), [30.0, 35.0, 40.0])
    assert np.allclose(np.unique(samples[:, 1]), [6.0, 7.0, 8.0])
    assert len(np.unique(samples[:, 3])) > 2
