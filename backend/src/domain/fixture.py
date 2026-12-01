"""Generate the deterministic synthetic observation batch."""
import numpy as np


def observation(i, rng):
    fraction = rng.beta(1.6, 1.8)
    base = np.array([27, 38, 51, 62, 41])
    contrast = np.array([40, 27, 17, -26, 28])
    values = base + fraction * contrast + rng.normal(0, 0.55, 5)
    return {f"nir_{freq}": values[j] for j, freq in enumerate((940, 1050, 1200, 1450, 1650))}


def sample_rows():
    rng = np.random.default_rng(556)
    rows = []
    for i in range(180):
        measurements = observation(i, rng)
        values = {key: value.item() if isinstance(value, np.generic) else value for key, value in measurements.items()}
        rows.append({"id": f"fiber-c-{i + 1:03d}", **values})
    return rows
