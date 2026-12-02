"""Recover nonnegative component spectra and per-bale contribution weights."""
import numpy as np
from sklearn.decomposition import NMF

from src.domain.numeric import matrix, number


BANDS = ["nir_940", "nir_1050", "nir_1200", "nir_1450", "nir_1650"]


def evaluate(rows, params):
    spectra = matrix(rows, BANDS) / 100.0
    if np.linalg.norm(spectra) < 1e-12:
        raise ValueError("At least one reference spectrum must have positive reflectance.")
    factor = NMF(n_components=params.components, init="nndsvda", max_iter=1600, tol=1e-4, random_state=14)
    contribution = factor.fit_transform(spectra)
    # Signed per-band reconstruction residual (observed minus reconstructed).
    residual_vectors = spectra - contribution @ factor.components_
    residual = np.linalg.norm(residual_vectors, axis=1)
    basis_norms = factor.components_.sum(axis=1)
    scaled_weights = contribution * basis_norms
    relative_weights = scaled_weights / np.maximum(scaled_weights.sum(axis=1, keepdims=True), 1e-12)
    records = []
    cutoff = max(0.02, float(np.quantile(residual, 0.95)))
    for row, diff_vector, diff, weights in zip(rows, residual_vectors, residual, relative_weights):
        record = {
            "id": row["id"],
            "spectral_residual": number(diff),
            "residual_magnitude": number(diff),
            "residual_vector": [number(component) for component in diff_vector],
        }
        record.update({f"weight_{idx}": number(weight) for idx, weight in enumerate(weights, 1)})
        records.append({**record, "review": bool(diff > cutoff)})
    return {
        "metrics": {"relative_error": number(np.linalg.norm(residual) / np.linalg.norm(spectra))},
        "diagnostics": {"bands": BANDS, "basis": [list(map(number, axis)) for axis in factor.components_], "iterations": factor.n_iter_},
        "records": records,
    }
