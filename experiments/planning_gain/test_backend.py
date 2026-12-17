import numpy as np
import scipy.sparse as sp

from backend import confidences, make_model, host_factors, objective, solve_users


def test_native_exact_als_matches_independent_dense_updates_and_objective():
    counts = np.array([[3., 0, 1, 0, 0], [0, 2, 1, 0, 0], [1, 0, 0, 2, 0], [0, 0, 0, 0, 0]])
    C = confidences(sp.csr_matrix(counts), 4.)
    model = make_model(counts.shape, 3, 4., .2, 7, False)
    U, V = host_factors(model)
    dense_c = 1 + 4 * counts
    targets = counts > 0
    expected_U = np.array([np.linalg.solve(V.T @ (dense_c[u, :, None] * V) + .2 * np.eye(3),
        V.T @ (dense_c[u] * targets[u])) for u in range(len(counts))])
    expected_V = np.array([np.linalg.solve(expected_U.T @ (dense_c[:, i, None] * expected_U) + .2 * np.eye(3),
        expected_U.T @ (dense_c[:, i] * targets[:, i])) for i in range(counts.shape[1])])
    model.fit(C, show_progress=False)
    U, V = host_factors(model)
    np.testing.assert_allclose(U, expected_U, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(V, expected_V, rtol=1e-11, atol=1e-11)
    expected_loss = (np.sum(dense_c * (targets - U @ V.T) ** 2) + .2 * (np.sum(U*U) + np.sum(V*V))) / dense_c.sum()
    np.testing.assert_allclose(objective(C, U, V, .2), expected_loss, atol=1e-12)
    folded = solve_users(V, C, .2)
    expected = np.array([np.linalg.solve(V.T @ (dense_c[u, :, None] * V) + .2 * np.eye(3),
        V.T @ (dense_c[u] * targets[u])) for u in range(len(counts))])
    np.testing.assert_allclose(folded, expected, rtol=1e-11, atol=1e-11)
