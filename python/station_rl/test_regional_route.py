import numpy as np

from station_rl.regional_route import compute_route_directions


def test_shortest_route_follows_detour_not_euclidean_direction():
    grid = {"nx": 3, "nz": 3, "cell": 1.0, "ox": 0.0, "oz": 0.0}
    connect = np.ones((9, 2), dtype=np.float32)
    connect[0, 0] = 0.0
    directions = compute_route_directions(grid, connect, np.asarray([[2.5, 0.5]]))
    np.testing.assert_allclose(directions[0, 0], [0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(directions[1, 0], [1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(directions[2, 0], [0.0, 0.0], atol=1e-6)


def test_shortest_route_uses_nav_edges_and_unreachable_is_zero():
    grid = {"nx": 4, "nz": 1, "cell": 1.0, "ox": 0.0, "oz": 0.0}
    connect = np.zeros((4, 2), dtype=np.float32)
    connect[0, 0] = 1.0
    connect[1, 0] = 1.0
    connect[2, 0] = 0.0
    directions = compute_route_directions(grid, connect, np.asarray([[2.5, 0.5], [3.5, 0.5]]))
    np.testing.assert_allclose(directions[0, 0], [1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(directions[0, 1], [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(directions[2, 0], [0.0, 0.0], atol=1e-6)
