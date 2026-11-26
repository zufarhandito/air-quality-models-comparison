"""Unit tests for geographic graph topology construction (Spec Section 3)."""

import numpy as np
import pytest
import torch

from cist_gnn.data.stations import BEIJING_STATIONS, get_beijing_coordinates
from cist_gnn.graph.topology import (
    adjacency_to_edge_index,
    batch_edge_index,
    build_distance_adjacency,
    build_station_graph,
    haversine_distance_km,
    pairwise_haversine_matrix,
)


def test_haversine_known_distance() -> None:
    # 1 degree of latitude at equator is ~111.195 km
    d = haversine_distance_km(0.0, 0.0, 1.0, 0.0)
    assert abs(d - 111.195) < 0.2
    assert haversine_distance_km(39.982, 116.397, 39.982, 116.397) == pytest.approx(0.0)


def test_beijing_graph_threshold_and_self_loops() -> None:
    coords = get_beijing_coordinates()
    edge_index, adj, dist = build_station_graph(coords, threshold_km=30.0, add_self_loops=True)

    N = len(BEIJING_STATIONS)
    assert adj.shape == (N, N)
    assert dist.shape == (N, N)

    # Symmetry & zero diagonal distances
    assert np.allclose(dist, dist.T, atol=1e-6)
    assert np.allclose(np.diag(dist), 0.0)

    # Self-loops present
    assert np.all(np.diag(adj) == 1.0)

    # Threshold rule strictly obeyed for off-diagonal entries
    for i in range(N):
        for j in range(N):
            if i == j:
                assert adj[i, j] == 1.0
            elif dist[i, j] <= 30.0:
                assert adj[i, j] == 1.0
            else:
                assert adj[i, j] == 0.0

    # Beijing 12 stations at 30 km should be neither disconnected nor fully complete
    num_edges = edge_index.shape[1]
    assert N < num_edges < N * N
    assert edge_index.dtype == torch.long
    assert edge_index.shape[0] == 2


def test_batch_edge_index_offsets() -> None:
    adj = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    edge_index = adjacency_to_edge_index(adj)  # E = 4, N = 2
    batched = batch_edge_index(edge_index, num_nodes=2, num_graphs=3)

    assert batched.shape == (2, 12)
    # Graph 0 uses nodes {0, 1}; Graph 1 uses {2, 3}; Graph 2 uses {4, 5}
    for g in range(3):
        chunk = batched[:, g * 4 : (g + 1) * 4]
        assert int(chunk.min()) == 2 * g
        assert int(chunk.max()) == 2 * g + 1


def test_build_distance_adjacency_without_self_loops() -> None:
    coords = [(39.90, 116.40), (39.95, 116.40), (41.00, 116.40)]
    adj, _ = build_distance_adjacency(coords, threshold_km=30.0, add_self_loops=False)
    expected = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    assert np.array_equal(adj, expected)
    assert pairwise_haversine_matrix(coords)[0, 2] > 100.0
