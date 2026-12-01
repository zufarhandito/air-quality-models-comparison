"""Geographic graph topology construction for CIST-GNN (Spec Section 3)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np

if TYPE_CHECKING:
    import torch

EARTH_RADIUS_KM = 6371.0


def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle Haversine distance in kilometers between two coordinates."""
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)

    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return float(EARTH_RADIUS_KM * c)


def pairwise_haversine_matrix(coords: Sequence[tuple[float, float]]) -> np.ndarray:
    """Compute symmetric [N, N] pairwise Haversine distance matrix in kilometers."""
    coords_arr = np.asarray(coords, dtype=np.float64)
    if coords_arr.ndim != 2 or coords_arr.shape[1] != 2:
        raise ValueError(f"coords must have shape [N, 2], got {coords_arr.shape}")

    lat = np.radians(coords_arr[:, 0])
    lon = np.radians(coords_arr[:, 1])

    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(np.clip(1.0 - a, 0.0, 1.0)))
    dist_km = EARTH_RADIUS_KM * c
    np.fill_diagonal(dist_km, 0.0)
    return dist_km


def build_distance_adjacency(
    coords: Sequence[tuple[float, float]],
    threshold_km: float = 30.0,
    add_self_loops: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build static distance-thresholded adjacency matrix A [N, N] (Spec Section 3.1).

    Rules (Chauhan et al., 2026, Eq. 6):
      - A[i, j] = 1.0 if d(i, j) < threshold_km
      - A[i, j] = 0.0 otherwise
      - If add_self_loops=True, A[i, i] = 1.0 for all i (already satisfied since d(i, i) = 0 < tau)
    """
    dist_matrix = pairwise_haversine_matrix(coords)
    n = dist_matrix.shape[0]
    adj = (dist_matrix < threshold_km).astype(np.float32)

    if add_self_loops:
        np.fill_diagonal(adj, 1.0)
    else:
        np.fill_diagonal(adj, 0.0)

    assert adj.shape == (n, n)
    return adj, dist_matrix


def adjacency_to_edge_index(adj: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Convert adjacency matrix [N, N] into PyG sparse COO edge_index [2, E] (Spec Section 3.2)."""
    import torch

    adj_tensor = torch.as_tensor(adj, dtype=torch.float32)
    if adj_tensor.ndim != 2 or adj_tensor.shape[0] != adj_tensor.shape[1]:
        raise ValueError(f"Adjacency matrix must be square [N, N], got {tuple(adj_tensor.shape)}")

    src, dst = torch.nonzero(adj_tensor > 0.0, as_tuple=True)
    return torch.stack([src, dst], dim=0).to(dtype=torch.long)


def build_station_graph(
    coords: Sequence[tuple[float, float]],
    threshold_km: float = 30.0,
    add_self_loops: bool = True,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Build PyG edge_index, binary adjacency matrix, and distance matrix from coordinates."""
    adj, dist_matrix = build_distance_adjacency(
        coords=coords,
        threshold_km=threshold_km,
        add_self_loops=add_self_loops,
    )
    edge_index = adjacency_to_edge_index(adj)
    return edge_index, adj, dist_matrix


def build_gaussian_distance_weights(
    coords: Sequence[tuple[float, float]],
    sigma_km: float | None = None,
    add_self_loops: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build continuous Gaussian kernel spatial weight matrix A_ij (BAB 2 Eq. 2.4 & BAB 3 Eq. 3.3).

    A_ij = exp(-d(i, j)^2 / (2 * sigma^2)), with A_ii = 1.0 when add_self_loops=True.
    Defaults sigma_km to the median pairwise off-diagonal Haversine distance.
    """
    dist_matrix = pairwise_haversine_matrix(coords)
    n = dist_matrix.shape[0]
    off_diag = dist_matrix[~np.eye(n, dtype=bool)]
    if sigma_km is None:
        sigma = float(np.median(off_diag)) if off_diag.size > 0 else 1.0
    else:
        sigma = float(sigma_km)
    if sigma <= 1e-8:
        sigma = 1.0

    weights = np.exp(-(dist_matrix ** 2) / (2.0 * (sigma ** 2))).astype(np.float32)
    if add_self_loops:
        np.fill_diagonal(weights, 1.0)
    else:
        np.fill_diagonal(weights, 0.0)
    return weights, dist_matrix, sigma


def batch_edge_index(
    edge_index: torch.Tensor,
    num_nodes: int,
    num_graphs: int,
) -> torch.Tensor:
    """Tile static graph edge_index [2, E] into block-diagonal batched edge_index [2, num_graphs * E].

    Each snapshot g in [0, num_graphs - 1] receives node index offset g * num_nodes so that
    GATConv aggregates edges independently within every (batch, timestep) graph snapshot.
    """
    import torch

    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"edge_index must have shape [2, E], got {tuple(edge_index.shape)}")
    if num_graphs == 1:
        return edge_index

    num_edges = edge_index.shape[1]
    offsets = (
        torch.arange(num_graphs, device=edge_index.device, dtype=edge_index.dtype) * num_nodes
    )
    # Broadcast [1, num_graphs, 1] + [2, 1, E] -> [2, num_graphs, E] -> [2, num_graphs * E]
    batched = edge_index.unsqueeze(1) + offsets.view(1, num_graphs, 1)
    return batched.reshape(2, num_graphs * num_edges)
