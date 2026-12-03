import numpy as np

from basicts.utils.serialization import load_adj, load_pkl


def _normalize(values):
    values = np.asarray(values, dtype=np.float32)
    value_min = values.min()
    value_max = values.max()
    if value_max <= value_min:
        return np.zeros_like(values, dtype=np.float32)
    return (values - value_min) / (value_max - value_min + 1.0e-8)


def _descending_rank(values):
    """Assign rank 1 to the largest value."""
    order = np.argsort(-np.asarray(values))
    ranks = np.empty_like(order, dtype=np.float32)
    ranks[order] = np.arange(1, len(values) + 1, dtype=np.float32)
    return ranks


def _pagerank(adj_mx, damping=0.85, max_iter=100, tol=1.0e-6):
    adj_mx = np.maximum(np.asarray(adj_mx, dtype=np.float64), 0.0)
    num_nodes = adj_mx.shape[0]
    out_strength = adj_mx.sum(axis=1, keepdims=True)
    transition = np.divide(
        adj_mx,
        out_strength,
        out=np.zeros_like(adj_mx),
        where=out_strength > 0,
    )
    dangling = out_strength.squeeze(-1) == 0
    rank = np.full(num_nodes, 1.0 / num_nodes)
    for _ in range(max_iter):
        propagated = transition.T @ rank
        propagated += rank[dangling].sum() / num_nodes
        next_rank = (1.0 - damping) / num_nodes + damping * propagated
        if np.abs(next_rank - rank).sum() < tol:
            rank = next_rank
            break
        rank = next_rank
    return rank.astype(np.float32)


def _load_train_flow(dataset_name, input_len, output_len):
    """Load only the raw time steps covered by the downstream training split."""
    index_path = "datasets/{}/index_in{}_out{}.pkl".format(dataset_name, input_len, output_len)
    raw_path = "datasets/raw_data/{0}/{0}.npz".format(dataset_name)
    index = load_pkl(index_path)
    train_index = index["train"]
    if not train_index:
        raise ValueError("The training split is empty: {}".format(index_path))

    train_end = max(int(sample[2]) for sample in train_index)
    flow = np.load(raw_path)["data"][:train_end]
    if flow.ndim != 3 or flow.shape[-1] < 1:
        raise ValueError("Expected raw flow with shape [time, node, channel], got {}".format(flow.shape))
    return np.asarray(flow[..., 0], dtype=np.float32)


def _peak_time_weights(num_steps, steps_per_day, peak_boost):
    tod = np.arange(1, num_steps + 1) % steps_per_day
    morning_peak = (tod >= 7 * 12) & (tod < 9 * 12)
    evening_peak = (tod >= 17 * 12) & (tod < 19 * 12)
    return 1.0 + peak_boost * (morning_peak | evening_peak).astype(np.float32)


def _aggregation_distribution(flow, adj_mx, steps_per_day, peak_boost, edge_chunk_size):
    """Compute CDMP's lag-one flow interaction score on observed road edges."""
    source, target = np.nonzero(adj_mx > 0)
    if len(source) == 0 or flow.shape[0] < 2:
        return np.zeros(flow.shape[1], dtype=np.float32)

    edge_weight = adj_mx[source, target].astype(np.float32)
    current = flow[1:]
    previous = flow[:-1]
    time_weight = _peak_time_weights(len(current), steps_per_day, peak_boost)
    weighted_current_norm = np.sqrt((current * current * time_weight[:, None]).sum(axis=0) + 1.0e-8)
    weighted_previous_norm = np.sqrt((previous * previous * time_weight[:, None]).sum(axis=0) + 1.0e-8)

    ad_score = np.zeros(flow.shape[1], dtype=np.float32)
    for start in range(0, len(source), edge_chunk_size):
        end = min(start + edge_chunk_size, len(source))
        src = source[start:end]
        dst = target[start:end]
        numerator = (
            current[:, dst] * previous[:, src] * time_weight[:, None]
        ).sum(axis=0)
        interaction = edge_weight[start:end] * numerator / (
            weighted_current_norm[dst] * weighted_previous_norm[src]
        )
        # Each directed interaction contributes to its receiving and sending node.
        np.add.at(ad_score, src, interaction)
        np.add.at(ad_score, dst, interaction)
    return ad_score


def _directed_topology_connectivity(adj_mx, in_weight=0.5):
    """Measure a node's local receiving and sending connectivity strength."""
    if not 0.0 <= in_weight <= 1.0:
        raise ValueError("in_weight must be in [0, 1].")

    adj_mx = np.maximum(np.asarray(adj_mx, dtype=np.float32), 0.0)
    in_strength = _normalize(adj_mx.sum(axis=0))
    out_strength = _normalize(adj_mx.sum(axis=1))
    return in_weight * in_strength + (1.0 - in_weight) * out_strength


def build_degree_hybrid_mask_weights(
    dataset_name,
    random_ratio=0.25,
    eps=1.0e-3,
):
    """Mix degree-guided spatial mask weights with uniform exploration.

    The degree term is the sum of incoming and outgoing edge strengths. High
    degree nodes remain less likely to be masked, while the uniform component
    gives every node a non-trivial chance of becoming a reconstruction target.
    """
    if not 0.0 <= random_ratio <= 1.0:
        raise ValueError("random_ratio must be in [0, 1].")
    if eps <= 0.0:
        raise ValueError("eps must be positive.")

    _, raw_adj_mx = load_adj("datasets/{}/adj_mx.pkl".format(dataset_name), "original")
    raw_adj_mx = np.maximum(np.asarray(raw_adj_mx, dtype=np.float32), 0.0)
    degree = raw_adj_mx.sum(axis=0) + raw_adj_mx.sum(axis=1)
    degree_guided = 1.0 - _normalize(degree) + eps
    degree_probability = degree_guided / degree_guided.sum()
    uniform_probability = np.full_like(
        degree_probability,
        1.0 / degree_probability.size,
        dtype=np.float32,
    )
    mixed_probability = (
        (1.0 - random_ratio) * degree_probability
        + random_ratio * uniform_probability
    )
    return mixed_probability.astype(np.float32).tolist()


def build_cdmp_di_prior(
    dataset_name,
    input_len=12,
    output_len=12,
    peak_gamma=0.5,
    steps_per_day=288,
    peak_boost=1.0,
    edge_chunk_size=256,
):
    """Return a [0, 1] CDMP-DI prior computed from training data only.

    DI averages the descending ranks of aggregation/distribution ability (AD),
    flow dynamics weight (FDW), peak dynamic score (PDS), and PageRank (PR).
    """
    if not 0.0 <= peak_gamma <= 1.0:
        raise ValueError("peak_gamma must be in [0, 1].")
    if edge_chunk_size < 1:
        raise ValueError("edge_chunk_size must be positive.")

    _, raw_adj_mx = load_adj("datasets/{}/adj_mx.pkl".format(dataset_name), "original")
    raw_adj_mx = np.maximum(np.asarray(raw_adj_mx, dtype=np.float32), 0.0)
    flow = _load_train_flow(dataset_name, input_len, output_len)
    if flow.shape[1] != raw_adj_mx.shape[0]:
        raise ValueError(
            "Flow node size {} does not match adjacency node size {}.".format(
                flow.shape[1], raw_adj_mx.shape[0]
            )
        )

    ad = _aggregation_distribution(
        flow,
        raw_adj_mx,
        steps_per_day=steps_per_day,
        peak_boost=peak_boost,
        edge_chunk_size=edge_chunk_size,
    )

    if flow.shape[0] > 1:
        mean_abs_diff = np.abs(np.diff(flow, axis=0)).mean(axis=0)
    else:
        mean_abs_diff = np.zeros(flow.shape[1], dtype=np.float32)
    fdw = mean_abs_diff + flow.var(axis=0)

    tod = np.arange(flow.shape[0]) % steps_per_day
    peak_mask = ((tod >= 7 * 12) & (tod < 9 * 12)) | ((tod >= 17 * 12) & (tod < 19 * 12))
    peak_flow = flow[peak_mask] if peak_mask.any() else flow
    pds = peak_gamma * peak_flow.mean(axis=0) + (1.0 - peak_gamma) * peak_flow.var(axis=0)

    di_rank = (
        _descending_rank(ad)
        + _descending_rank(fdw)
        + _descending_rank(pds)
        + _descending_rank(_pagerank(raw_adj_mx))
    ) / 4.0
    return (1.0 - _normalize(di_rank)).astype(np.float32)


def build_dtc_di_prior(
    dataset_name,
    input_len=12,
    output_len=12,
    peak_gamma=0.5,
    directed_in_weight=0.5,
    steps_per_day=288,
):
    """Build a training-only critical-node prior with directed connectivity.

    This replaces CDMP's lag-one aggregation/distribution score (AD) with
    directed topology connectivity (DTC), while retaining FDW, PDS, and PR.
    DTC combines normalized incoming and outgoing edge strengths from the
    original directed adjacency matrix.
    """
    if not 0.0 <= peak_gamma <= 1.0:
        raise ValueError("peak_gamma must be in [0, 1].")

    _, raw_adj_mx = load_adj("datasets/{}/adj_mx.pkl".format(dataset_name), "original")
    raw_adj_mx = np.maximum(np.asarray(raw_adj_mx, dtype=np.float32), 0.0)
    flow = _load_train_flow(dataset_name, input_len, output_len)
    if flow.shape[1] != raw_adj_mx.shape[0]:
        raise ValueError(
            "Flow node size {} does not match adjacency node size {}.".format(
                flow.shape[1], raw_adj_mx.shape[0]
            )
        )

    dtc = _directed_topology_connectivity(raw_adj_mx, directed_in_weight)
    if flow.shape[0] > 1:
        mean_abs_diff = np.abs(np.diff(flow, axis=0)).mean(axis=0)
    else:
        mean_abs_diff = np.zeros(flow.shape[1], dtype=np.float32)
    fdw = mean_abs_diff + flow.var(axis=0)

    tod = np.arange(flow.shape[0]) % steps_per_day
    peak_mask = ((tod >= 7 * 12) & (tod < 9 * 12)) | ((tod >= 17 * 12) & (tod < 19 * 12))
    peak_flow = flow[peak_mask] if peak_mask.any() else flow
    pds = peak_gamma * peak_flow.mean(axis=0) + (1.0 - peak_gamma) * peak_flow.var(axis=0)

    di_rank = (
        _descending_rank(dtc)
        + _descending_rank(fdw)
        + _descending_rank(pds)
        + _descending_rank(_pagerank(raw_adj_mx))
    ) / 4.0
    return (1.0 - _normalize(di_rank)).astype(np.float32)


def build_ad_dtc_di_prior(
    dataset_name,
    input_len=12,
    output_len=12,
    peak_gamma=0.5,
    peak_boost=1.0,
    directed_in_weight=0.5,
    steps_per_day=288,
    edge_chunk_size=256,
):
    """Build a critical-node prior with DTC replacing PageRank.

    The score retains CDMP's dynamic AD, FDW, and PDS terms. Its sole static
    topology term is directed topology connectivity (DTC), which combines
    normalized incoming and outgoing edge strengths. This avoids counting two
    correlated static topology signals (DTC and PageRank) in the same DI.
    """
    if not 0.0 <= peak_gamma <= 1.0:
        raise ValueError("peak_gamma must be in [0, 1].")
    if edge_chunk_size < 1:
        raise ValueError("edge_chunk_size must be positive.")

    _, raw_adj_mx = load_adj("datasets/{}/adj_mx.pkl".format(dataset_name), "original")
    raw_adj_mx = np.maximum(np.asarray(raw_adj_mx, dtype=np.float32), 0.0)
    flow = _load_train_flow(dataset_name, input_len, output_len)
    if flow.shape[1] != raw_adj_mx.shape[0]:
        raise ValueError(
            "Flow node size {} does not match adjacency node size {}.".format(
                flow.shape[1], raw_adj_mx.shape[0]
            )
        )

    ad = _aggregation_distribution(
        flow,
        raw_adj_mx,
        steps_per_day=steps_per_day,
        peak_boost=peak_boost,
        edge_chunk_size=edge_chunk_size,
    )
    dtc = _directed_topology_connectivity(raw_adj_mx, directed_in_weight)
    if flow.shape[0] > 1:
        mean_abs_diff = np.abs(np.diff(flow, axis=0)).mean(axis=0)
    else:
        mean_abs_diff = np.zeros(flow.shape[1], dtype=np.float32)
    fdw = mean_abs_diff + flow.var(axis=0)

    tod = np.arange(flow.shape[0]) % steps_per_day
    peak_mask = ((tod >= 7 * 12) & (tod < 9 * 12)) | ((tod >= 17 * 12) & (tod < 19 * 12))
    peak_flow = flow[peak_mask] if peak_mask.any() else flow
    pds = peak_gamma * peak_flow.mean(axis=0) + (1.0 - peak_gamma) * peak_flow.var(axis=0)

    di_rank = (
        _descending_rank(ad)
        + _descending_rank(fdw)
        + _descending_rank(pds)
        + _descending_rank(dtc)
    ) / 4.0
    return (1.0 - _normalize(di_rank)).astype(np.float32)
