import numpy as np
from utils.tools import is_missing, parse_age


def create_reward_penalty_graph(ph_dict, labels, train_idx, val_idx, test_idx, args):
    """R/P use training diagnoses only; label-free mode assigns all matches to M."""
    num_nodes = len(labels)
    train_idx, val_idx, test_idx = [np.asarray(idx, dtype=int) for idx in (train_idx, val_idx, test_idx)]
    # Only compatibility mode permits validation to alias the entire test fold.
    test_as_val = getattr(args, 'val_ratio', None) == 0 and np.array_equal(val_idx, test_idx)
    joined = np.concatenate([train_idx, test_idx] if test_as_val else [train_idx, val_idx, test_idx])
    if len(joined) != num_nodes or not np.array_equal(np.sort(joined), np.arange(num_nodes)):
        raise ValueError('RPM splits must be disjoint and cover all nodes')
    train_mask = np.zeros(num_nodes, dtype=bool)
    use_labels = getattr(args, 'rpm_use_labels', True)
    train_mask[train_idx] = use_labels
    known = train_mask[:, None] & train_mask[None, :]
    same_label = np.zeros((num_nodes, num_nodes), dtype=bool)
    if use_labels:
        # Never index diagnostic labels of validation/test nodes.
        train_labels = np.asarray(labels)[train_idx].ravel()
        if not np.isin(train_labels, [0, 1]).all():
            raise ValueError('RPM training diagnoses must be binary')
        same_label[np.ix_(train_idx, train_idx)] = train_labels[:, None] == train_labels[None, :]
    graphs = []
    for score in args.scores:
        values = ph_dict[score]
        if len(values) != num_nodes:
            raise ValueError(f'Unaligned phenotype column: {score}')
        if score in [args.ages, 'FIQ']:
            numeric = np.asarray([parse_age(v) for v in values], dtype=float)
            valid = np.isfinite(numeric)
            match = np.abs(numeric[:, None] - numeric[None, :]) < 2
        else:
            valid = np.asarray([not is_missing(v) for v in values])
            categorical = np.asarray([str(v).strip() for v in values])
            match = categorical[:, None] == categorical[None, :]
        match &= valid[:, None] & valid[None, :]
        graphs.append(np.stack([match & known & same_label,
                                match & known & ~same_label,
                                match & ~known], axis=0))
    return np.asarray(graphs, dtype=np.float32)
