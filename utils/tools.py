import numpy as np
import scipy.io as sio
import torch
from nilearn import connectome
from sklearn.linear_model import RidgeClassifier
from sklearn.feature_selection import RFE
from sklearn.model_selection import StratifiedShuffleSplit
import shutil
import csv
import os
import re
import warnings
import json
from pathlib import Path
from sklearn.preprocessing import OneHotEncoder

# Ignore the specific FutureWarning from Nilearn
warnings.filterwarnings("ignore", category=FutureWarning, module="nilearn.connectome.connectivity_matrices")


MISSING_VALUES = {'', '-1', 'n/a', 'na', 'nan', 'none', 'null'}


def is_missing(value):
    return value is None or str(value).strip().lower() in MISSING_VALUES


def subject_id_key(value, dataset):
    value = str(value).strip()
    if not value or not value.isdigit():
        raise ValueError(f'Invalid subject ID: {value!r}')
    # ADHD releases use both 10001 and 0010001; retain id.txt strings as node IDs.
    return value.zfill(7) if dataset == 'ADHD' else value


def resolve_subject_file(args, subject, suffix):
    subject = str(subject).strip()
    names = {subject}
    if args.dataset == 'ADHD':
        names.update({subject.zfill(7), subject.lstrip('0') or '0'})
    matches = [Path(args.data_folder) / (name + suffix) for name in sorted(names)]
    matches = [path for path in matches if path.is_file()]
    if len(matches) != 1:
        raise ValueError(f'Expected one file for subject {subject}, suffix {suffix}; found {matches}')
    return str(matches[0])


def parse_age(value):
    if is_missing(value):
        return np.nan
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f'Invalid age: {value!r}')
    return number


class PhenotypePreprocessor:
    """Train-fold one-hot vocabulary and age scaling, with JSON round-trip."""

    def __init__(self, scores, age_column):
        self.scores = list(scores)
        self.age_column = age_column
        self.category_columns = [name for name in scores if name != age_column]

    def _categories(self, ph_dict):
        return np.column_stack([
            ['__MISSING__' if is_missing(v) else str(v).strip() for v in ph_dict[name]]
            for name in self.category_columns
        ])

    def fit(self, ph_dict, train_ind):
        train_ind = np.asarray(train_ind, dtype=int)
        self.encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32)
        self.encoder.fit(self._categories(ph_dict)[train_ind])
        ages = np.asarray([parse_age(v) for v in ph_dict[self.age_column]], dtype=float)[train_ind]
        if not np.isfinite(ages).any():
            raise ValueError('Training fold has no observed age')
        self.age_median = float(np.nanmedian(ages))
        ages = np.where(np.isnan(ages), self.age_median, ages)
        self.age_min, self.age_max = float(ages.min()), float(ages.max())
        return self

    def transform(self, ph_dict):
        categories = self.encoder.transform(self._categories(ph_dict))
        ages = np.asarray([parse_age(v) for v in ph_dict[self.age_column]], dtype=float)
        ages = np.where(np.isnan(ages), self.age_median, ages)
        ages = np.clip((ages - self.age_min) / (self.age_max - self.age_min or 1.0), 0, 1)
        data = np.column_stack([categories, ages]).astype(np.float32)
        if not np.isfinite(data).all() or np.any((data < 0) | (data > 1)):
            raise ValueError('VAE inputs must be finite and in [0, 1]')
        return data

    def to_dict(self):
        return dict(scores=self.scores, age_column=self.age_column,
                    categories=[c.tolist() for c in self.encoder.categories_],
                    age_median=self.age_median, age_min=self.age_min, age_max=self.age_max,
                    unknown_encoding='all-zero category block',
                    output_columns=list(self.encoder.get_feature_names_out(self.category_columns))
                                   + [self.age_column])

    @classmethod
    def from_dict(cls, state):
        obj = cls(state['scores'], state['age_column'])
        categories = [np.asarray(c, dtype=str) for c in state['categories']]
        obj.encoder = OneHotEncoder(categories=categories, handle_unknown='ignore',
                                    sparse_output=False, dtype=np.float32)
        # Restore the saved vocabulary; no validation/test observations are fitted.
        obj.encoder.fit(np.asarray([[c[0] for c in categories]]))
        obj.age_median, obj.age_min, obj.age_max = (state[k] for k in ['age_median', 'age_min', 'age_max'])
        return obj


def check_gradients(model):
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise FloatingPointError(f'Non-finite gradient: {name}')


def validate_fold_checkpoint(checkpoint, fold, config, manifest, ids):
    required = {'model_state_dict', 'training', 'split', 'preprocess', 'rfe_indices'}
    if not required.issubset(checkpoint):
        raise ValueError('Incompatible checkpoint; retrain with the current fold format')
    # Source and feature hashes identify the data; code hashes record provenance.
    saved_manifest = {name: value for name, value in checkpoint.get('data_manifest', {}).items()
                      if name != 'code_sha256'}
    current_manifest = {name: value for name, value in manifest.items() if name != 'code_sha256'}
    if (checkpoint.get('fold') != fold or checkpoint.get('config') != config
            or saved_manifest != current_manifest or checkpoint.get('subject_ids') != ids.tolist()):
        raise ValueError('Checkpoint fold, configuration or data identity mismatch')
    split = checkpoint['split']
    if len(split) != 3 or not split[0] or not split[2]:
        raise ValueError('Saved splits require nonempty training and test partitions')
    test_as_val = config.get('val_ratio', 0.1) == 0
    if test_as_val and split[1] and split[1] != split[2]:
        raise ValueError('With val_ratio=0, validation must equal test (or be empty in legacy checkpoints)')
    if not test_as_val and not split[1]:
        raise ValueError('Saved validation split does not match val_ratio')
    joined = [i for part in split for i in part]
    cohort = split[0] + split[2] if test_as_val else joined
    if any(type(i) is not int for i in joined) or sorted(cohort) != list(range(len(ids))):
        raise ValueError('Saved splits must be disjoint and cover the cohort')
    indices = checkpoint['rfe_indices']
    dimension = config['node_dim']
    fc_dimension = 6670
    if (len(indices) != dimension or any(type(i) is not int or not 0 <= i < fc_dimension for i in indices)
            or len(set(indices)) != dimension or checkpoint['preprocess']['scores'] != config['scores']):
        raise ValueError('Invalid RFE mask or preprocessing columns')


def phenotype_classification_counts(logits, labels, indices, ph_dict, args):
    """Count held-out predictions by raw phenotype, with fixed age intervals."""
    indices = np.asarray(indices, dtype=int)
    labels = np.asarray(labels)
    correct = np.asarray(logits)[indices].argmax(axis=1) == labels[indices]
    result = {}
    sex_labels = ({'1': 'male', '2': 'female'} if args.dataset == 'ABIDE'
                  else {'1': 'male', '0': 'female'})
    for name in args.scores:
        values = np.asarray(ph_dict[name])
        if len(values) != len(labels):
            raise ValueError(f'Unaligned phenotype column: {name}')
        groups = []
        for value in values[indices]:
            if name == args.ages:
                age = parse_age(value)
                group = ('missing' if not np.isfinite(age) else
                         '<12' if age < 12 else '[12,18)' if age < 18 else
                         '[18,30)' if age < 30 else '>=30')
            else:
                group = 'missing' if is_missing(value) else str(value).strip()
            groups.append(group)
        groups = np.asarray(groups, dtype=str)
        counts = {}
        for group in sorted(set(groups)):
            mask = groups == group
            total = int(mask.sum())
            right = int(correct[mask].sum())
            row = dict(total=total, correct=right, incorrect=total - right, accuracy=right / total)
            if name == args.genders:
                row['label'] = sex_labels.get(group, group)
            counts[group] = row
        result[name] = dict(grouping='age_intervals' if name == args.ages else 'raw_category', groups=counts)
    return result


def save_fold_result(result_dir, fold, fold_metrics, training, logits, labels, test_ind, ids, val_only,
                     phenotype_breakdown=None, modality_weights=None):
    folder = Path(result_dir) / f'fold_{fold:02d}'
    folder.mkdir(parents=True, exist_ok=True)
    result = dict(fold=fold, positive_class='patient=1', training=training, metrics=fold_metrics)
    if phenotype_breakdown is not None:
        result['phenotype_breakdown'] = phenotype_breakdown
    if modality_weights is not None:
        result['modality_weights'] = modality_weights
    (folder / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    records = []
    if not val_only:
        probabilities = torch.as_tensor(logits[test_ind]).softmax(dim=1).numpy()
        for i, index in enumerate(test_ind):
            records.append(dict(index=int(index), subject_id=str(ids[index]), fold=fold, label=int(labels[index]),
                                logit_HC=float(logits[index, 0]), logit_patient=float(logits[index, 1]),
                                probability_HC=float(probabilities[i, 0]), probability_patient=float(probabilities[i, 1])))
        with (folder / 'test_predictions.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    return records


def save_cv_result(result_dir, results, predictions, cohort_size, partition, metric_names=None):
    from utils.metrics import auc
    folder = Path(result_dir)
    folder.mkdir(parents=True, exist_ok=True)
    names = ['ACC', 'SEN', 'SPE', 'AUC', 'F1'] if metric_names is None else metric_names
    folds = [r['fold'] for r in results]
    if not folds or len(set(folds)) != len(folds):
        raise ValueError('Expected nonempty, distinct completed folds')
    summary: dict = dict(partition=partition, folds_run=folds, folds=results,
                   fold_mean={name: float(np.mean([r['metrics'][name] for r in results])) for name in names},
                   fold_std={name: float(np.std([r['metrics'][name] for r in results])) for name in names},
                   std_ddof=0, pooled_OOF_AUC=None)
    scope = partition + '_folds_' + '-'.join(map(str, sorted(folds)))
    if sorted(folds) == list(range(10)) and partition == 'test':
        predictions = sorted(predictions, key=lambda row: row['index'])
        if [row['index'] for row in predictions] != list(range(cohort_size)):
            raise ValueError('OOF predictions must cover each subject exactly once')
        probabilities = np.asarray([[r['probability_HC'], r['probability_patient']] for r in predictions])
        summary['pooled_OOF_AUC'] = auc(probabilities, np.asarray([r['label'] for r in predictions]), is_logit=False)
        with (folder / ('oof_' + scope + '.csv')).open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
            writer.writeheader()
            writer.writerows(predictions)
    (folder / ('summary_' + scope + '.json')).write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    for name in names:
        print(f"=> Average {partition} {name} across {len(folds)} fold(s): "
              f"{summary['fold_mean'][name]:.5f} (std: {summary['fold_std'][name]:.4f})")
    if summary['pooled_OOF_AUC'] is not None:
        print(f"=> Pooled OOF AUC: {summary['pooled_OOF_AUC']:.5f}")
    return summary


class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""
    def __init__(self, patience=7, verbose=False, delta=0, path='checkpoint.pt', save=False, trace_func=print):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
                            Default: 7
            verbose (bool): If True, prints a message for each validation loss improvement.
                            Default: False
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
                            Default: 0
            path (str): Path for the checkpoint to be saved to.
                            Default: 'checkpoint.pt'
            trace_func (function): trace print function.
                            Default: print
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta
        self.path = path
        self.save = save
        self.trace_func = trace_func

    def __call__(self, val_loss, model):
        val_loss = float(val_loss)
        if not np.isfinite(val_loss):
            raise FloatingPointError('Non-finite early stopping loss')
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            if self.save:
                self.save_checkpoint(val_loss, model)
        elif score <= self.best_score + self.delta:
            self.counter += 1
            # self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            if self.save:
                self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        '''Saves model when validation loss decrease.'''
        if self.verbose:
            self.trace_func(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss


def get_ids(args, id_file="id.txt", num_subjects=None):
    """The explicit id.txt order is the only node index; never infer a cohort."""
    id_path = os.path.join(args.data_folder, id_file)
    with open(id_path, encoding='utf-8-sig') as handle:
        subject_ids = [line.strip() for line in handle if line.strip()]
    if not subject_ids:
        raise ValueError(f'Empty subject index: {id_path}')
    keys = [subject_id_key(sid, args.dataset) for sid in subject_ids]
    if len(set(keys)) != len(keys):
        raise ValueError(f'Duplicate or conflicting subject IDs in {id_path}')
    if num_subjects is not None:
        subject_ids = subject_ids[:num_subjects]
    return np.asarray(subject_ids, dtype=str)


def create_id_file(args, phenotypic_file="Phenotypic_V1_0b_preprocessed1.csv"):
    """Create the ID file."""
    data_folder = args.data_folder
    scores_dict = {}

    phenotype = os.path.join(data_folder, phenotypic_file)
    with open(phenotype) as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            scores_dict[row[args.key]] = row[args.key]
    l = []
    for v in scores_dict.keys():
        l.append(v)
    fl = os.path.join(data_folder, "id.txt")
    with open(fl, "w") as f:
        for item in l:
            f.write("%s\n" % item)


def subject_connectivity(timeseries, subject, args, kind='correlation', save=True):
    atlas_name = args.atlas
    save_path = args.data_folder
    # print("Estimating %s matrix for subject %s" % (kind, subject))

    # calculate the function matrix according to the type of connection to be calculated
    if kind in ['tangent', 'partial correlation', 'correlation']:
        conn_measure = connectome.ConnectivityMeasure(kind=kind)
        connectivity = conn_measure.fit_transform([timeseries])[0]
    else:
        raise ValueError(f'Unknown connectivity kind: {kind}')

    if save:
        subject_file = os.path.join(save_path, subject + '_' + atlas_name + '_' + kind.replace(' ', '_') + '.mat')
        sio.savemat(subject_file, {'connectivity': connectivity})

    return connectivity


def get_timeseries(subject_list, args):
    return [np.loadtxt(resolve_subject_file(args, sid, '_rois_' + args.atlas + '.1D'))
            for sid in subject_list]


def get_fc(file_name, variable, norm):
    matrix = np.asarray(sio.loadmat(file_name)[variable], dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError(f'Invalid FC matrix in {file_name}')
    if not norm:
        return matrix
    # Preserve Fisher-Z; only the expected correlation diagonal (+/-1) is zeroed.
    with np.errstate(divide='ignore', invalid='ignore'):
        transformed = np.arctanh(matrix)
    diagonal = np.eye(len(matrix), dtype=bool)
    expected_infinite = diagonal & (np.abs(matrix) == 1)
    transformed[expected_infinite] = 0
    if not np.isfinite(transformed).all():
        raise ValueError(f'Non-finite Fisher-Z FC in {file_name}; inspect off-diagonal correlations')
    return transformed


def get_networks(subject_list, args, norm=True, kind='correlation'):
    suffix = "_" + args.atlas + "_" + kind.replace(' ', '_') + ".mat"
    return np.asarray([get_fc(resolve_subject_file(args, sid, suffix), args.variable, norm)
                       for sid in subject_list], dtype=np.float32)


def get_upper_triangle_networks(subject_list, args, norm=True, kind='correlation'):
    networks = get_networks(subject_list, args, norm, kind)
    if networks.shape[1:] != (args.num_rois, args.num_rois):
        raise ValueError(f'FC shape {networks.shape} does not match atlas with {args.num_rois} ROIs')
    idx = np.triu_indices(args.num_rois, 1)
    return networks[:, idx[0], idx[1]]


def get_subject_score(subject_list, score, args, phenotypic_file="Phenotypic_V1_0b_preprocessed1.csv"):
    """Read by canonical ID, then explicitly restore id.txt order."""
    subjects = [str(sid).strip() for sid in subject_list]
    keys = [subject_id_key(sid, args.dataset) for sid in subjects]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate subject IDs')
    wanted = set(keys)
    values = {}
    seen = set()
    phenotype = os.path.join(args.data_folder, phenotypic_file)
    with open(phenotype, encoding='utf-8-sig', newline='') as csv_file:
        reader = csv.DictReader(csv_file)
        if not {args.key, score}.issubset(reader.fieldnames or []):
            raise ValueError(f'Missing phenotype columns: {args.key}, {score}')
        for row in reader:
            key = subject_id_key(row[args.key], args.dataset)
            if key in seen:
                raise ValueError(f'Duplicate/conflicting phenotype ID: {row[args.key]}')
            seen.add(key)
            if key in wanted:
                values[key] = row[score].strip()
    missing = wanted - values.keys()
    if missing:
        raise ValueError(f'Missing phenotype rows for {sorted(missing)}')
    return {sid: values[key] for sid, key in zip(subjects, keys)}


def cal_feature_sim(features, tensor=True, self_loop=True):
    """Correlation-distance Gaussian kernel; constant rows have zero correlation."""
    if torch.is_tensor(features):
        if features.ndim != 2 or not torch.isfinite(features).all():
            raise ValueError('Features must be a finite 2-D matrix')
        centered = features - features.mean(dim=-1, keepdim=True)
        unit = torch.nn.functional.normalize(centered, p=2, dim=-1, eps=1e-8)
        dist = (1 - unit @ unit.T).clamp(0, 2)
        diagonal = torch.eye(len(unit), dtype=torch.bool, device=unit.device)
        dist = dist.masked_fill(diagonal, 0)
        sigma = dist.mean().clamp_min(1e-8)
        sim = torch.exp(-dist.square() / (2 * sigma.square()))
        if not self_loop:
            sim = sim.masked_fill(diagonal, 0)
        return sim if tensor else sim.detach().cpu().numpy()
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError('Features must be a finite 2-D matrix')
    centered = features - features.mean(axis=-1, keepdims=True)
    unit = centered / np.maximum(np.linalg.norm(centered, axis=-1, keepdims=True), 1e-8)
    dist = np.clip(1 - unit @ unit.T, 0, 2)
    np.fill_diagonal(dist, 0)
    sigma = max(float(dist.mean()), 1e-8)
    sim = np.exp(-dist ** 2 / (2 * sigma ** 2))
    if not self_loop:
        np.fill_diagonal(sim, 0)
    return torch.as_tensor(sim, dtype=torch.float32) if tensor else sim


def ordinal_encoding(data_dict):
    """
    Map string data to integer, filling missing values with -1.
    """
    value_to_int = {}
    int_list = []
    curr_int = 0

    for v in data_dict.values():
        if v is None or v == '':
            int_list.append(-1)
        elif v not in value_to_int:
            value_to_int[v] = curr_int
            curr_int += 1
            int_list.append(value_to_int[v])
        else:
            int_list.append(value_to_int[v])

    int_dict = {}
    for k, v in data_dict.items():
        if v is None or v == '':
            int_dict[k] = -1
        else:
            int_dict[k] = value_to_int[v]

    return int_dict


def feature_selection(matrix, labels, train_ind, fnum, tensor=True, return_indices=False):
    """Fit RFE on this fold's training rows of the ORIGINAL full FC matrix."""
    matrix = matrix.detach().cpu().numpy() if torch.is_tensor(matrix) else np.asarray(matrix)
    labels = labels.detach().cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels)
    train_ind = np.asarray(train_ind, dtype=int)
    if matrix.ndim != 2 or not np.isfinite(matrix).all() or not 0 < fnum <= matrix.shape[1]:
        raise ValueError('Invalid RFE input or requested feature dimension')
    selector = RFE(RidgeClassifier(), n_features_to_select=fnum, step=100)
    selector.fit(matrix[train_ind], labels[train_ind].ravel())
    indices = selector.get_support(indices=True)
    x_data = selector.transform(matrix)
    if tensor:
        x_data = torch.as_tensor(x_data, dtype=torch.float32)
    return (x_data, indices) if return_indices else x_data


def stable_feature_selection(matrix, labels, train_ind, fnum, sites=None, random_state=42,
                             tensor=True, return_indices=False):
    """Select Top-K FC columns from ten stratified 80% subsamples of training rows.

    Selection count takes priority over mean RFE rank, then original column index.
    Sites, when supplied, are jointly stratified with diagnosis. Validation and
    test rows are only transformed; returned indices use original FC column order.
    """
    matrix = matrix.detach().cpu().numpy() if torch.is_tensor(matrix) else np.asarray(matrix)
    labels = labels.detach().cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels)
    labels = labels.ravel()
    train_ind = np.asarray(train_ind, dtype=int)
    if matrix.ndim != 2 or not np.isfinite(matrix).all() or not 0 < fnum <= matrix.shape[1]:
        raise ValueError('Invalid RFE input or requested feature dimension')
    if labels.shape != (matrix.shape[0],) or train_ind.ndim != 1 or train_ind.size == 0:
        raise ValueError('RFE requires aligned labels and non-empty training indices')
    if (train_ind < 0).any() or (train_ind >= matrix.shape[0]).any():
        raise ValueError('RFE training indices are out of bounds')
    train_x, train_y = matrix[train_ind], labels[train_ind]
    strata = train_y
    if sites is not None:
        sites = np.asarray(sites, dtype=str)
        if sites.shape != labels.shape:
            raise ValueError('Site metadata and labels must have matching shapes')
        strata = np.asarray([f'{site}:{label}' for site, label in zip(sites[train_ind], train_y)])
        # Very small site/diagnosis groups cannot be stratified by
        # StratifiedShuffleSplit. Preserve diagnosis balance for these folds.
        if np.unique(strata, return_counts=True)[1].min() < 2:
            strata = train_y
    if np.unique(train_y).size < 2:
        raise ValueError('RFE training requires at least two diagnosis classes')
    n_repeats = 10
    splitter = StratifiedShuffleSplit(n_splits=n_repeats, train_size=0.8, random_state=random_state)
    selection_count = np.zeros(matrix.shape[1], dtype=int)
    ranking_sum = np.zeros(matrix.shape[1], dtype=float)
    for sub_ind, _ in splitter.split(train_x, strata):
        selector = RFE(RidgeClassifier(), n_features_to_select=fnum, step=100)
        selector.fit(train_x[sub_ind], train_y[sub_ind])
        selection_count += selector.support_
        ranking_sum += selector.ranking_
    ranked_indices = np.lexsort((np.arange(matrix.shape[1]), ranking_sum, -selection_count))
    indices = np.sort(ranked_indices[:fnum])
    x_data = matrix[:, indices]
    if tensor:
        x_data = torch.as_tensor(x_data, dtype=torch.float32)
    return (x_data, indices) if return_indices else x_data


def precompute_fold_feature_indices(matrix, labels, cv_splits, fnum, fold_ids=None,
                                    mode='within_fold', sites=None, random_state=42):
    """Run the RFE fold loop before model cross-validation and return FC masks.

    within_fold preserves independent training-only selection for each requested
    fold. across_fold selects on every fold's training split, then shares Top-K
    columns by fold selection count (ties use original column index). Thus held-out
    subjects and their labels participate through other folds' training splits.
    All masks refer to columns of the original, unreduced FC matrix.
    """
    if mode not in ('within_fold', 'across_fold'):
        raise ValueError('RFE mode must be within_fold or across_fold')
    fold_ids = list(range(len(cv_splits))) if fold_ids is None else list(fold_ids)
    if (not fold_ids or any(not isinstance(fold, (int, np.integer))
                            or fold < 0 or fold >= len(cv_splits) for fold in fold_ids)
            or len(set(fold_ids)) != len(fold_ids)):
        raise ValueError('RFE requires nonempty, distinct fold indices within cv_splits')
    source_folds = list(range(len(cv_splits))) if mode == 'across_fold' else fold_ids
    fold_indices = {}
    print(f'\nRFE preselection: mode={mode}, source folds={source_folds}', flush=True)
    for fold in source_folds:
        train_ind, _, _ = cv_splits[fold]
        print(f'  Selecting RFE features for fold {fold}...', flush=True)
        _, indices = stable_feature_selection(
            matrix, labels, train_ind, fnum, sites=sites, random_state=random_state + fold,
            tensor=False, return_indices=True)
        fold_indices[fold] = indices
    if mode == 'across_fold':
        selection_count = np.zeros(matrix.shape[1], dtype=int)
        for indices in fold_indices.values():
            selection_count[indices] += 1
        ranked_indices = np.lexsort((np.arange(len(selection_count)), -selection_count))
        shared_indices = np.sort(ranked_indices[:fnum])
        fold_indices = {fold: shared_indices.copy() for fold in fold_ids}
        print(f'  Sharing {len(shared_indices)} features across folds '
              f'(held-out subjects participate through other training splits).', flush=True)
    print('RFE preselection complete; starting model cross-validation.', flush=True)
    return fold_indices


def move_files_to_main_directory(main_directory):
    # Traverse all contents in the main directory
    for root, dirs, files in os.walk(main_directory, topdown=False):
        for name in files:
            file_path = os.path.join(root, name)
            new_location = os.path.join(main_directory, name)
            # Move files to the main directory
            shutil.move(file_path, new_location)
        for name in dirs:
            dir_path = os.path.join(root, name)
            # Attempt to remove empty directories
            try:
                os.rmdir(dir_path)
            except OSError:
                print(f"Directory is not empty or an error occurred: {dir_path}")

def replace_non_floats(file_name):
    with open(file_name, 'r') as f:
        lines = f.readlines()

    for i in range(len(lines)):
        words = lines[i].split()
        for j in range(len(words)):
            try:
                float(words[j])
            except ValueError:
                words[j] = re.sub(r'\S', ' ', words[j])

        lines[i] = ' '.join(words) + '\n'

    with open(file_name, 'w') as f:
        f.writelines(lines)


def print_result(opt, n_folds, accs, sens, spes, aucs, f1):
    print("=> Average test accuracy in {}-fold CV: {:.5f}({:.4f})".format(n_folds, np.mean(accs), np.var(accs)))
    print("=> Average test sensitivity in {}-fold CV: {:.5f}({:.4f})".format(n_folds, np.mean(sens), np.var(sens)))
    print("=> Average test specificity in {}-fold CV: {:.5f}({:.4f})".format(n_folds, np.mean(spes), np.var(spes)))
    print("=> Average test AUC in {}-fold CV: {:.5f}({:.4f})".format(n_folds, np.mean(aucs), np.var(aucs)))
    print("=> Average test F1-score in {}-fold CV: {:.5f}({:.4f})".format(n_folds, np.mean(f1), np.var(f1)))
    print("{} Saved model to:{}".format("\u2714", opt.ckpt_path))


def save_result(opt, n_folds, accs, sens, spes, aucs, f1):
    result_path = f'./result/{opt.model}_{opt.dataset}_{opt.atlas}'
    if not os.path.exists(result_path):
        os.makedirs(result_path)
    save_path = os.path.join(result_path, 'result.txt')
    with open(save_path, 'a') as f:
        print("========================================================", file=f)
        print("=> Average test accuracy in {}-fold CV: {:.5f}({:.4f})".format(n_folds, np.mean(accs), np.var(accs)), file=f)
        print("=> Average test sensitivity in {}-fold CV: {:.5f}({:.4f})".format(n_folds, np.mean(sens), np.var(sens)), file=f)
        print("=> Average test specificity in {}-fold CV: {:.5f}({:.4f})".format(n_folds, np.mean(spes), np.var(spes)), file=f)
        print("=> Average test AUC in {}-fold CV: {:.5f}({:.4f})".format(n_folds, np.mean(aucs), np.var(aucs)), file=f)
        print("=> Average test F1-score in {}-fold CV: {:.5f}({:.4f})".format(n_folds, np.mean(f1), np.var(f1)), file=f)
        print("========================================================", file=f)






