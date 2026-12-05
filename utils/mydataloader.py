import os
import torch
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from utils.tools import (get_ids, get_timeseries, get_networks, get_upper_triangle_networks, get_subject_score,
                         ordinal_encoding, subject_connectivity, move_files_to_main_directory, replace_non_floats)
from nilearn import datasets
from opt import OptInit
import shutil
import glob
import hashlib
import json
import warnings
from pathlib import Path
from typing import Any
from utils.tools import parse_age, resolve_subject_file

class MyDataloader:
    def __init__(self, args, features=None, labels=None, ph_dict=None, ph_data=None):
        self.args = args
        self.data_folder = self.args.data_folder
        self.tensor_folder = os.path.join(self.args.data_folder, 'save_tensor')
        self.seed = args.seed
        self.score_list = args.scores
        self.features = features
        self.labels = labels
        self.ph_dict = ph_dict
        self.ph_data = ph_data
        try:
            self.ids = self.get_subject_IDs()
        except FileNotFoundError:
            self.ids = None

    def load_data(self, save=False):
        if self.ids is None:
            raise FileNotFoundError(f'Missing explicit cohort index: {self.data_folder}/id.txt')
        if len(self.ids) != self.args.num_subjects:
            raise ValueError(f'Expected {self.args.num_subjects} subjects; found {len(self.ids)}')
        self.labels = self.get_labels(self.ids, binary=True)
        self.ph_dict, self.ph_data = self.get_phenotypic_data(self.ids, self.score_list)
        counts = np.bincount(self.labels, minlength=2).tolist()
        expected = [468, 403] if self.args.dataset == 'ABIDE' else [364, 218]
        if counts != expected:
            raise ValueError(f'Cohort class counts HC/patient={counts}, expected {expected}; do not filter subjects')
        self.manifest = self.build_manifest()
        self.manifest['class_counts_HC_patient'] = counts
        self.manifest['site_counts'] = {str(site): int(sum(str(v) == str(site) for v in self.ph_dict[self.args.sites]))
                                        for site in sorted(set(self.ph_dict[self.args.sites]), key=str)}
        self.manifest['raw_label_mapping'] = ({'1': 1, '2': 0} if self.args.dataset == 'ABIDE'
                                               else {'0': 0, '1': 1, '2': 1, '3': 1})
        cache_dir = Path(self.tensor_folder)
        metadata_path, cache_path = cache_dir / 'manifest.json', cache_dir / 'features.npz'
        valid_cache = False
        cache_metadata = {}
        if metadata_path.is_file() and cache_path.is_file() and not save:
            with metadata_path.open(encoding='utf-8') as handle:
                cache_metadata = json.load(handle)
                valid_cache = (cache_metadata.get('sources') == self.manifest
                               and 'features_sha256' in cache_metadata)
        if valid_cache:
            with np.load(cache_path, allow_pickle=False) as archive:
                self.features = archive['features']
        else:
            if cache_dir.exists():
                warnings.warn('Legacy or mismatched FC cache ignored; regenerating from source files')
            self.features = self.get_upper_triangle_networks(self.ids)
        expected_shape = (len(self.ids), self.args.num_rois * (self.args.num_rois - 1) // 2)
        if self.features.shape != expected_shape or not np.isfinite(self.features).all():
            raise ValueError(f'Invalid FC features: expected finite {expected_shape}, got {self.features.shape}')
        digest = hashlib.sha256()
        digest.update(str((self.features.shape, self.features.dtype.str)).encode('ascii'))
        digest.update(np.ascontiguousarray(self.features).tobytes())
        feature_hash = digest.hexdigest()
        if valid_cache and feature_hash != cache_metadata['features_sha256']:
            raise ValueError('FC cache content checksum mismatch; regenerate the cache')
        if any(len(values) != len(self.ids) for values in self.ph_dict.values()):
            raise ValueError('Phenotype rows are not aligned to the subject index')
        if save:
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, features=self.features)
            metadata_path.write_text(json.dumps(dict(sources=self.manifest, features_sha256=feature_hash),
                                                ensure_ascii=False, indent=2), encoding='utf-8')
        self.manifest['features_sha256'] = feature_hash
        print(json.dumps({k: self.manifest[k] for k in
                          ['dataset', 'class_counts_HC_patient', 'site_counts', 'raw_label_mapping']},
                         ensure_ascii=False))
        return self.features, self.labels, self.ph_dict, self.ph_data

    def get_subject_IDs(self, id_file="id.txt", num_subjects=None):
        subject_IDs = get_ids(self.args, id_file, num_subjects)
        return subject_IDs

    def get_timeseries(self, subject_list):
        timeseries = get_timeseries(subject_list, self.args)
        return timeseries

    def calculate_connectivity(self, timeseries, subject, kind='correlation', save=True):
        connectivity = subject_connectivity(timeseries, subject, self.args, kind=kind, save=save)
        return connectivity

    def get_networks(self, subject_list, norm=True, kind='correlation'):
        networks = get_networks(subject_list, self.args, norm, kind)
        return networks

    def get_upper_triangle_networks(self, subject_list, norm=True):
        networks = get_upper_triangle_networks(subject_list, self.args, norm)
        return networks

    def get_sub_scores(self, subject_list, score, encode=True):
        args = self.args
        if encode:
            scores = ordinal_encoding(get_subject_score(subject_list, score, args))
        else:
            scores = get_subject_score(subject_list, score, args)
        return scores

    def get_labels(self, subject_list, binary=True):
        information = self.get_sub_scores(subject_list, self.args.labels, encode=False)
        mapping = {'1': 1, '2': 0} if self.args.dataset == 'ABIDE' else {'0': 0, '1': 1, '2': 1, '3': 1}
        raw = [information[str(sid)] for sid in subject_list]
        unknown = set(raw) - mapping.keys()
        if unknown:
            raise ValueError(f'Unknown {self.args.dataset} diagnostic codes: {sorted(unknown)}')
        return np.asarray([mapping[v] if binary else int(v) for v in raw], dtype=np.int64)

    def get_phenotypic_data(self, subject_list, score_list):
        ph_dict = {}
        for score in score_list:
            information = self.get_sub_scores(subject_list, score, encode=False)
            values = [information[str(sid)] for sid in subject_list]
            ph_dict[score] = (np.asarray([parse_age(v) for v in values], dtype=np.float64)
                              if score == self.args.ages else np.asarray(values, dtype=str))
        # RPM retains raw categories and missing ages; VAE encoding is fitted per fold.
        ph_data = np.empty((len(subject_list), len(score_list)), dtype=object)
        for column, score in enumerate(score_list):
            ph_data[:, column] = ph_dict[score]
        return ph_dict, ph_data

    def build_manifest(self) -> dict[str, Any]:
        if self.ids is None:
            raise ValueError('Cannot build a data manifest without the cohort index')
        def digest(path):
            hasher = hashlib.sha256()
            with open(path, 'rb') as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                    hasher.update(chunk)
            return hasher.hexdigest()

        folder = Path(self.data_folder)
        files = [folder / 'id.txt', folder / 'Phenotypic_V1_0b_preprocessed1.csv']
        files.extend(Path(resolve_subject_file(self.args, sid, f'_{self.args.atlas}_correlation.mat'))
                     for sid in self.ids)
        root = Path(__file__).resolve().parents[1]
        return dict(schema=1, dataset=self.args.dataset, atlas=self.args.atlas,
                    subject_ids=self.ids.tolist(), variable=self.args.variable,
                    fc_preprocessing='Fisher-Z(arctanh), expected +/-1 diagonal -> 0; strict upper triangle',
                    constant_row_correlation='0 off diagonal, distance diagonal 0',
                    id_normalization='trim; ADHD numeric aliases compared at width 7; retain id.txt strings',
                    source_sha256={path.name: digest(path) for path in files},
                    code_sha256={name: digest(root / name) for name in
                                 ['utils/tools.py', 'utils/mydataloader.py']})

    def fetch_abide(self, derivatives):
        data_folder = self.args.data_folder
        num_subjects = self.args.num_subjects
        if self.ids is None:
            raise FileNotFoundError(f'Missing explicit cohort index: {data_folder}/id.txt')
        subject_ids = {int(sid): str(sid) for sid in self.ids}
        downloaded = datasets.fetch_abide_pcp(
            data_dir=data_folder, n_subjects=num_subjects, global_signal_regression=False,
            pipeline='cpac', band_pass_filtering=True, derivatives=derivatives,
            SUB_ID=list(subject_ids))
        rows = downloaded.phenotypic
        if {int(row['SUB_ID']) for row in rows} != set(subject_ids):
            raise ValueError('ABIDE downloads do not cover the explicit id.txt cohort')
        move_files_to_main_directory(data_folder)
        derivatives = [derivatives] if isinstance(derivatives, str) else derivatives
        for row in rows:
            subject = subject_ids[int(row['SUB_ID'])]
            for derivative in derivatives:
                extension = '.1D' if derivative.startswith('rois') else '.nii.gz'
                source = os.path.join(data_folder, f"{row['FILE_ID']}_{derivative}{extension}")
                target = os.path.join(data_folder, f'{subject}_{derivative}{extension}')
                if source != target:
                    shutil.move(source, target)

    def process_abide(self, kind='correlation'):
        self.ids = self.get_subject_IDs()
        time_series = self.get_timeseries(self.ids)
        connectivities = []
        for i in range(len(self.ids)):
            connectivities.append(self.calculate_connectivity(time_series[i], self.ids[i], kind=kind))
            print(f"subject_{self.ids[i]}'s {kind} connectivity has been calculated!")
        print("all finished!")
        connectivities = np.array(connectivities, dtype=np.float32)
        return connectivities

    def process_adhd200(self, kind='correlation', filter=True):
        data_folder = self.args.data_folder
        altas = self.args.atlas
        if filter:
            prefix = 'sfnwmrda'
        else:
            prefix = 'snwmrda'

        self.ids = self.get_subject_IDs()

        for id_ in self.ids:
            file_pattern = os.path.join(data_folder, f'*/{prefix}{id_}*rest_1_{altas}_TCs.1D')
            files = glob.glob(file_pattern)

            for file_name in files:
                replace_non_floats(file_name)
                shutil.move(file_name, os.path.join(data_folder, f'{id_}_rois_{altas}.1D'))
                print(f"{file_name} has processed!")

        time_series = self.get_timeseries(self.ids)
        connectivities = []
        for i in range(len(self.ids)):
            connectivities.append(self.calculate_connectivity(time_series[i], self.ids[i], kind=kind))

        connectivities = np.array(connectivities, dtype=np.float32)
        return connectivities

    def data_split(self, n_folds, val_ratio: float = 0.0):
        if self.features is None or self.labels is None:
            raise ValueError('Load aligned features and labels before splitting')
        if not 0.0 <= val_ratio < 1.0:
            raise ValueError('val_ratio must be in [0, 1)')
        strata = self.labels
        if self.args.dataset == 'ADHD':
            if self.ph_dict is None or self.args.sites not in self.ph_dict:
                raise ValueError('Load aligned site metadata before splitting ADHD')
            sites = np.asarray(self.ph_dict[self.args.sites], dtype=str)
            if sites.shape != self.labels.shape:
                raise ValueError('Site metadata and labels must have matching shapes')
            strata = np.asarray([f'{site}:{label}' for site, label in zip(sites, self.labels)])
            if np.unique(strata, return_counts=True)[1].min() < n_folds:
                raise ValueError('Each observed site/diagnosis group must contain at least n_folds subjects')
        skf = StratifiedKFold(n_splits=n_folds, random_state=self.seed, shuffle=True)
        if val_ratio == 0:
            # Compatibility mode: the held-out fold also drives validation.
            cv_splits = [(train_index, test_index.copy(), test_index)
                         for train_index, test_index in skf.split(self.features, strata)]
        else:
            cv_splits = []
            for train_index, test_index in skf.split(self.features, strata):
                train_index, val_index = train_test_split(train_index, test_size=val_ratio, random_state=self.seed,
                                                          stratify=strata[train_index])
                cv_splits.append((train_index, val_index, test_index))
        return cv_splits

    def save_tensor(self, tensor, name, save_folder):
        os.makedirs(save_folder, exist_ok=True)
        save_path = os.path.join(save_folder, name)
        torch.save(tensor, save_path)

    def load_tensor(self, load_path):
        tensor = torch.load(load_path)
        return tensor


if __name__ == "__main__":
    settings = OptInit(dataset="ABIDE", atlas="aal")
    settings.args.data_folder = rf"../data/{settings.args.dataset}_{settings.args.atlas}/"
    opt = settings.initialize()
    dl = MyDataloader(opt)
    y = dl.get_labels(dl.ids)
    ts = dl.get_timeseries(dl.ids)

