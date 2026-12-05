import argparse
import random
import numpy as np
import torch


# Independent experiment profiles. Equal values are intentional starting points,
# not tuned dataset-specific optima. CLI arguments override the selected profile.
DATASET_PARAMETERS = {
    'ABIDE': dict(
        node_dim=500, img_depth=2, ph_depth=3, hidden=128, out=32,
        dropout=0.3, classifier_dropout=0.5, edge_drop=0.3, pool_ratios=0.8,
        smh=1.0, deg=1e-4, val=1e-2, seed=911, early_stop=50,
        early_stop_delta=1e-4, early_stop_warmup=40, vae_early_stop=100,
        lr=1e-3, vae_lr=1e-3, wd=5e-4, min_lr=1e-6,
        vae_epochs=3000, folds=10, print_freq=5, epoch=500, val_ratio=0.1,
        checkpoint_metric='loss', class_weight_power=0.5, label_smoothing=0.1,
        graph_topk=10, fc_skip=False, rpm_use_labels=True),
    'ADHD': dict(
        node_dim=500, img_depth=2, ph_depth=3, hidden=128, out=32,
        dropout=0.3, classifier_dropout=0.5, edge_drop=0.3, pool_ratios=0.8,
        smh=1, deg=0.1, val=1e-2, seed=911, early_stop=30,
        early_stop_delta=1e-4, early_stop_warmup=40, vae_early_stop=100,
        lr=1e-4, vae_lr=1e-3, wd=5e-4, min_lr=1e-6,
        vae_epochs=3000, folds=10, print_freq=5, epoch=500, val_ratio=0.1,
        checkpoint_metric='loss', class_weight_power=0.5, label_smoothing=0.1,
        graph_topk=10, fc_skip=False, rpm_use_labels=True),
}


def choose_dataset(dataset):
    data_dict = {}
    if dataset == "ABIDE":
        data_dict['num_subjects'] = 871
        data_dict['num_classes'] = 2
        data_dict['key'] = 'SUB_ID'
        data_dict['labels'] = 'DX_GROUP'
        data_dict['ages'] = 'AGE_AT_SCAN'
        data_dict['genders'] = 'SEX'
        data_dict['sites'] = 'SITE_ID'
        data_dict['variable'] = 'connectivity'
        data_dict['scores'] = [data_dict['sites'], data_dict['genders'], data_dict['ages']]
    elif dataset == "ADHD":
        data_dict['num_subjects'] = 582
        data_dict['num_classes'] = 2
        data_dict['key'] = 'ScanDir ID'
        data_dict['labels'] = 'DX'
        data_dict['ages'] = 'Age'
        data_dict['genders'] = 'Gender'
        data_dict['sites'] = 'Site'
        data_dict['variable'] = 'connectivity'
        data_dict['scores'] = [data_dict['sites'], data_dict['genders'], data_dict['ages']]
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    return data_dict


def choose_atlas(atlas):
    if atlas == 'aal':
        num_rois = 116
    elif atlas == 'ho':
        num_rois = 111
    else:
        raise ValueError(f"Unknown atlas: {atlas}")
    return atlas, num_rois


def parse_bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in {'true', '1', 'yes'}:
        return True
    if value.lower() in {'false', '0', 'no'}:
        return False
    raise argparse.ArgumentTypeError('Expected true/false or 1/0')


class OptInit:
    def __init__(self, model=None, dataset="ADHD", atlas="aal", argv=None):
        self.parser = argparse.ArgumentParser()
        self.parser.add_argument('--dataset', choices=['ABIDE', 'ADHD'], default=dataset)
        selector = argparse.ArgumentParser(add_help=False)
        selector.add_argument('--dataset', choices=['ABIDE', 'ADHD'], default=dataset)
        selected, _ = selector.parse_known_args(argv)
        parameters = DATASET_PARAMETERS[selected.dataset].copy()
        self.parser.add_argument('--data_folder', default=None)
        self.parser.add_argument('--train', type=parse_bool, default=True)
        self.parser.add_argument('--fold_id', type=int, nargs='+', default=None)
        self.parser.add_argument('--rfe_mode', choices=['within_fold', 'across_fold'], default='across_fold',
                                 help='within_fold: RFE on each training split; across_fold: share Top-K '
                                      'features by selection frequency across all folds')
        self.parser.add_argument('--val_ratio', type=float, default=parameters['val_ratio'],
                                 help='fraction of outer training fold for validation; 0 reuses the test fold')
        self.parser.add_argument('--epoch', type=int, default=parameters['epoch'],
                                 help='maximum training epochs')
        self.parser.add_argument('--ckpt_path', default=None,
                                 help='parent directory for training, existing run directory for evaluation')
        self.parser.add_argument('--checkpoint_metric', choices=['loss', 'cls_loss', 'acc', 'spe', 'auc'], default=parameters['checkpoint_metric'],
                                 help='validation metric used to choose the checkpoint (default: %(default)s)')
        self.parser.add_argument('--class_weight_power', type=float, default=parameters['class_weight_power'],
                                 help='ce loss weight: 0=ordinary CE, 1=balanced CE')
        self.parser.add_argument('--label_smoothing', type=float, default=parameters['label_smoothing'],
                                 help='label smoothing for CE; 0 uses standard cross entropy')
        self.parser.add_argument('--smh', type=float, default=float(parameters['smh']),
                                 help='graph smoothness loss coefficient')
        self.parser.add_argument('--graph_topk', type=int, default=parameters['graph_topk'],
                                 help='neighbors per node before symmetric union; 0 keeps the dense graph')
        self.parser.add_argument('--fc_skip', type=parse_bool, default=parameters['fc_skip'],
                                 help='enable the regularized FC-to-logits residual branch (default: %(default)s)')
        self.parser.add_argument('--rpm_use_labels', type=parse_bool, default=parameters['rpm_use_labels'],
                                 help='use training diagnoses for RPM; false uses phenotype matches only')
        self.parser.add_argument('--use_cpu', action='store_true')
        self.parser.add_argument('--gpu_id', type=int, default=0)
        self.parser.add_argument('--val_only', action='store_true')
        self.parser.add_argument('--log_save', type=parse_bool, default=False)
        configured = {action.dest for action in self.parser._actions}
        for name, default in parameters.items():
            if name not in configured:
                self.parser.add_argument('--' + name, type=type(default), default=default)
        args = self.parser.parse_args(argv)
        if atlas != 'aal':
            self.parser.error('The fixed experiment requires AAL116')
        if args.fold_id is not None and (len(set(args.fold_id)) != len(args.fold_id)
                                        or any(f < 0 or f >= args.folds for f in args.fold_id)):
            self.parser.error('--fold_id requires distinct indices from 0 to folds-1')
        if not 0.0 <= args.val_ratio < 1.0:
            self.parser.error('--val_ratio must be in [0, 1)')
        if args.epoch < 1:
            self.parser.error('--epoch must be positive')
        if args.gpu_id < 0:
            self.parser.error('--gpu_id must be nonnegative')
        if not 0.0 <= args.class_weight_power <= 1.0:
            self.parser.error('--class_weight_power must be between 0 and 1')
        if not 0.0 <= args.label_smoothing <= 1.0:
            self.parser.error('--label_smoothing must be between 0 and 1')
        if args.graph_topk < 0:
            self.parser.error('--graph_topk must be nonnegative')
        if args.folds != 10:
            self.parser.error('The fixed experiment requires --folds 10')
        for name in ('node_dim', 'hidden', 'out', 'img_depth', 'ph_depth', 'vae_epochs',
                     'early_stop', 'vae_early_stop', 'print_freq'):
            if getattr(args, name) < 1:
                self.parser.error('--' + name + ' must be positive')
        for name in ('dropout', 'classifier_dropout', 'edge_drop'):
            if not 0 <= getattr(args, name) < 1:
                self.parser.error('--' + name + ' must be in [0, 1)')
        if not 0 < args.pool_ratios < 1:
            self.parser.error('--pool_ratios must be in (0, 1)')
        if args.lr <= 0 or args.vae_lr <= 0 or not 0 <= args.min_lr <= args.lr:
            self.parser.error('Learning rates require lr > 0, vae_lr > 0 and 0 <= min_lr <= lr')
        for name in ('wd', 'smh', 'deg', 'val', 'early_stop_delta', 'early_stop_warmup'):
            if getattr(args, name) < 0:
                self.parser.error('--' + name + ' must be nonnegative')
        args.__dict__.update(choose_dataset(args.dataset))
        args.__dict__.update(atlas=atlas, num_rois=116, model=model or 'MM_GTUNets')
        args.data_folder = args.data_folder or f'data/{args.dataset}_{atlas}'
        args.ckpt_path = args.ckpt_path or f'save_model/{args.model}_{args.dataset}_{atlas}'
        args.device = torch.device('cpu' if args.use_cpu or not torch.cuda.is_available()
                                   else f'cuda:{args.gpu_id}')
        self.args = args

    def print_args(self):
        print("==========       CONFIG      =============")
        for arg, content in self.args.__dict__.items():
            print("{}:{}".format(arg, content))
        print("==========     CONFIG END    =============")
        print("\n")
        phase = 'train' if self.args.train == 1 else 'eval'
        print('===> Phase is {}.'.format(phase), flush=True)

    def initialize(self):
        self.set_seed(self.args.seed)
        return self.args

    def set_seed(self, seed=0):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
