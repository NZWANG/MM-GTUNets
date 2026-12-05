import os
import time
import datetime
import csv
import json
import numpy as np
import torch
from opt import OptInit
from utils.tools import (EarlyStopping, PhenotypePreprocessor, precompute_fold_feature_indices,
                         check_gradients, validate_fold_checkpoint, save_fold_result, save_cv_result, cal_feature_sim,
                         phenotype_classification_counts)
from utils.metrics import accuracy, auc, metrics
from utils.mydataloader import MyDataloader
from model.mm_gtunets import MM_GTUNets
from model.rp_graph import create_reward_penalty_graph


def create_training_directory(parent):
    os.makedirs(parent, exist_ok=True)
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    name = stamp
    suffix = 1
    while True:
        path = os.path.join(parent, name)
        try:
            os.mkdir(path)
        except FileExistsError:
            name = f'{stamp}_{suffix:02d}'
            suffix += 1
        else:
            return path


def train(log_handle):
    print("  Number of training samples %d" % len(train_ind))
    print("  Number of validation samples %d" % len(val_ind))
    print("  Start training...", flush=True)
    has_validation = len(val_ind) > 0
    if opt.val_ratio == 0:
        print('  val_ratio=0: using the test fold for validation, checkpoint selection and early stopping.',
              flush=True)
    if not has_validation:
        print(f"  No validation split: train for {opt.epoch} epochs and save the final checkpoint.", flush=True)
    rpm_print_interval = 5
    checkpoint_metric = opt.checkpoint_metric
    best_key = None
    best = None
    log_writer = None
    epochs_run = 0
    with torch.no_grad():
        clean_similarity = cal_feature_sim(torch.cat((x, model.vae.encode_mean(ph_features)), dim=1))
    for epoch in range(opt.epoch):
        epochs_run = epoch + 1
        model.train()
        optimizer.zero_grad(set_to_none=True)
        outputs, graph_loss = model(x, ph_features, affinity_graphs)
        graph_before = model.build_population_graph(clean_similarity, model.rp_graph.detach())
        cls_loss = train_loss_fn(outputs[train_ind], labels[train_ind])
        loss = cls_loss + graph_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Fold {fold}, epoch {epoch}: non-finite training loss")
        loss.backward()
        check_gradients(model)
        optimizer.step()
        outputs_train = outputs[train_ind].detach().cpu().numpy()
        train_cls_loss = float(cls_loss.detach())
        train_terms = {name: float(value.detach()) for name, value in model.loss_terms.items()}

        model.eval()
        with torch.inference_mode():
            outputs, graph_loss = model(x, ph_features, affinity_graphs)
            train_eval_cls_loss = float(loss_fn(outputs[train_ind], labels[train_ind]))
            train_eval_loss = train_eval_cls_loss + float(graph_loss)
            if has_validation:
                val_cls_loss = float(loss_fn(outputs[val_ind], labels[val_ind]))
                loss_val = val_cls_loss + float(graph_loss)
        if has_validation and not np.isfinite(loss_val):
            raise FloatingPointError(f"Fold {fold}, epoch {epoch}: non-finite validation loss")
        log_values = dict(epoch=epoch, lr=optimizer.param_groups[0]['lr'])
        graph_statistics = model.graph_statistics(graph_before)
        log_values.update({'graph/' + name: value for name, value in graph_statistics.items()})
        modality_weights = model.modality_statistics()
        log_values.update({'modality/' + name: value for name, value in modality_weights.items()})
        phases = [
                ('train', outputs_train, train_ind, float(loss.detach()), train_cls_loss, train_terms),
                ('train_eval', outputs[train_ind].cpu().numpy(), train_ind,
                 train_eval_loss, train_eval_cls_loss, model.loss_terms)]
        if has_validation:
            phases.append(('val', outputs[val_ind].cpu().numpy(), val_ind,
                           loss_val, val_cls_loss, model.loss_terms))
        for phase, logits, indices, total, classification, terms in phases:
            _, acc = accuracy(logits, y[indices])
            sen, spe, _ = metrics(logits, y[indices])
            probabilities = torch.as_tensor(logits).softmax(dim=1)[:, 1]
            values = dict(loss=total, cls_loss=classification, acc=float(acc), auc=auc(logits, y[indices]),
                          sen=float(sen), spe=float(spe),
                          prob_patient_mean=float(probabilities.mean()),
                          prob_patient_min=float(probabilities.min()), prob_patient_max=float(probabilities.max()),
                          pred_patient_ratio=float(np.mean(logits.argmax(axis=1) == 1)))
            values.update({name: float(value) for name, value in terms.items()})
            log_values.update({phase + '/' + name: value for name, value in values.items()})
        if log_writer is None:
            log_writer = csv.DictWriter(log_handle, fieldnames=list(log_values))
            log_writer.writeheader()
        log_writer.writerow(log_values)
        log_handle.flush()
        if writer is not None:
            for name, value in log_values.items():
                if name != 'epoch':
                    writer.add_scalar(name, value, epoch)
        if epoch % opt.print_freq == 0:
            for phase in (('train', 'val') if has_validation else ('train',)):
                print(f"Epoch: {epoch:03d},\tlr: {log_values['lr']:.7f},\t"
                      f"{phase} loss: {log_values[phase + '/loss']:.5f} "
                      f"(cls={log_values[phase + '/cls_loss']:.5f} + "
                      f"graph={log_values[phase + '/graph']:.5f}),\t"
                      f"{phase} acc: {log_values[phase + '/acc']:.5f},\t"
                      f"{phase} sen: {log_values[phase + '/sen']:.5f},\t"
                      f"{phase} spec: {log_values[phase + '/spe']:.5f},\t"
                      f"{phase} auc: {log_values[phase + '/auc']:.5f}", flush=True)
        if epoch % rpm_print_interval == 0:
            print("  RPM: " + "; ".join(
                f"{name}: alpha={graph_statistics[name + '/alpha']:.4f}, "
                f"beta(R/P/M)=({graph_statistics[name + '/beta_R']:.4f}/"
                f"{graph_statistics[name + '/beta_P']:.4f}/{graph_statistics[name + '/beta_M']:.4f})"
                for name in opt.scores), flush=True)
            print(f"  Modality: imaging={modality_weights['img_weight']:.8e}, "
                  f"non-imaging={modality_weights['ph_weight']:.8e}", flush=True)
            print("  Non-imaging attributes (RPM alpha): " + ", ".join(
                f"{name}={graph_statistics[name + '/alpha']:.8e}"
                for name in opt.scores), flush=True)
        if has_validation:
            scores = {'loss': loss_val, 'cls_loss': val_cls_loss, 'acc': log_values['val/acc'],
                      'spe': log_values['val/spe'], 'auc': log_values['val/auc']}
            score = float(scores[checkpoint_metric])
            key = (-score if checkpoint_metric in ('loss', 'cls_loss') else score, -loss_val)
            if best_key is None or key > best_key:
                best_key = key
                best = dict(best_epoch=epoch, best_val_loss=loss_val,
                            checkpoint_metric=checkpoint_metric, checkpoint_score=score)
                torch.save(dict(model_state_dict=model.state_dict(),
                                training=dict(best, epochs_run=epochs_run), **fold_state), fold_model_path)
                print(f"Epoch:{epoch} \u2714 Saved model to:{fold_model_path}", flush=True)
        scheduler.step()
        if has_validation:
            early_stopping(score if checkpoint_metric in ('loss', 'cls_loss') else -score, model)
            if epoch < opt.early_stop_warmup:
                early_stopping.counter = 0
                early_stopping.early_stop = False
            if early_stopping.early_stop:
                print(f"Early stopping at epoch {epoch} (val {checkpoint_metric}, patience: {opt.early_stop})")
                break
    if not has_validation:
        best = dict(best_epoch=epochs_run - 1, best_val_loss=None,
                    checkpoint_metric='last_epoch', checkpoint_score=None)
        torch.save(dict(model_state_dict=model.state_dict(),
                        training=dict(best, epochs_run=epochs_run), **fold_state), fold_model_path)
        print(f"Epoch:{epochs_run - 1} \u2714 Saved final model to:{fold_model_path}", flush=True)
    if best is None:
        raise RuntimeError(f'Fold {fold}: no checkpoint was selected')
    if has_validation:
        print(f"\n => Fold {fold} selected epoch {best['best_epoch']} by val {checkpoint_metric} "
              f"{best['checkpoint_score']:.5f}\n")
    else:
        print(f"\n => Fold {fold} saved final epoch {best['best_epoch']} (fixed training budget)\n")
    return dict(best, epochs_run=epochs_run)


def evaluate():
    if opt.val_only and len(val_ind) == 0:
        raise ValueError('--val_only is unavailable for a checkpoint without a validation split')
    if opt.val_only:
        print(f"  Number of validation samples {len(val_ind)}")
        print("  Start validation...")
    else:
        print(f"  Number of testing samples {len(test_ind)}")
        print("  Start testing...")
    if checkpoint.get('representation_mode') is not None:
        raise ValueError('Checkpoint uses an unsupported model representation')
    if checkpoint.get('use_raw_phenotype'):
        model.enable_concat_phenotype()
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.freeze_vae()
    model.eval()
    with torch.inference_mode():
        outputs, graph_loss = model(x, ph_features, affinity_graphs)
        if not torch.isfinite(outputs).all() or not torch.isfinite(graph_loss):
            raise FloatingPointError(f"Fold {fold}: non-finite evaluation output")
        logits = outputs.cpu().numpy()
        partitions = dict(train=train_ind)
        if len(val_ind):
            partitions['val'] = val_ind
        if not opt.val_only:
            partitions['test'] = test_ind
        fold_metrics = {}
        for name, indices in partitions.items():
            _, acc = accuracy(logits[indices], y[indices])
            sen, spe, f1 = metrics(logits[indices], y[indices])
            cls_loss = float(loss_fn(outputs[indices], labels[indices]))
            fold_metrics[name] = dict(ACC=float(acc), SEN=float(sen), SPE=float(spe),
                                     AUC=auc(logits[indices], y[indices]), F1=float(f1),
                                     cls_loss=cls_loss, total_loss=cls_loss + float(graph_loss),
                                     **{key: float(value) for key, value in model.loss_terms.items()})
    partition = 'val' if opt.val_only else 'test'
    scores = fold_metrics[partition]
    phenotype_breakdown = phenotype_classification_counts(
        logits, y, partitions[partition], ph_dict, opt)
    modality_weights = model.modality_statistics()
    print(f"  Fold {fold} {partition} accuracy {scores['ACC']:.5f}, AUC {scores['AUC']:.5f}")
    records = save_fold_result(result_dir, fold, fold_metrics, checkpoint['training'],
                               logits, y, test_ind, dl.ids, opt.val_only,
                               phenotype_breakdown=phenotype_breakdown, modality_weights=modality_weights)
    return dict(fold=fold, metrics=fold_metrics[partition], phenotype_breakdown=phenotype_breakdown,
                modality_weights=modality_weights), records


if __name__ == "__main__":
    settings = OptInit(model="MM_GTUNets", dataset="ABIDE", atlas="aal")
    opt = settings.initialize()
    config_names = ['dataset', 'atlas', 'scores', 'node_dim', 'hidden', 'out', 'img_depth', 'ph_depth',
                    'dropout', 'edge_drop', 'pool_ratios', 'smh', 'deg', 'val', 'seed', 'folds',
                    'lr', 'vae_lr', 'wd', 'epoch', 'vae_epochs', 'early_stop', 'val_ratio',
                    'classifier_dropout', 'label_smoothing', 'checkpoint_metric', 'early_stop_delta', 'early_stop_warmup',
                    'vae_early_stop', 'min_lr',
                    'class_weight_power', 'graph_topk', 'fc_skip', 'rpm_use_labels', 'print_freq', 'rfe_mode']
    selected_folds = list(range(opt.folds)) if opt.fold_id is None else opt.fold_id
    if opt.train:
        opt.ckpt_path = create_training_directory(opt.ckpt_path)
    else:
        checkpoint = torch.load(os.path.join(opt.ckpt_path, f'fold{selected_folds[0]}.pth'),
                                map_location='cpu', weights_only=True)
        saved_config = checkpoint.get('config', {})
        if any(saved_config.get(name) != getattr(opt, name) for name in ('dataset', 'atlas')):
            raise ValueError('Checkpoint dataset or atlas mismatch')
        for name in config_names:
            if name in saved_config:
                setattr(opt, name, saved_config[name])
        opt.classifier_dropout = saved_config.get('classifier_dropout', 0.0)
        opt.label_smoothing = saved_config.get('label_smoothing', 0.0)
        # Old checkpoints retain their original architecture and graph protocol.
        for name, default in dict(class_weight_power=1.0, graph_topk=0,
                                  fc_skip=False, rpm_use_labels=True, rfe_mode='within_fold').items():
            setattr(opt, name, saved_config.get(name, default))
    settings.print_args()
    dl = MyDataloader(opt)
    raw_x, y, ph_dict, ph_data = dl.load_data(save=False)
    if dl.ids is None:
        raise ValueError('Missing subject IDs')
    labels = torch.as_tensor(y, dtype=torch.long, device=opt.device)
    n_folds = opt.folds
    cv_splits = dl.data_split(n_folds, val_ratio=opt.val_ratio) if opt.train else []
    result_dir = create_training_directory(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'))
    print(f'Results directory: {result_dir}', flush=True)
    results, predictions = [], []
    config = {name: getattr(opt, name) for name in config_names if hasattr(opt, name)}

    if opt.train:
        fold_feature_indices = precompute_fold_feature_indices(
            raw_x, y, cv_splits, opt.node_dim, fold_ids=selected_folds, mode=opt.rfe_mode,
            sites=ph_dict.get(opt.sites), random_state=opt.seed)
        rfe_state = dict(mode=opt.rfe_mode, node_dim=opt.node_dim, seed=opt.seed,
                         source_folds=list(range(n_folds)) if opt.rfe_mode == 'across_fold' else selected_folds,
                         fold_indices={str(fold): indices.tolist()
                                       for fold, indices in fold_feature_indices.items()})
        with open(os.path.join(opt.ckpt_path, 'rfe_indices.json'), 'w', encoding='utf-8') as handle:
            json.dump(rfe_state, handle, indent=2)

    for fold in selected_folds:
        print("\n========================== Fold {} ==========================".format(fold))
        settings.set_seed(opt.seed)
        fold_model_path = os.path.join(opt.ckpt_path, f"fold{fold}.pth")
        writer = None
        if opt.train:
            if (os.path.exists(fold_model_path)
                    or os.path.exists(os.path.join(opt.ckpt_path, f"fold{fold}_pretrain.pth"))):
                raise FileExistsError(f"Refusing to overwrite fold {fold}; use a new checkpoint directory")
            train_ind, val_ind, test_ind = cv_splits[fold]
            rfe_indices = fold_feature_indices[fold]
            x = torch.as_tensor(raw_x[:, rfe_indices], dtype=torch.float32)
            preprocessing = PhenotypePreprocessor(opt.scores, opt.ages).fit(ph_dict, train_ind)
            fold_state = dict(fold=fold, config=config, data_manifest=dl.manifest,
                              subject_ids=dl.ids.tolist(), rfe_indices=rfe_indices.tolist(),
                              preprocess=preprocessing.to_dict(),
                              split=[idx.tolist() for idx in (train_ind, val_ind, test_ind)],
                              use_raw_phenotype=True)
        else:
            checkpoint = torch.load(fold_model_path, map_location='cpu', weights_only=True)
            fold_config = {name: config[name] for name in checkpoint.get('config', {}) if name in config}
            validate_fold_checkpoint(checkpoint, fold, fold_config, dl.manifest, dl.ids)
            train_ind, val_ind, test_ind = [np.asarray(idx, dtype=int) for idx in checkpoint['split']]
            if opt.val_ratio == 0 and len(val_ind) == 0:
                # Legacy no-validation checkpoints keep their saved weights;
                # expose the test fold as validation for compatible evaluation.
                val_ind = test_ind.copy()
            x = torch.as_tensor(raw_x[:, checkpoint['rfe_indices']], dtype=torch.float32)
            preprocessing = PhenotypePreprocessor.from_dict(checkpoint['preprocess'])

        ph_features = torch.as_tensor(preprocessing.transform(ph_dict), dtype=torch.float32, device=opt.device)
        opt.vae_input_dim = ph_features.shape[1]
        x = x.to(opt.device)
        affinity_graphs = torch.as_tensor(
            create_reward_penalty_graph(ph_dict, y, train_ind, val_ind, test_ind, opt), device=opt.device)
        model = MM_GTUNets(opt, fold).to(opt.device)
        loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=opt.label_smoothing)
        if opt.train:
            train_loss_fn = loss_fn
            if opt.dataset == 'ADHD' and opt.class_weight_power > 0:
                class_counts = torch.bincount(labels[train_ind], minlength=2)
                if (class_counts == 0).any():
                    raise ValueError(f'Fold {fold}: ADHD training requires both HC and ADHD samples')
                class_weights = (len(train_ind) / (2 * class_counts.float())).pow(opt.class_weight_power)
                train_loss_fn = torch.nn.CrossEntropyLoss(
                    weight=class_weights, label_smoothing=opt.label_smoothing)
                print(f'  Training class weights (power={opt.class_weight_power:g}): HC={class_weights[0].item():.5f}, '
                      f'ADHD={class_weights[1].item():.5f}', flush=True)
            else:
                print(f'  Training cross entropy: unweighted, label_smoothing={opt.label_smoothing:g}', flush=True)
            if opt.device.type == 'cuda':
                torch.cuda.synchronize(opt.device)
            start = time.perf_counter()
            vae_stats = model.train_vae(ph_features, train_ind)
            model.enable_end_to_end_training()
            optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                         lr=opt.lr, weight_decay=opt.wd)
            early_stopping = (EarlyStopping(patience=opt.early_stop, delta=opt.early_stop_delta)
                              if len(val_ind) else None)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=opt.epoch, eta_min=opt.min_lr)
            if opt.log_save:
                from tensorboardX import SummaryWriter
                writer = SummaryWriter(os.path.join(opt.ckpt_path, 'log', str(fold)))
            try:
                with open(os.path.join(opt.ckpt_path, f'fold{fold}_train_log.csv'),
                          'w', encoding='utf-8', newline='') as log_handle:
                    training = train(log_handle)
            finally:
                if writer is not None:
                    writer.close()
            if opt.device.type == 'cuda':
                torch.cuda.synchronize(opt.device)
            training.update(elapsed_seconds=time.perf_counter() - start, vae=vae_stats)
            print(f"Total training time of {fold}-fold data: {training['elapsed_seconds']:.5f} s\n")
            checkpoint = torch.load(fold_model_path, map_location='cpu', weights_only=True)
            checkpoint['training'] = training
            torch.save(checkpoint, fold_model_path)
            print(f"\u2714 Saved checkpoint training metadata to:{fold_model_path}", flush=True)
        result, records = evaluate()
        results.append(result)
        predictions.extend(records)

    print("\n========================== Finish ==========================")
    save_cv_result(result_dir, results, predictions, len(y), 'val' if opt.val_only else 'test')
