from math import log10
import numpy as np 
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
from scipy.special import softmax
import warnings



def PSNR(mse, peak=1.):
	return 10 * log10((peak ** 2) / mse)


class AverageMeter(object):
	"""Computes and stores the average and current value"""
	def __init__(self):
		self.reset()

	def reset(self):
		self.val = 0
		self.avg = 0
		self.sum = 0
		self.count = 0

	def update(self, val, n=1):
		self.val = val
		self.sum += val * n
		self.count += n
		self.avg = self.sum / self.count


def accuracy(preds, labels):
    """Return the number of correct predictions and the mean accuracy."""
    correct_prediction = np.equal(np.argmax(preds, 1), labels).astype(np.float32)
    return np.sum(correct_prediction), np.mean(correct_prediction)


def prf(preds, labels):
    ''' input: logits, labels  '''
    warnings.filterwarnings("ignore")
    pred_lab = np.argmax(preds, 1)
    p, r, f, s = precision_recall_fscore_support(labels, pred_lab, average='binary')
    return [p, r, f]


def auc(preds, labels, is_logit=True):
    """Patient (1) AUC; invalid labels/probabilities are explicit errors."""
    preds, labels = np.asarray(preds), np.asarray(labels)
    if labels.ndim != 1 or preds.shape != (len(labels), 2) or len(labels) == 0:
        raise ValueError('AUC requires logits/probabilities [N,2] and labels [N]')
    if not np.isfinite(preds).all() or not np.isfinite(labels).all():
        raise ValueError('Non-finite AUC inputs')
    if not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError('AUC requires both HC (0) and patient (1)')
    probabilities = softmax(preds, axis=1) if is_logit else preds
    if (probabilities < 0).any() or (probabilities > 1).any() or not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError('Invalid binary probabilities')
    return float(roc_auc_score(labels, probabilities[:, 1]))


def numeric_score(pred, gt):
    FP = np.float64(np.sum((pred == 1) & (gt == 0)))
    FN = np.float64(np.sum((pred == 0) & (gt == 1)))
    TP = np.float64(np.sum((pred == 1) & (gt == 1)))
    TN = np.float64(np.sum((pred == 0) & (gt == 0)))
    return FP, FN, TP, TN


def metrics(preds, labels):
    preds = np.argmax(preds, 1) 
    FP, FN, TP, TN = numeric_score(preds, labels)
    sensitivity = TP / (TP + FN + 1e-10)
    specificity = TN / (TN + FP + 1e-10)
    precision = TP / (TP + FP + 1e-10)
    recall = sensitivity
    F1 = 2 * precision * recall / (precision + recall + 1e-10)
    return sensitivity, specificity, F1






