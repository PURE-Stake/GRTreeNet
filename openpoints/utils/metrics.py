from math import log10
import numpy as np
import torch
from sklearn.metrics import confusion_matrix
import logging


def PSNR(mse, peak=1.):
    return 10 * log10((peak ** 2) / mse)


class SegMetric:
    def __init__(self, values=0.):
        assert isinstance(values, dict)
        self.miou = values.miou
        self.oa = values.get('oa', None) 
        self.miou = values.miou
        self.miou = values.miou


    def better_than(self, other):
        if self.acc > other.acc:
            return True
        else:
            return False

    def state_dict(self):
        _dict = dict()
        _dict['acc'] = self.acc
        return _dict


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


class ConfusionMatrix:
    """Accumulate a confusion matrix for a classification task.
    ignore_index only supports index <0, or > num_classes 
    """

    def __init__(self, num_classes, ignore_index=None):
        self.value = 0
        self.num_classes = num_classes
        self.virtual_num_classes = num_classes + 1 if ignore_index is not None else num_classes
        self.ignore_index = ignore_index

    @torch.no_grad()
    def update(self, pred, true): 
        """Update the confusion matrix with the given predictions."""
        true = true.flatten()
        pred = pred.flatten()
        if self.ignore_index is not None:
            if (true == self.ignore_index).sum() > 0:
                pred[true == self.ignore_index] = self.virtual_num_classes -1
                true[true == self.ignore_index] = self.virtual_num_classes -1
        unique_mapping = true.flatten() * self.virtual_num_classes + pred.flatten()
        bins = torch.bincount(unique_mapping, minlength=self.virtual_num_classes**2)
        self.value += bins.view(self.virtual_num_classes, self.virtual_num_classes)[:self.num_classes, :self.num_classes]

    def reset(self):
        """Reset all accumulated values."""
        self.value = 0

    @property
    def tp(self):
        """Get the true positive samples per-class."""
        return self.value.diag()
    
    @property
    def actual(self):
        """Get the false negative samples per-class."""
        return self.value.sum(dim=1)

    @property
    def predicted(self):
        """Get the false negative samples per-class."""
        return self.value.sum(dim=0)
    
    @property
    def fn(self):
        """Get the false negative samples per-class."""
        return self.actual - self.tp

    @property
    def fp(self):
        """Get the false positive samples per-class."""
        return self.predicted - self.tp

    @property
    def tn(self):
        """Get the true negative samples per-class."""
        actual = self.actual
        predicted = self.predicted
        return actual.sum() + self.tp - (actual + predicted)

    @property
    def count(self):  # a.k.a. actual positive class
        """Get the number of samples per-class."""
        # return self.tp + self.fn
        return self.value.sum(dim=1)

    @property
    def frequency(self):
        """Get the per-class frequency."""
        # we avoid dividing by zero using: max(denomenator, 1)
        # return self.count / self.total.clamp(min=1)
        count = self.value.sum(dim=1)
        return count / count.sum().clamp(min=1)

    @property
    def total(self):
        """Get the total number of samples."""
        return self.value.sum()

    @property
    def overall_accuray(self):
        return self.tp.sum() / self.total

    @property
    def union(self):
        return self.value.sum(dim=0) + self.value.sum(dim=1) - self.value.diag()

    def all_acc(self):
        return self.cal_acc(self.tp, self.count)

    @staticmethod
    def cal_acc(tp, count):
        acc_per_cls = tp / count.clamp(min=1) * 100
        over_all_acc = tp.sum() / count.sum() * 100
        macc = torch.mean(acc_per_cls)  # class accuracy
        return macc.item(), over_all_acc.item(), acc_per_cls.cpu().numpy()

    @staticmethod
    def print_acc(accs):
        out = '\n    Class  ' + '   Acc  '
        for i, values in enumerate(accs):
            out += '\n' + str(i).rjust(8) + f'{values.item():.2f}'.rjust(8)
        out += '\n' + '-' * 20
        out += '\n' + '   Mean  ' + f'{torch.mean(accs).item():.2f}'.rjust(8)
        logging.info(out)

    def all_metrics(self):
        tp, fp, fn = self.tp, self.fp, self.fn,  
  
        iou_per_cls = tp / (tp + fp + fn).clamp(min=1) * 100
        acc_per_cls = tp / self.count.clamp(min=1) * 100
        over_all_acc = tp.sum() / self.total * 100

        miou = torch.mean(iou_per_cls)
        macc = torch.mean(acc_per_cls)  # class accuracy
        return miou.item(), macc.item(), over_all_acc.item(), iou_per_cls.cpu().numpy(), acc_per_cls.cpu().numpy()


def get_mious(tp, union, count):
    iou_per_cls = (tp + 1e-10) / (union + 1e-10) * 100
    acc_per_cls = (tp + 1e-10) / (count + 1e-10) * 100 
    over_all_acc = tp.sum() / count.sum() * 100

    miou = torch.mean(iou_per_cls)
    macc = torch.mean(acc_per_cls)  # class accuracy
    return miou.item(), macc.item(), over_all_acc.item(), iou_per_cls.cpu().numpy(), acc_per_cls.cpu().numpy()


def partnet_metrics(num_classes, num_parts, objects, preds, targets):
    """

    Args:
        num_classes:
        num_parts:
        objects: [int]
        preds:[(num_parts,num_points)]
        targets: [(num_points)]

    Returns:

    """
    shape_iou_tot = [0.0] * num_classes
    shape_iou_cnt = [0] * num_classes
    part_intersect = [np.zeros((num_parts[o_l]), dtype=np.float32) for o_l in range(num_classes)]
    part_union = [np.zeros((num_parts[o_l]), dtype=np.float32) + 1e-6 for o_l in range(num_classes)]

    for obj, cur_pred, cur_gt in zip(objects, preds, targets):
        cur_num_parts = num_parts[obj]
        cur_pred = np.argmax(cur_pred[1:, :], axis=0) + 1
        cur_pred[cur_gt == 0] = 0
        cur_shape_iou_tot = 0.0
        cur_shape_iou_cnt = 0
        for j in range(1, cur_num_parts):
            cur_gt_mask = (cur_gt == j)
            cur_pred_mask = (cur_pred == j)

            has_gt = (np.sum(cur_gt_mask) > 0)
            has_pred = (np.sum(cur_pred_mask) > 0)

            if has_gt or has_pred:
                intersect = np.sum(cur_gt_mask & cur_pred_mask)
                union = np.sum(cur_gt_mask | cur_pred_mask)
                iou = intersect / union

                cur_shape_iou_tot += iou
                cur_shape_iou_cnt += 1

                part_intersect[obj][j] += intersect
                part_union[obj][j] += union
        if cur_shape_iou_cnt > 0:
            cur_shape_miou = cur_shape_iou_tot / cur_shape_iou_cnt
            shape_iou_tot[obj] += cur_shape_miou
            shape_iou_cnt[obj] += 1

    msIoU = [shape_iou_tot[o_l] / shape_iou_cnt[o_l] for o_l in range(num_classes)]
    part_iou = [np.divide(part_intersect[o_l][1:], part_union[o_l][1:]) for o_l in range(num_classes)]
    mpIoU = [np.mean(part_iou[o_l]) for o_l in range(num_classes)]

    # Print instance mean
    mmsIoU = np.mean(np.array(msIoU))
    mmpIoU = np.mean(mpIoU)

    return msIoU, mpIoU, mmsIoU, mmpIoU


def IoU_from_confusions(confusions):
    """
    Computes IoU from confusion matrices.
    :param confusions: ([..., n_c, n_c] np.int32). Can be any dimension, the confusion matrices should be described by
    the last axes. n_c = number of classes
    :param ignore_unclassified: (bool). True if the the first class should be ignored in the results
    :return: ([..., n_c] np.float32) IoU score
    """

    # Compute TP, FP, FN. This assume that the second to last axis counts the truths (like the first axis of a
    # confusion matrix), and that the last axis counts the predictions (like the second axis of a confusion matrix)
    TP = np.diagonal(confusions, axis1=-2, axis2=-1)
    TP_plus_FN = np.sum(confusions, axis=-1)
    TP_plus_FP = np.sum(confusions, axis=-2)

    # Compute IoU
    IoU = TP / (TP_plus_FP + TP_plus_FN - TP + 1e-6)

    # Compute miou with only the actual classes
    mask = TP_plus_FN < 1e-3
    counts = np.sum(1 - mask, axis=-1, keepdims=True)
    miou = np.sum(IoU, axis=-1, keepdims=True) / (counts + 1e-6)

    # If class is absent, place miou in place of 0 IoU to get the actual mean later
    IoU += mask * miou

    return IoU


def shapenetpart_metrics(num_classes, num_parts, objects, preds, targets, masks):
    """
    Args:
        num_classes:
        num_parts:
        objects: [int]
        preds:[(num_parts,num_points)]
        targets: [(num_points)]
        masks: [(num_points)]
    """
    total_correct = 0.0
    total_seen = 0.0
    Confs = []
    for obj, cur_pred, cur_gt, cur_mask in zip(objects, preds, targets, masks):
        obj = int(obj)
        cur_num_parts = num_parts[obj]
        cur_pred = np.argmax(cur_pred, axis=0)
        cur_pred = cur_pred[cur_mask]
        cur_gt = cur_gt[cur_mask]
        correct = np.sum(cur_pred == cur_gt)
        total_correct += correct
        total_seen += cur_pred.shape[0]
        parts = [j for j in range(cur_num_parts)]
        Confs += [confusion_matrix(cur_gt, cur_pred, labels=parts)]

    Confs = np.array(Confs)
    obj_mious = []
    objects = np.asarray(objects)
    for l in range(num_classes):
        obj_inds = np.where(objects == l)[0]
        obj_confs = np.stack(Confs[obj_inds])
        obj_IoUs = IoU_from_confusions(obj_confs)
        obj_mious += [np.mean(obj_IoUs, axis=-1)]

    objs_average = [np.mean(mious) for mious in obj_mious]
    instance_average = np.mean(np.hstack(obj_mious))
    class_average = np.mean(objs_average)
    acc = total_correct / total_seen

    print('Objs | Inst | Air  Bag  Cap  Car  Cha  Ear  Gui  Kni  Lam  Lap  Mot  Mug  Pis  Roc  Ska  Tab')
    print('-----|------|--------------------------------------------------------------------------------')

    s = '{:4.1f} | {:4.1f} | '.format(100 * class_average, 100 * instance_average)
    for Amiou in objs_average:
        s += '{:4.1f} '.format(100 * Amiou)
    print(s + '\n')
    return acc, objs_average, class_average, instance_average

# Translated comment.
import torch.nn as nn

class MetricBase(nn.Module):
    def __init__(self, num_classes, ignore_index=None, metric='iou'):
        super().__init__()
        self.cm = ConfusionMatrix(num_classes, ignore_index)
        self.metric = metric          # 'iou'|'acc'|'pre'|'rec'|'f1'

    @torch.no_grad()
    def forward(self, pred, true):
        self.cm.update(pred, true)
        tp, fp, fn = self.cm.tp, self.cm.fp, self.cm.fn
        if self.metric == 'iou':
            return (tp / (tp + fp + fn).clamp(min=1)).mean()
        if self.metric == 'acc':
            return self.cm.overall_accuray
        if self.metric == 'pre':
            return (tp / (tp + fp).clamp(min=1)).mean()
        if self.metric == 'rec':
            return (tp / (tp + fn).clamp(min=1)).mean()
        if self.metric == 'f1':
            pre = tp / (tp + fp).clamp(min=1)
            rec = tp / (tp + fn).clamp(min=1)
            return (2 * pre * rec / (pre + rec).clamp(min=1e-6)).mean()


class IoU(MetricBase):
    def __init__(self, num_classes, ignore_index=None):
        super().__init__(num_classes, ignore_index, 'iou')


class Accuracy(MetricBase):
    def __init__(self, num_classes, ignore_index=None):
        super().__init__(num_classes, ignore_index, 'acc')


class Precision(MetricBase):
    def __init__(self, num_classes, ignore_index=None):
        super().__init__(num_classes, ignore_index, 'pre')


class Recall(MetricBase):
    def __init__(self, num_classes, ignore_index=None):
        super().__init__(num_classes, ignore_index, 'rec')


class F1Score(MetricBase):
    def __init__(self, num_classes, ignore_index=None):
        super().__init__(num_classes, ignore_index, 'f1')

# Translated comment.
def tree_instance_recall(pred, label, min_ratio=0.7):
    """
    Translated documentation.
    Translated documentation.
    """
    inst_ids = torch.unique(label[label != 0])
    tp = 0
    for i in inst_ids:
        mask_l = (label == i) # Translated comment.
        if mask_l.sum() == 0:
            continue
        mask_p = (pred == i) # Translated comment.
        ratio  = (mask_p & mask_l).sum().float() / mask_l.sum().float()
        if ratio >= min_ratio:
            tp += 1
    fn = len(inst_ids) - tp
    return tp, fn


# Translated comment.
def boundary_iou(pred, label, mask_id=1, radius=2):
    """
    Translated documentation.
    Translated documentation.
    Translated documentation.
    """
    import numpy as np
    from scipy.ndimage import binary_dilation
    pred = pred.cpu().numpy().astype(bool)
    label = label.cpu().numpy().astype(bool)

# Translated comment.
    pred_m = (pred == mask_id)
    label_m = (label == mask_id)

# Translated comment.
    pred_d  = binary_dilation(pred_m,  iterations=radius)
    label_d = binary_dilation(label_m, iterations=radius)
    bd_pred  = pred_d  & ~pred_m
    bd_label = label_d & ~label_m

    inter = np.logical_and(bd_pred, bd_label).sum()
    union = np.logical_or(bd_pred, bd_label).sum()
    return inter / (union + 1e-8)


# Translated comment.

class DetailedSegMetrics:
    """
    Translated documentation.
    
    Translated documentation.
    Translated documentation.
    Translated documentation.
    Translated documentation.
    """
    
    def __init__(self, num_classes=3, class_names=None):
        self.num_classes = num_classes
        self.class_names = class_names or ['trunk', 'crown', 'ground']
        self.reset()
    
    def reset(self):
        """Translated documentation."""
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self.per_class_correct = np.zeros(self.num_classes, dtype=np.int64)
        self.per_class_total = np.zeros(self.num_classes, dtype=np.int64)
        self.boundary_tp = np.zeros(self.num_classes, dtype=np.int64)
        self.boundary_fp = np.zeros(self.num_classes, dtype=np.int64)
        self.boundary_fn = np.zeros(self.num_classes, dtype=np.int64)
        self.small_region_tp = np.zeros(self.num_classes, dtype=np.int64)
        self.small_region_total = np.zeros(self.num_classes, dtype=np.int64)
        self.confidence_sum = np.zeros(self.num_classes, dtype=np.float64)
        self.confidence_count = np.zeros(self.num_classes, dtype=np.int64)
        self.hard_samples = [] # Translated comment.
    
    @torch.no_grad()
    def update(self, pred, target, logits=None, pos=None):
        """
        Translated documentation.
        
        Args:
            Translated documentation.
            Translated documentation.
            Translated documentation.
            Translated documentation.
        """
        pred_np = pred.cpu().numpy().flatten()
        target_np = target.cpu().numpy().flatten()
        
# Translated comment.
        for i in range(self.num_classes):
            for j in range(self.num_classes):
                self.confusion_matrix[i, j] += np.sum((target_np == i) & (pred_np == j))
        
# Translated comment.
        for c in range(self.num_classes):
            mask = (target_np == c)
            self.per_class_total[c] += mask.sum()
            self.per_class_correct[c] += ((pred_np == c) & mask).sum()
        
# Translated comment.
        if logits is not None:
            probs = torch.softmax(logits, dim=1)  # (B, C, N)
            max_probs, _ = probs.max(dim=1)  # (B, N)
            max_probs_np = max_probs.cpu().numpy().flatten()
            
            for c in range(self.num_classes):
                mask = (pred_np == c)
                if mask.sum() > 0:
                    self.confidence_sum[c] += max_probs_np[mask].sum()
                    self.confidence_count[c] += mask.sum()
        
# Translated comment.
        self._update_boundary_metrics(pred, target)
        
# Translated comment.
        self._update_small_region_metrics(pred, target)
    
    def _update_boundary_metrics(self, pred, target, radius=2):
        """Translated documentation."""
        from scipy.ndimage import binary_dilation
        
        pred_np = pred.cpu().numpy()
        target_np = target.cpu().numpy()
        
# Translated comment.
        if pred_np.ndim == 1:
            pred_np = pred_np[np.newaxis, :]
            target_np = target_np[np.newaxis, :]
        
        for b in range(pred_np.shape[0]):
            for c in range(self.num_classes):
                pred_c = (pred_np[b] == c)
                target_c = (target_np[b] == c)
                
                if target_c.sum() < 10: # Translated comment.
                    continue
                
# Translated comment.
# Translated comment.
                try:
                    target_dilated = binary_dilation(target_c, iterations=radius)
                    boundary_mask = target_dilated & ~target_c
                    
                    if boundary_mask.sum() > 0:
# Translated comment.
                        boundary_pred = pred_np[b][boundary_mask]
                        boundary_target = target_np[b][boundary_mask]
                        
# Translated comment.
                        self.boundary_tp[c] += (boundary_pred == c).sum()
# Translated comment.
                        self.boundary_fn[c] += (boundary_pred != c).sum()
                except:
                    pass
    
    def _update_small_region_metrics(self, pred, target, size_threshold=50):
        """Translated documentation."""
        pred_np = pred.cpu().numpy()
        target_np = target.cpu().numpy()
        
        if pred_np.ndim == 1:
            pred_np = pred_np[np.newaxis, :]
            target_np = target_np[np.newaxis, :]
        
        for b in range(pred_np.shape[0]):
            for c in range(self.num_classes):
                target_c = (target_np[b] == c)
                region_size = target_c.sum()
                
# Translated comment.
                if 0 < region_size < size_threshold:
                    self.small_region_total[c] += 1
# Translated comment.
                    pred_c = (pred_np[b] == c)
                    intersection = (pred_c & target_c).sum()
                    union = (pred_c | target_c).sum()
                    if union > 0 and intersection / union > 0.5:
                        self.small_region_tp[c] += 1
    
    def get_per_class_iou(self):
        """Translated documentation."""
        ious = []
        for c in range(self.num_classes):
            tp = self.confusion_matrix[c, c]
            fp = self.confusion_matrix[:, c].sum() - tp
            fn = self.confusion_matrix[c, :].sum() - tp
            iou = tp / (tp + fp + fn + 1e-8)
            ious.append(iou)
        return np.array(ious)
    
    def get_per_class_recall(self):
        """Translated documentation."""
        recalls = []
        for c in range(self.num_classes):
            tp = self.confusion_matrix[c, c]
            fn = self.confusion_matrix[c, :].sum() - tp
            recall = tp / (tp + fn + 1e-8)
            recalls.append(recall)
        return np.array(recalls)
    
    def get_per_class_precision(self):
        """Translated documentation."""
        precisions = []
        for c in range(self.num_classes):
            tp = self.confusion_matrix[c, c]
            fp = self.confusion_matrix[:, c].sum() - tp
            precision = tp / (tp + fp + 1e-8)
            precisions.append(precision)
        return np.array(precisions)
    
    def get_boundary_recall(self):
        """Translated documentation."""
        recalls = []
        for c in range(self.num_classes):
            total = self.boundary_tp[c] + self.boundary_fn[c]
            recall = self.boundary_tp[c] / (total + 1e-8)
            recalls.append(recall)
        return np.array(recalls)
    
    def get_small_region_recall(self):
        """Translated documentation."""
        recalls = []
        for c in range(self.num_classes):
            recall = self.small_region_tp[c] / (self.small_region_total[c] + 1e-8)
            recalls.append(recall)
        return np.array(recalls)
    
    def get_avg_confidence(self):
        """Translated documentation."""
        confidences = []
        for c in range(self.num_classes):
            if self.confidence_count[c] > 0:
                conf = self.confidence_sum[c] / self.confidence_count[c]
            else:
                conf = 0.0
            confidences.append(conf)
        return np.array(confidences)
    
    def get_confusion_rates(self):
        """Translated documentation."""
# Translated comment.
        row_sums = self.confusion_matrix.sum(axis=1, keepdims=True)
        normalized = self.confusion_matrix / (row_sums + 1e-8)
        return normalized
    
    def get_summary(self):
        """Translated documentation."""
        per_class_iou = self.get_per_class_iou()
        per_class_recall = self.get_per_class_recall()
        per_class_precision = self.get_per_class_precision()
        boundary_recall = self.get_boundary_recall()
        small_region_recall = self.get_small_region_recall()
        avg_confidence = self.get_avg_confidence()
        confusion_rates = self.get_confusion_rates()
        
        summary = {
            'per_class_iou': {self.class_names[i]: per_class_iou[i] for i in range(self.num_classes)},
            'per_class_recall': {self.class_names[i]: per_class_recall[i] for i in range(self.num_classes)},
            'per_class_precision': {self.class_names[i]: per_class_precision[i] for i in range(self.num_classes)},
            'boundary_recall': {self.class_names[i]: boundary_recall[i] for i in range(self.num_classes)},
            'small_region_recall': {self.class_names[i]: small_region_recall[i] for i in range(self.num_classes)},
            'avg_confidence': {self.class_names[i]: avg_confidence[i] for i in range(self.num_classes)},
            'confusion_matrix': self.confusion_matrix,
            'confusion_rates': confusion_rates,
        }
        
        # Identify the main failure patterns.
        problems = []
        
        # 1. Check classes with low IoU.
        for i, iou in enumerate(per_class_iou):
            if iou < 0.7:
                problems.append(f"WARNING: {self.class_names[i]} has low IoU ({iou:.2%})")
        
        # 2. Check classes with low recall.
        for i, rec in enumerate(per_class_recall):
            if rec < 0.8:
                problems.append(f"WARNING: {self.class_names[i]} has low recall ({rec:.2%}); missed detections may exist")
        
        # 3. Check classes with low precision.
        for i, pre in enumerate(per_class_precision):
            if pre < 0.8:
                problems.append(f"WARNING: {self.class_names[i]} has low precision ({pre:.2%}); false positives may exist")
        
        # 4. Check boundary quality.
        for i, br in enumerate(boundary_recall):
            if br < 0.6:
                problems.append(f"WARNING: {self.class_names[i]} has low boundary recall ({br:.2%}); boundary segmentation is weak")
        
        # 5. Check small-region detection.
        for i, sr in enumerate(small_region_recall):
            if self.small_region_total[i] > 0 and sr < 0.5:
                problems.append(f"WARNING: {self.class_names[i]} has low small-region recall ({sr:.2%})")
        
        # 6. Check class confusion.
        for i in range(self.num_classes):
            for j in range(self.num_classes):
                if i != j and confusion_rates[i, j] > 0.1:
                    problems.append(f"WARNING: high confusion rate {self.class_names[i]} -> {self.class_names[j]} ({confusion_rates[i, j]:.2%})")
        
        summary['problems'] = problems
        return summary
    
    def print_report(self):
        """Print a detailed diagnostic report."""
        summary = self.get_summary()
        
        print("\n" + "="*60)
        print("Detailed Segmentation Diagnostic Report")
        print("="*60)
        
        # Per-class IoU
        print("
Per-class IoU:")
        for name, iou in summary['per_class_iou'].items():
            bar = "#" * int(iou * 20) + "-" * (20 - int(iou * 20))
            print(f"  {name:8s}: {bar} {iou:.2%}")
        
        # Per-class Recall
        print("
Per-class Recall:")
        for name, rec in summary['per_class_recall'].items():
            bar = "#" * int(rec * 20) + "-" * (20 - int(rec * 20))
            print(f"  {name:8s}: {bar} {rec:.2%}")
        
        # Per-class Precision
        print("
Per-class Precision:")
        for name, pre in summary['per_class_precision'].items():
            bar = "#" * int(pre * 20) + "-" * (20 - int(pre * 20))
            print(f"  {name:8s}: {bar} {pre:.2%}")
        
        # Boundary Recall
        print("
Boundary Recall:")
        for name, br in summary['boundary_recall'].items():
            bar = "#" * int(br * 20) + "-" * (20 - int(br * 20))
            print(f"  {name:8s}: {bar} {br:.2%}")
        
        # Small Region Recall
        print("
Small-region Recall:")
        for name, sr in summary['small_region_recall'].items():
            total = self.small_region_total[self.class_names.index(name)]
            bar = "#" * int(sr * 20) + "-" * (20 - int(sr * 20))
            print(f"  {name:8s}: {bar} {sr:.2%} ({total} small regions)")
        
        # Confidence
        print("
Average Prediction Confidence:")
        for name, conf in summary['avg_confidence'].items():
            bar = "#" * int(conf * 20) + "-" * (20 - int(conf * 20))
            print(f"  {name:8s}: {bar} {conf:.2%}")
        
        # Confusion Matrix
        print("
Confusion Matrix (rows = ground truth, cols = prediction):")
        print("         ", end="")
        for name in self.class_names:
            print(f"{name:>10s}", end="")
        print()
        for i, name in enumerate(self.class_names):
            print(f"{name:8s}", end=" ")
            for j in range(self.num_classes):
                print(f"{self.confusion_matrix[i,j]:>10d}", end="")
            print()
        
        # Problems
        if summary['problems']:
            print("
Detected issues:")
            for prob in summary['problems']:
                print(f"  {prob}")
        else:
            print("
No obvious issues detected.")
        
        print("\n" + "="*60)
        return summary


def compute_detailed_metrics(pred, target, logits=None, num_classes=3, class_names=None):
    """
    Convenience function for computing detailed segmentation diagnostics.
    
    Args:
        pred: predicted labels
        target: ground-truth labels
        logits: prediction logits, optional
        num_classes: number of classes
        class_names: class-name list
    
    Returns:
        DetailedSegMetrics object
    """
    metrics = DetailedSegMetrics(num_classes, class_names)
    metrics.update(pred, target, logits)
    return metrics