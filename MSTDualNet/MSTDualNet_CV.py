import time
import math
import numpy as np
import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import gc
import sys
import warnings
from tqdm import tqdm
import torch.nn.functional as F

from utils.network import (
    backbone_net, backbone_net_deep, backbone_net_shallow, backbone_net_ifnet,
    backbone_net_fbcnet, backbone_net_adfcnn, backbone_net_conformer,
    backbone_net_dbconformer, backbone_net_fbmsnet, backbone_net_ifmambanet, backbone_net_mscformer, backbone_net_msvtnet, encoder,
    projector
)

try:
    from utils.network import backbone_net_CTNet
except Exception:
    backbone_net_CTNet = None

from utils.LogRecord import LogRecord
from utils.dataloader import read_mi_within_tar_CV, read_mi_within_tar
from utils.utils import fix_random_seed, cal_acc_comb, data_loader_within
from utils.alg_utils import EA
from utils.data_augment import data_aug
from utils.contrastive_loss import NTXentLoss
from sklearn.model_selection import KFold
from sklearn.metrics import cohen_kappa_score, balanced_accuracy_score, f1_score

try:
    from MSTDualNet_clean import MSTDualNet
except ImportError:
    try:
        from MSTDualNet import MSTDualNet
    except ImportError:
        try:
            from utils.MSTDualNet_clean import MSTDualNet
        except ImportError:
            from models.MSTDualNet_clean import MSTDualNet

warnings.filterwarnings('ignore')

class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1, weight=None):
        super().__init__()
        assert 0.0 <= smoothing < 1.0
        self.smoothing = smoothing
        self.weight = weight

    def forward(self, pred, target):
        log_probs = F.log_softmax(pred, dim=-1)
        n_classes = pred.size(-1)

        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (n_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)

            if self.weight is not None:
                w = self.weight.unsqueeze(0)
                true_dist = true_dist * w

        loss = (-true_dist * log_probs).sum(dim=-1)
        return loss.mean()


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        if isinstance(alpha, (list, tuple, np.ndarray)):
            alpha = torch.tensor(alpha, dtype=torch.float32)
        self.register_buffer('alpha', alpha if alpha is not None else None)
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, input, target):
        log_probs = F.log_softmax(input, dim=-1)
        probs = log_probs.exp()

        pt = probs.gather(1, target.unsqueeze(1)).squeeze(1)
        log_pt = log_probs.gather(1, target.unsqueeze(1)).squeeze(1)

        if self.alpha is not None:
            at = self.alpha[target]
        else:
            at = torch.ones_like(pt)

        loss = -at * (1.0 - pt) ** self.gamma * log_pt

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


def branch_contrastive_loss(features, temperature=0.2):
    x_t, x_s = torch.chunk(features, 2, dim=-1)  # (B,D),(B,D)
    x_t = F.normalize(x_t, dim=-1)
    x_s = F.normalize(x_s, dim=-1)

    logits = torch.matmul(x_t, x_s.t()) / temperature
    B = features.size(0)
    labels = torch.arange(B, device=features.device)

    loss_ts = F.cross_entropy(logits, labels)
    loss_st = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss_ts + loss_st)

def adapt_input(x, backbone: str, args=None):

    if x.dim() == 3:
        if backbone in [
            'EEGNet', 'deep', 'shallow', 'ADFCNN',
            'Conformer', 'DBConformer', 'MSTDualNet', 'CTNet',
            'MSCFormer', 'MSVTNet'
        ]:
            x = x.unsqueeze(3).permute(0, 3, 1, 2)
        elif backbone == 'FBMSNet':
            x = x.unsqueeze(1)
    return x


def unpack_out(out):
    aux = None
    if isinstance(out, (tuple, list)):
        if len(out) == 2:
            feat, logits = out
        elif len(out) >= 3:
            feat, logits, aux = out[0], out[1], out[2]
        else:
            raise RuntimeError("Empty output from model.")
    else:
        feat, logits = None, out
    return feat, logits, aux


@torch.no_grad()
def cal_acc_comb_compat(loader, model, args):
    model.eval()
    all_pred = []
    all_true = []

    device = next(model.parameters()).device

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        x = adapt_input(x, args.backbone, args)

        out = model(x)
        feat, logits, aux = unpack_out(out)
        pred = torch.argmax(logits, dim=1)

        all_pred.append(pred.detach().cpu())
        all_true.append(y.detach().cpu())

    all_pred = torch.cat(all_pred, dim=0).numpy()
    all_true = torch.cat(all_true, dim=0).numpy()

    acc = (all_pred == all_true).mean() * 100.0
    kappa = cohen_kappa_score(all_true, all_pred)
    balanced_acc = balanced_accuracy_score(all_true, all_pred) * 100.0
    macro_f1 = f1_score(all_true, all_pred, average="macro", zero_division=0) * 100.0

    metrics = {
        "acc": acc,
        "kappa": kappa,
        "balanced_acc": balanced_acc,
        "macro_f1": macro_f1,
    }

    return acc, all_pred, all_true, metrics

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def fit_ea_reference_local(X_train, eps=1e-6):
    covs = np.zeros((X_train.shape[0], X_train.shape[1], X_train.shape[1]), dtype=np.float64)

    for i in range(X_train.shape[0]):
        covs[i] = np.cov(X_train[i])

    ref = np.mean(covs, axis=0)
    ref = ref + eps * np.eye(ref.shape[0], dtype=np.float64)

    eigvals, eigvecs = np.linalg.eigh(ref)
    eigvals = np.maximum(eigvals, eps)
    sqrt_ref_inv = eigvecs @ np.diag(eigvals ** -0.5) @ eigvecs.T

    return np.real(sqrt_ref_inv)


def apply_ea_transform_local(X, sqrt_ref_inv):
    X_ea = np.zeros_like(X, dtype=np.float64)
    for i in range(X.shape[0]):
        X_ea[i] = np.dot(sqrt_ref_inv, X[i])
    return X_ea.astype(X.dtype, copy=False)


def data_loader_within_no_internal_ea(Xs, Ys, Xt, Yt, args):
    loader_args = argparse.Namespace(**vars(args))
    loader_args.align = False
    return data_loader_within(Xs, Ys, Xt, Yt, loader_args)
    
def train_target_cv(args, pbar=None):
    if args.backbone == 'MVCNet':
        acc, training_duration = train_target_mvcnet(args, pbar=pbar)
        metrics = {
            "acc": float(acc),
            "kappa": np.nan,
            "balanced_acc": np.nan,
            "macro_f1": np.nan,
        }
        return metrics, [], training_duration

    X, y = read_mi_within_tar_CV(args)
    kf = KFold(n_splits=5, shuffle=False)

    fold_acc = []
    fold_kappa = []
    fold_balacc = []
    fold_f1 = []
    fold_rows = []

    cv_pbar = tqdm(total=5, desc=f"CV Fold", position=2, leave=False)
    start_time = time.time()

    for fold, (train_index, test_index) in enumerate(kf.split(X)):
        X_src, X_tar = X[train_index], X[test_index]
        y_src, y_tar = y[train_index], y[test_index]

        if args.align:
            sqrt_ref_inv = fit_ea_reference_local(X_src)
            X_src = apply_ea_transform_local(X_src, sqrt_ref_inv)
            X_tar = apply_ea_transform_local(X_tar, sqrt_ref_inv)

        print(f"Fold {fold + 1}: 训练集大小:{X_src.shape}, 测试集大小:{X_tar.shape}")
        dset_loaders = data_loader_within_no_internal_ea(X_src, y_src, X_tar, y_tar, args)

        # device
        if args.data_env == 'gpu' and torch.cuda.is_available():
            device = torch.device('cuda')
        else:
            device = torch.device('cpu')

        probe_x, probe_y = next(iter(dset_loaders["source"]))
        if probe_x.dim() == 3:
            real_chn = int(probe_x.shape[1])
            real_T = int(probe_x.shape[2])

            if args.backbone == 'FBCNet' and getattr(args, "fbcnet_drop_last_chan", False):
                real_chn = real_chn - 1

            if args.chn != real_chn or args.time_sample_num != real_T:
                print(
                    f"[probe] override args.chn/time_sample_num: "
                    f"{args.chn},{args.time_sample_num} -> {real_chn},{real_T}"
                )

            args.chn = real_chn
            args.time_sample_num = real_T

        if args.backbone == 'EEGNet':
            netF, netC = backbone_net(args, return_type='xy')
        elif args.backbone == 'deep':
            netF, netC = backbone_net_deep(args, return_type='xy')
        elif args.backbone == 'shallow':
            netF, netC = backbone_net_shallow(args, return_type='xy')
        elif args.backbone == 'IFNet':
            netF, netC = backbone_net_ifnet(args, return_type='xy')
        elif args.backbone == 'IFMambaNet':
            netF, netC = backbone_net_ifmambanet(args, return_type='xy')
        elif args.backbone == 'FBCNet':
            netF = backbone_net_fbcnet(args, return_type='xy')
            netC = None
        elif args.backbone == 'ADFCNN':
            netF, netC = backbone_net_adfcnn(args, return_type='xy')
        elif args.backbone == 'Conformer':
            netF = backbone_net_conformer(args, return_type='xy')
            netC = None
        elif args.backbone == 'DBConformer':
            netF = backbone_net_dbconformer(args)
            netC = None
        elif args.backbone == 'MSTDualNet':
            netF = MSTDualNet(args)
            netC = None
        elif args.backbone == 'FBMSNet':
            netF, netC = backbone_net_fbmsnet(args, return_type='xy')
        elif args.backbone == 'CTNet':
            if backbone_net_CTNet is None:
                raise ValueError("CTNet 未实现：请在 utils/network.py 中添加 backbone_net_ctnet(args, return_type='xy')")
            netF, netC = backbone_net_CTNet(args, return_type='xy')
        elif args.backbone == 'MSCFormer':
            netF = backbone_net_mscformer(args, return_type='xy')
            netC = None
        elif args.backbone == 'MSVTNet':
            netF = backbone_net_msvtnet(args, return_type='xy')
            netC = None
        else:
            raise ValueError(f"Unsupported backbone: {args.backbone}")

        need_fc_head = args.backbone not in ['FBCNet', 'Conformer', 'DBConformer', 'MSTDualNet', 'MSCFormer', 'MSVTNet']
        if need_fc_head and getattr(args, "auto_feature_dim", False):
            netF_temp = netF.to(device)
            netF_temp.eval()
            with torch.no_grad():
                dummy = torch.zeros_like(probe_x[:2]).to(device)
                dummy = adapt_input(dummy, args.backbone, args)

                feat = netF_temp(dummy)
                if isinstance(feat, (tuple, list)):
                    feat = feat[0]
                feat = feat.view(feat.size(0), -1)
                args.feature_deep_dim = int(feat.shape[1])

            print(f"[auto_feature_dim] {args.backbone} feature_deep_dim = {args.feature_deep_dim}")

            if args.backbone == 'EEGNet':
                netF, netC = backbone_net(args, return_type='xy')
            elif args.backbone == 'deep':
                netF, netC = backbone_net_deep(args, return_type='xy')
            elif args.backbone == 'shallow':
                netF, netC = backbone_net_shallow(args, return_type='xy')
            elif args.backbone == 'IFNet':
                netF, netC = backbone_net_ifnet(args, return_type='xy')
            elif args.backbone == 'IFMambaNet':
                netF, netC = backbone_net_ifmambanet(args, return_type='xy')
            elif args.backbone == 'ADFCNN':
                netF, netC = backbone_net_adfcnn(args, return_type='xy')
            elif args.backbone == 'FBMSNet':
                netF, netC = backbone_net_fbmsnet(args, return_type='xy')
            elif args.backbone == 'CTNet':
                if backbone_net_CTNet is None:
                    raise ValueError("CTNet 未实现")
                netF, netC = backbone_net_CTNet(args, return_type='xy')
            elif args.backbone == 'MSCFormer':
                netF = backbone_net_mscformer(args, return_type='xy')
                netC = None
            else:
                raise ValueError(f"auto_feature_dim not implemented for backbone={args.backbone}")

        total_params = count_parameters(netF)
        if netC is not None:
            total_params += count_parameters(netC)
        print(f"Total model parameters: {total_params:,}")

        if args.backbone in ['FBCNet', 'Conformer', 'DBConformer', 'MSTDualNet', 'MSCFormer', 'MSVTNet']:
            base_network = netF.to(device)
            optimizer_f = optim.Adam(base_network.parameters(), lr=args.lr)
            optimizer_c = None
        else:
            netF, netC = netF.to(device), netC.to(device)
            base_network = nn.Sequential(netF, netC)
            optimizer_f = optim.Adam(netF.parameters(), lr=args.lr)
            optimizer_c = optim.Adam(netC.parameters(), lr=args.lr)

        if getattr(args, "use_prototypes", False) and args.backbone in ["DBConformer", "MSTDualNet"]:
            if hasattr(base_network, "classifier") and hasattr(base_network.classifier, "prototypes"):
                base_network.classifier.prototypes.requires_grad = True

        if args.class_num == 2:
            class_weight = torch.tensor([1., args.weight], dtype=torch.float32).to(device)
        else:
            class_weight = None

        loss_type = getattr(args, "loss_type", "ce")
        if loss_type == "ce":
            criterion = nn.CrossEntropyLoss(weight=class_weight)
        elif loss_type == "label_smooth":
            smoothing = getattr(args, "label_smoothing", 0.1)
            criterion = LabelSmoothingCrossEntropy(smoothing=smoothing, weight=class_weight).to(device)
        elif loss_type == "focal":
            gamma = getattr(args, "focal_gamma", 2.0)
            alpha = class_weight if class_weight is not None else None
            criterion = FocalLoss(alpha=alpha, gamma=gamma, reduction='mean').to(device)
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")

        max_iter = args.max_epoch * len(dset_loaders["source"])
        interval_iter = max_iter // args.max_epoch
        args.max_iter = max_iter
        iter_num = 0
        base_network.train()

        iter_source = iter(dset_loaders["source"])

        acc_t_te = 0.0
        metrics_t_te = {
            "acc": 0.0,
            "kappa": 0.0,
            "balanced_acc": 0.0,
            "macro_f1": 0.0,
        }

        while iter_num < max_iter:
            try:
                inputs_source, labels_source = next(iter_source)
            except StopIteration:
                iter_source = iter(dset_loaders["source"])
                inputs_source, labels_source = next(iter_source)

            if inputs_source.size(0) == 1:
                continue

            iter_num += 1
            current_epoch = iter_num // len(dset_loaders["source"])

            inputs_source = inputs_source.to(device)
            labels_source = labels_source.to(device)
            inputs_source = adapt_input(inputs_source, args.backbone, args)

            out = base_network(inputs_source)
            features_source, outputs_source, aux_logits = unpack_out(out)

            cls_loss = criterion(outputs_source, labels_source)

            if getattr(args, "use_branch_contrast", False):
                if features_source is None:
                    raise RuntimeError("use_branch_contrast=True 但当前 backbone 没有返回 features（feat=None）。")
                contr_loss = branch_contrastive_loss(
                    features_source,
                    temperature=getattr(args, "contrastive_temp", 0.2)
                )
                loss = cls_loss + args.contrastive_weight * contr_loss
            else:
                loss = cls_loss

            optimizer_f.zero_grad()
            if optimizer_c is not None:
                optimizer_c.zero_grad()

            loss.backward()
            optimizer_f.step()
            if optimizer_c is not None:
                optimizer_c.step()

            if iter_num % interval_iter == 0 or iter_num == max_iter:
                base_network.eval()
                acc_t_te, y_pred_te, y_true_te, metrics_t_te = cal_acc_comb_compat(
                    dset_loaders["target-online"],
                    base_network,
                    args=args
                )
                log_str = (
                    'Task: {}, Fold:{}, Epoch:{}/{}; '
                    'Acc = {:.2f}%; Kappa = {:.4f}; BalAcc = {:.2f}%; MacroF1 = {:.2f}%'
                ).format(
                    args.task_str, fold + 1,
                    int(iter_num // len(dset_loaders["source"])),
                    int(max_iter // len(dset_loaders["source"])),
                    acc_t_te,
                    metrics_t_te["kappa"],
                    metrics_t_te["balanced_acc"],
                    metrics_t_te["macro_f1"]
                )
                args.log.record(log_str)
                base_network.train()

        print(
            'Fold {} Test Acc = {:.2f}% | Kappa = {:.4f} | BalAcc = {:.2f}% | Macro-F1 = {:.2f}%'.format(
                fold + 1,
                metrics_t_te["acc"],
                metrics_t_te["kappa"],
                metrics_t_te["balanced_acc"],
                metrics_t_te["macro_f1"]
            )
        )

        fold_acc.append(metrics_t_te["acc"])
        fold_kappa.append(metrics_t_te["kappa"])
        fold_balacc.append(metrics_t_te["balanced_acc"])
        fold_f1.append(metrics_t_te["macro_f1"])

        fold_rows.append({
            "dataset": args.data_name,
            "protocol": "CV",
            "backbone": args.backbone,
            "ablation": getattr(args, "ablation", "full"),
            "seed": args.SEED,
            "subject": args.idt + 1,
            "subject_index_zero_based": args.idt,
            "fold": fold + 1,
            "accuracy": metrics_t_te["acc"],
            "cohen_kappa": metrics_t_te["kappa"],
            "balanced_accuracy": metrics_t_te["balanced_acc"],
            "macro_f1": metrics_t_te["macro_f1"],
            "trainable_params": total_params,
            "max_epoch": args.max_epoch,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "loss_type": getattr(args, "loss_type", "ce"),
            "label_smoothing": getattr(args, "label_smoothing", None),
            "ea_mode": "training_only_local" if args.align else "none",
        })

        cv_pbar.update(1)
        cv_pbar.set_postfix({'Fold': f'{fold + 1}/5', 'Acc': f'{acc_t_te:.2f}%'})

        if pbar is not None:
            pbar.set_postfix({
                'Subject': f'S{args.idt}',
                'Seed': args.SEED,
                'Fold': f'{fold + 1}/5',
                'Current_Acc': f'{acc_t_te:.2f}%'
            })

        print('saving model...')
        os.makedirs('./runs/' + str(args.data_name) + '/', exist_ok=True)
        save_prefix = './runs/{}/{}_{}_S{}_seed{}'.format(
            args.data_name, args.backbone, getattr(args, 'ablation', 'full'), args.idt, args.SEED
        )
        save_path = save_prefix + (f'_fold{fold}.ckpt' if args.align else f'_fold{fold}_noEA.ckpt')
        torch.save(base_network.state_dict(), save_path)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    cv_pbar.close()

    training_duration = time.time() - start_time

    subject_metrics = {
        "acc": float(np.mean(fold_acc)),
        "kappa": float(np.mean(fold_kappa)),
        "balanced_acc": float(np.mean(fold_balacc)),
        "macro_f1": float(np.mean(fold_f1)),
    }

    print('CV Accuracies:', fold_acc)
    print(
        "CV Mean: Acc = {:.3f}%, Kappa = {:.4f}, BalAcc = {:.3f}%, Macro-F1 = {:.3f}%".format(
            subject_metrics["acc"],
            subject_metrics["kappa"],
            subject_metrics["balanced_acc"],
            subject_metrics["macro_f1"]
        )
    )
    print(f"💡 总训练时长: {training_duration:.2f} seconds")

    return subject_metrics, fold_rows, training_duration

SUPPORTED_BACKBONES = [
    "EEGNet", "deep", "shallow", "IFNet", "IFMambaNet",
    "ADFCNN", "Conformer", "DBConformer", "MSTDualNet", "FBMSNet", "FBCNet",
    "CTNet", 'MSCFormer', "MSVTNet", "MVCNet"
]
SUPPORTED_DATASETS = ["BNCI2014001", "BNCI2014002", "BNCI2015001", "BNCI2014004"]


def get_dataset_cfg(data_name: str):
    if data_name == 'BNCI2014001':
        return 'MI', 9, 22, 2, 1001, 250, 144
    elif data_name == 'BNCI2014002':
        return 'MI', 14, 15, 2, 2561, 512, 100
    elif data_name == 'BNCI2015001':
        return 'MI', 12, 13, 2, 2561, 512, 200
    elif data_name == 'BNCI2014004':
        return 'MI', 9, 3, 2, 1126, 250, 120
    else:
        raise ValueError(f"Unknown dataset config for {data_name}")


def reset_optional_flags(args):

    args.use_graph = False
    args.use_spatial_hybrid = False
    args.temporal_type = 'na'

    args.use_cross_attn = False
    args.cross_num_heads = 4
    args.cross_attn_dir = "bi"

    args.use_prototypes = False
    args.num_prototypes = 2
    args.proto_use_linear = True
    args.proto_warmup_epochs = 50

    args.use_tcn_head = False
    args.tcn_depth = 2
    args.tcn_kernel = 4
    args.tcn_dropout = 0.3
    args.tcn_filters = 64
    args.tcn_max_norm = 0.25
    args.tcn_groups = 1

    args.use_mk_aux = False
    args.mk_F1 = 16
    args.mk_D = 2
    args.mk_dropout = 0.3
    args.mk_d_group = 16
    args.mk_kernel_lengths = (32, 64, 128)
    args.mk_pool1 = 8
    args.mk_pool2 = 7
    args.mk_lambda = 0.3

    args.use_branch_contrast = False
    args.contrastive_weight = 0.01
    args.contrastive_temp = 0.2

    args.gate_flag = False
    args.posemb_flag = True
    args.chn_atten_flag = True
    args.branch = 'all'
    args.emb_size = 40
    args.spa_dim = 16
    args.transformer_depth_tem = 2
    args.transformer_depth_chn = 2
    args.patch_size = 128

    args.auto_feature_dim = False
    args.feature_deep_dim = getattr(args, "feature_deep_dim", 400)
    args.embed_dims = getattr(args, "embed_dims", 32)
    args.nBands = getattr(args, "nBands", 1)


def apply_mstd_ablation(args, ablation: str):

    ablation = (ablation or "full").strip()
    args.ablation = ablation

    args.branch = "all"
    args.temporal_type = "ms_ssm"
    args.use_cross_attn = True
    args.cross_attn_dir = "bi"
    args.use_prototypes = True
    args.proto_use_linear = True
    args.use_mk_aux = True

    if ablation == "full":
        pass

    elif ablation == "base_transformer":
        args.branch = "all"
        args.temporal_type = "transformer"
        args.use_cross_attn = False
        args.use_prototypes = False
        args.use_mk_aux = False
        args.use_tcn_head = False
        args.use_branch_contrast = False

    elif ablation == "no_spatial":
        args.branch = "temporal"
        args.temporal_type = "ms_ssm"
        args.use_cross_attn = False
        args.use_prototypes = True
        args.use_mk_aux = True

    elif ablation == "no_temporal":
        args.branch = "spatial"
        args.temporal_type = "ms_ssm"
        args.use_cross_attn = False
        args.use_prototypes = True
        args.use_mk_aux = False

    elif ablation == "no_dual":
        args.branch = "temporal"
        args.temporal_type = "ms_ssm"
        args.use_cross_attn = False
        args.use_prototypes = False
        args.use_mk_aux = False

    elif ablation == "no_cross_attn":
        args.branch = "all"
        args.temporal_type = "ms_ssm"
        args.use_cross_attn = False
        args.use_prototypes = True
        args.use_mk_aux = True

    elif ablation == "no_proto":
        args.branch = "all"
        args.temporal_type = "ms_ssm"
        args.use_cross_attn = True
        args.use_prototypes = False
        args.use_mk_aux = True

    elif ablation == "no_mk_aux":
        args.branch = "all"
        args.temporal_type = "ms_ssm"
        args.use_cross_attn = True
        args.use_prototypes = True
        args.use_mk_aux = False

    elif ablation == "single_ssm":
        args.branch = "all"
        args.temporal_type = "ssm"
        args.use_cross_attn = True
        args.use_prototypes = True
        args.use_mk_aux = True

    elif ablation == "transformer_tem":
        args.branch = "all"
        args.temporal_type = "transformer"
        args.use_cross_attn = True
        args.use_prototypes = True
        args.use_mk_aux = True
    elif ablation == 'no_decision_enhance':
        args.branch = 'all'
        args.temporal_type = 'ms_ssm'
        args.use_cross_attn = True
        args.cross_attn_dir = 'bi'
        args.use_prototypes = False
        args.use_mk_aux = False
        args.use_tcn_head = False
        args.use_branch_contrast = False

    else:
        raise ValueError(f"Unknown ablation setting: {ablation}")

    print(
        f"[Ablation-CV] {ablation}: branch={args.branch}, "
        f"temporal_type={args.temporal_type}, cross_attn={args.use_cross_attn}, "
        f"prototypes={args.use_prototypes}, mk_aux={args.use_mk_aux}"
    )
    return args



def configure_backbone_args(args, data_name: str):
    reset_optional_flags(args)

    if args.backbone == 'EEGNet':
        args.F1, args.D, args.F2 = 8, 2, 16
        args.dropoutRate = getattr(args, "dropoutRate", 0.25)
        args.auto_feature_dim = True
        args.feature_deep_dim = 0

    elif args.backbone == 'deep':
        args.auto_feature_dim = True
        args.feature_deep_dim = 0

    elif args.backbone == 'shallow':
        args.auto_feature_dim = True
        args.feature_deep_dim = 0

    elif args.backbone == 'IFNet':
        args.auto_feature_dim = True
        args.feature_deep_dim = 0
        args.embed_dims = getattr(args, "embed_dims", 32)
        args.patch_size = 128 if data_name in ['BNCI2014002', 'BNCI2015001'] else 125

    elif args.backbone == 'IFMambaNet':
        args.embed_dims = getattr(args, "embed_dims", 64)
        args.feature_deep_dim = getattr(args, "feature_deep_dim", 400)

    elif args.backbone == 'ADFCNN':
        args.auto_feature_dim = True
        args.feature_deep_dim = 0

    elif args.backbone == 'FBMSNet':
        args.in_chans = args.chn
        args.auto_feature_dim = True
        args.feature_deep_dim = 0

    elif args.backbone == 'CTNet':
        args.auto_feature_dim = True
        args.feature_deep_dim = 0

        args.ctnet_heads = 4
        args.ctnet_emb_size = 40
        args.ctnet_depth = 6
        args.ctnet_f1 = 20
        args.ctnet_D = 2
        args.ctnet_kernel_size = 64
        args.ctnet_pooling_size1 = 8
        args.ctnet_pooling_size2 = 8

    elif args.backbone == 'MSCFormer':
        args.auto_feature_dim = False
        args.feature_deep_dim = 48
        args.msc_heads = 8
        args.msc_depth = 5
        args.msc_f1 = 16
        if data_name == 'BNCI2014001':
            args.msc_pooling_size = 44
        elif data_name in ['BNCI2014002', 'BNCI2015001']:
            args.msc_pooling_size = 52
        else:
            args.msc_pooling_size = 52
            
    elif args.backbone == 'MSVTNet':
        args.auto_feature_dim = False
        args.feature_deep_dim = 0

        args.msvt_F = [9, 9, 9, 9]
        args.msvt_C1 = [15, 31, 63, 125]
        args.msvt_C2 = 15
        args.msvt_D = 2
        args.msvt_P1 = 8
        args.msvt_P2 = 7
        args.msvt_Pc = 0.3
        args.msvt_nhead = 8
        args.msvt_ff_ratio = 1
        args.msvt_Pt = 0.5
        args.msvt_layers = 2

    elif args.backbone == 'MVCNet':
        args.mvc_backbone = 'IFNet'

        args.embed_dims = 64
        args.patch_size = 128 if data_name in ['BNCI2014002', 'BNCI2015001'] else 125
    
        if data_name == 'BNCI2014001':
            args.feature_deep_dim = 512
            args.dim_e = 1000
            args.dim_p = 22000
        elif data_name == 'BNCI2014002':
            args.feature_deep_dim = 1280
            args.dim_e = 2560
            args.dim_p = 38400
        elif data_name == 'BNCI2015001':
            args.feature_deep_dim = 1280
            args.dim_e = 2560
            args.dim_p = 33280
        else:
            raise ValueError(f"MVCNet config not implemented for {data_name}")

        args.auto_feature_dim = False

        args.aug = True
        args.augmethod1 = 'flip'
        args.augmethod2 = 'freq'
        args.augmethod3 = 'cr'

        args.freq_method = 'shift'
        args.freq_mode = 0.1
        args.mult_mode = 0.2
        args.noise_mode = 0.25
        args.augsettings = 'pos'
        args.subject = False
        args.perclass = False
        args.encoder = 'Transformer'
        args.Context_Cont_temperature = 0.2
        args.Context_Cont_use_cosine_similarity = True

        args.lamda1 = getattr(args, "lamda1", 0.1)
        args.lamda2 = getattr(args, "lamda2", 0.1)

        args.projector_dim1 = args.feature_deep_dim * 4
        args.projector_dim2 = args.feature_deep_dim

    elif args.backbone == 'FBCNet':
        args.nBands = 1
        args.fbcnet_use_filterbank = False
        args.fbcnet_drop_last_chan = (data_name in ['BNCI2015001'])

    elif args.backbone == 'Conformer':
        pass

    elif args.backbone in ['DBConformer', 'MSTDualNet']:
        args.use_graph = False
        args.use_spatial_hybrid = False

        args.temporal_type = 'ms_ssm'
        args.use_cross_attn = True
        args.cross_num_heads = 4
        args.cross_attn_dir = "bi"

        args.use_prototypes = True
        args.num_prototypes = 2
        args.proto_use_linear = True
        if data_name == "BNCI2014001":
            args.proto_warmup_epochs = 30
        elif data_name == "BNCI2014002":
            args.proto_warmup_epochs = 50
        elif data_name == "BNCI2015001":
            args.proto_warmup_epochs = 50

        args.use_tcn_head = False
        args.tcn_depth = 2
        args.tcn_kernel = 4
        args.tcn_dropout = 0.3
        args.tcn_filters = 64
        args.tcn_max_norm = 0.25
        args.tcn_groups = 1

        args.use_mk_aux = True
        args.mk_F1 = 16
        args.mk_D = 2
        args.mk_dropout = 0.3
        args.mk_d_group = 16

        if data_name == "BNCI2014001":
            args.mk_kernel_lengths = (16, 32, 64)
            args.mk_pool1 = 8
            args.mk_pool2 = 7
            args.mk_lambda = 0.3
        elif data_name == "BNCI2014002":
            args.mk_kernel_lengths = (32, 64, 128)
            args.mk_pool1 = 8
            args.mk_pool2 = 7
            args.mk_lambda = 0.3
        elif data_name == "BNCI2015001":
            args.mk_kernel_lengths = (32, 64, 128)
            args.mk_pool1 = 8
            args.mk_pool2 = 7
            args.mk_lambda = 0.3

        args.use_branch_contrast = False
        args.contrastive_weight = 0.01
        args.contrastive_temp = 0.2

        args.gate_flag = False
        args.posemb_flag = True
        args.chn_atten_flag = True
        args.branch = 'all'
        args.emb_size = 40
        args.spa_dim = 16

        if data_name == 'BNCI2014002':
            args.transformer_depth_tem = 4
            args.transformer_depth_chn = 4
        else:
            args.transformer_depth_tem = 2
            args.transformer_depth_chn = 2

        if data_name in ['BNCI2015001', 'BNCI2014002']:
            args.patch_size = 128
        else:
            args.patch_size = 125

        apply_mstd_ablation(args, getattr(args, "ablation", "full"))

    else:
        raise ValueError(f"Unsupported backbone: {args.backbone}")

if __name__ == '__main__':
    cpu_num = 8
    torch.set_num_threads(cpu_num)

    legacy_gpu = None
    if len(sys.argv) >= 2 and sys.argv[1].isdigit():
        legacy_gpu = sys.argv[1]
        sys.argv = [sys.argv[0]] + sys.argv[2:]

    cli = argparse.ArgumentParser()
    cli.add_argument("--datasets", nargs="+", default=["BNCI2014002"], choices=SUPPORTED_DATASETS)
    cli.add_argument("--backbones", nargs="+", default=["MSTDualNet"], choices=SUPPORTED_BACKBONES)
    cli.add_argument("--ablation", type=str, default="full",
                     choices=["full", "base_transformer", "no_spatial", "no_temporal", "no_dual",
                              "no_cross_attn", "no_proto", "no_mk_aux", "no_decision_enhance",
                              "single_ssm", "transformer_tem"])
    cli.add_argument("--gpu", type=str, default=None)
    cli.add_argument("--lr", type=float, default=1e-3)
    cli.add_argument("--batch_size", type=int, default=32)
    cli.add_argument("--max_epoch", type=int, default=100)
    cli.add_argument("--dropoutRate", type=float, default=0.25)
    cli.add_argument("--loss_type", type=str, default="label_smooth",
                     choices=["ce", "label_smooth", "focal"])
    cli.add_argument("--label_smoothing", type=float, default=0.1)
    cli.add_argument("--focal_gamma", type=float, default=2.0)
    cli.add_argument("--lamda1", type=float, default=0.1,
                     help="MVCNet cross-view contrastive loss weight")
    cli.add_argument("--lamda2", type=float, default=0.1,
                     help="MVCNet cross-model contrastive loss weight")
    cli.add_argument("--seeds", nargs="+", type=int, default=[2, 5],
                     help="Random seeds for repeated CV experiments")
    cli.add_argument("--csv_dir", type=str, default="./results_csv",
                     help="Directory used to save CSV result files")
    cli_args = cli.parse_args()

    gpu_id = cli_args.gpu if cli_args.gpu is not None else legacy_gpu
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    print(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU数量: {torch.cuda.device_count()}")
        print(f"当前GPU: {torch.cuda.current_device()}")
        print(f"GPU名称: {torch.cuda.get_device_name()}")

    os.makedirs(cli_args.csv_dir, exist_ok=True)

    overall_rows = []

    for data_name in cli_args.datasets:
        paradigm, N, chn, class_num, time_sample_num, sample_rate, trial_num = get_dataset_cfg(data_name)

        for backbone_name in cli_args.backbones:
            print("\n" + "=" * 80)
            print(f"Dataset: {data_name} | Backbone: {backbone_name} | Ablation: {cli_args.ablation} | CV模式")
            print("=" * 80)

            weight = 1

            args = argparse.Namespace(
                trial_num=trial_num,
                time_sample_num=time_sample_num,
                sample_rate=sample_rate,
                N=N,
                chn=chn,
                class_num=class_num,
                paradigm=paradigm,
                data_name=data_name,
                weight=weight
            )

            args.align = True
            args.lr = cli_args.lr
            args.batch_size = cli_args.batch_size
            args.max_epoch = cli_args.max_epoch
            args.dropoutRate = cli_args.dropoutRate

            args.ablation = cli_args.ablation
            args.loss_type = cli_args.loss_type
            args.label_smoothing = cli_args.label_smoothing
            args.focal_gamma = cli_args.focal_gamma
            args.lamda1 = cli_args.lamda1
            args.lamda2 = cli_args.lamda2

            args.backbone = backbone_name

            if backbone_name != "DBConformer":
                args.ablation = "baseline"
            else:
                args.ablation = cli_args.ablation

            args.method = args.backbone + '_' + data_name + '_CV_' + args.ablation

            configure_backbone_args(args, data_name)

            args.data_env = 'gpu' if torch.cuda.is_available() else 'local'
            print(f"训练环境: {args.data_env}")

            total_acc = []
            total_kappa = []
            total_balacc = []
            total_f1 = []

            fold_rows_all = []
            subject_seed_rows = []
            seed_summary_rows = []

            seeds = cli_args.seeds
            total_tasks = len(seeds) * N * 5
            main_pbar = tqdm(
                total=total_tasks,
                desc=f"{data_name}-{backbone_name}-CV 总体进度",
                position=0
            )

            for s_idx, s in enumerate(seeds):
                args.SEED = s
                fix_random_seed(args.SEED)
                torch.backends.cudnn.deterministic = True

                args.data = data_name
                args.local_dir = './data/' + str(data_name) + '/'
                args.result_dir = './logs/'

                my_log = LogRecord(args)
                my_log.log_init()
                my_log.record('=' * 50 + '\n' + 'CV for ' +
                              os.path.basename(__file__) + '\n' + '=' * 50)

                sub_acc_all = np.zeros(N)
                sub_kappa_all = np.zeros(N)
                sub_balacc_all = np.zeros(N)
                sub_f1_all = np.zeros(N)
                seed_total_time = 0.0

                seed_pbar = tqdm(range(N), desc=f"Seed {s}", position=1, leave=False)

                for idt in range(N):
                    args.idt = idt
                    source_str = 'Except_S' + str(idt)
                    target_str = 'S' + str(idt)
                    args.task_str = source_str + '_2_' + target_str

                    info_str = f'\n========================== Transfer to {target_str} =========================='
                    print(info_str)
                    my_log.record(info_str)
                    args.log = my_log

                    args.nsamples = math.ceil(args.trial_num / 2 * 0.8)

                    subject_metrics, fold_rows, train_time = train_target_cv(args, pbar=main_pbar)

                    sub_acc_all[idt] = subject_metrics["acc"]
                    sub_kappa_all[idt] = subject_metrics["kappa"]
                    sub_balacc_all[idt] = subject_metrics["balanced_acc"]
                    sub_f1_all[idt] = subject_metrics["macro_f1"]
                    seed_total_time += train_time
                    fold_rows_all.extend(fold_rows)

                    subject_seed_rows.append({
                        "dataset": data_name,
                        "protocol": "CV",
                        "backbone": backbone_name,
                        "ablation": getattr(args, "ablation", "full"),
                        "seed": s,
                        "subject": idt + 1,
                        "subject_index_zero_based": idt,
                        "accuracy": subject_metrics["acc"],
                        "cohen_kappa": subject_metrics["kappa"],
                        "balanced_accuracy": subject_metrics["balanced_acc"],
                        "macro_f1": subject_metrics["macro_f1"],
                        "train_time_sec": train_time,
                        "max_epoch": args.max_epoch,
                        "lr": args.lr,
                        "batch_size": args.batch_size,
                        "loss_type": getattr(args, "loss_type", "ce"),
                        "label_smoothing": getattr(args, "label_smoothing", None),
                        "ea_mode": "training_only_local" if args.align else "none",
                    })

                    seed_pbar.update(1)
                    seed_pbar.set_postfix({'Current': f'S{idt}', 'Avg_Acc': f'{sub_acc_all[idt]:.2f}%'})

                    main_pbar.update(5)
                    completed = main_pbar.n
                    remaining = total_tasks - completed
                    main_pbar.set_postfix({
                        'Completed': f'{completed}/{total_tasks}',
                        'Remaining': remaining,
                        'Current': f'Seed{s}-S{idt}'
                    })

                seed_pbar.close()

                total_acc.append(sub_acc_all)
                total_kappa.append(sub_kappa_all)
                total_balacc.append(sub_balacc_all)
                total_f1.append(sub_f1_all)

                seed_summary_rows.append({
                    "dataset": data_name,
                    "protocol": "CV",
                    "backbone": backbone_name,
                    "ablation": getattr(args, "ablation", "full"),
                    "seed": s,
                    "accuracy_mean": float(np.mean(sub_acc_all)),
                    "cohen_kappa_mean": float(np.mean(sub_kappa_all)),
                    "balanced_accuracy_mean": float(np.mean(sub_balacc_all)),
                    "macro_f1_mean": float(np.mean(sub_f1_all)),
                    "seed_total_train_time_sec": seed_total_time,
                })

                args.log.record("\n==========================================")
                args.log.record("Accuracy per subject:")
                args.log.record(str(np.round(sub_acc_all, 3).tolist()))
                args.log.record("Kappa per subject:")
                args.log.record(str(np.round(sub_kappa_all, 4).tolist()))
                args.log.record("Balanced Accuracy per subject:")
                args.log.record(str(np.round(sub_balacc_all, 3).tolist()))
                args.log.record("Macro-F1 per subject:")
                args.log.record(str(np.round(sub_f1_all, 3).tolist()))

                print(
                    f"\n✅ {data_name}-{backbone_name} | Seed {s} CV完成! "
                    f"Acc: {np.mean(sub_acc_all):.3f}% | "
                    f"Kappa: {np.mean(sub_kappa_all):.4f} | "
                    f"BalAcc: {np.mean(sub_balacc_all):.3f}% | "
                    f"Macro-F1: {np.mean(sub_f1_all):.3f}%"
                )

            main_pbar.close()

            total_acc = np.asarray(total_acc)
            total_kappa = np.asarray(total_kappa)
            total_balacc = np.asarray(total_balacc)
            total_f1 = np.asarray(total_f1)

            subject_mean = np.round(np.average(total_acc, axis=0), 5)
            total_mean = np.round(np.average(total_acc), 5)
            total_std = np.round(np.std(np.average(total_acc, axis=1)), 5)

            kappa_subject_mean = np.round(np.average(total_kappa, axis=0), 5)
            kappa_mean = np.round(np.average(total_kappa), 5)
            kappa_std = np.round(np.std(np.average(total_kappa, axis=1)), 5)

            balacc_subject_mean = np.round(np.average(total_balacc, axis=0), 5)
            balacc_mean = np.round(np.average(total_balacc), 5)
            balacc_std = np.round(np.std(np.average(total_balacc, axis=1)), 5)

            f1_subject_mean = np.round(np.average(total_f1, axis=0), 5)
            f1_mean = np.round(np.average(total_f1), 5)
            f1_std = np.round(np.std(np.average(total_f1, axis=1)), 5)

            csv_prefix = f"{data_name}_{backbone_name}_{getattr(args, 'ablation', 'full')}_CV"

            fold_df = pd.DataFrame(fold_rows_all)
            fold_csv = os.path.join(cli_args.csv_dir, f"{csv_prefix}_fold_metrics.csv")
            fold_df.to_csv(fold_csv, index=False, encoding="utf-8-sig")

            subject_seed_df = pd.DataFrame(subject_seed_rows)
            subject_seed_csv = os.path.join(cli_args.csv_dir, f"{csv_prefix}_subject_seed_metrics.csv")
            subject_seed_df.to_csv(subject_seed_csv, index=False, encoding="utf-8-sig")

            subject_mean_df = (
                subject_seed_df
                .groupby(["dataset", "protocol", "backbone", "ablation", "subject", "subject_index_zero_based"], as_index=False)
                .agg(
                    accuracy_mean=("accuracy", "mean"),
                    accuracy_std=("accuracy", "std"),
                    cohen_kappa_mean=("cohen_kappa", "mean"),
                    cohen_kappa_std=("cohen_kappa", "std"),
                    balanced_accuracy_mean=("balanced_accuracy", "mean"),
                    balanced_accuracy_std=("balanced_accuracy", "std"),
                    macro_f1_mean=("macro_f1", "mean"),
                    macro_f1_std=("macro_f1", "std"),
                    train_time_sec_mean=("train_time_sec", "mean"),
                    train_time_sec_std=("train_time_sec", "std"),
                    n_seeds=("seed", "count"),
                )
            )
            subject_mean_csv = os.path.join(cli_args.csv_dir, f"{csv_prefix}_subject_mean_metrics.csv")
            subject_mean_df.to_csv(subject_mean_csv, index=False, encoding="utf-8-sig")

            seed_summary_df = pd.DataFrame(seed_summary_rows)
            seed_summary_csv = os.path.join(cli_args.csv_dir, f"{csv_prefix}_seed_summary_metrics.csv")
            seed_summary_df.to_csv(seed_summary_csv, index=False, encoding="utf-8-sig")

            summary_row = {
                "dataset": data_name,
                "protocol": "CV",
                "backbone": backbone_name,
                "ablation": getattr(args, "ablation", "full"),
                "n_subjects": N,
                "n_seeds": len(seeds),
                "accuracy_mean": total_mean,
                "accuracy_std_seed_mean": total_std,
                "cohen_kappa_mean": kappa_mean,
                "cohen_kappa_std_seed_mean": kappa_std,
                "balanced_accuracy_mean": balacc_mean,
                "balanced_accuracy_std_seed_mean": balacc_std,
                "macro_f1_mean": f1_mean,
                "macro_f1_std_seed_mean": f1_std,
            }

            for i, v in enumerate(subject_mean.tolist(), start=1):
                summary_row[f"s{i}"] = v

            summary_df = pd.DataFrame([summary_row])
            summary_csv = os.path.join(cli_args.csv_dir, f"{csv_prefix}_summary_metrics.csv")
            summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
            overall_rows.append(summary_row)

            args.log.record('\n' + '#' * 20 + 'final CV results' + '#' * 20)
            args.log.record("Subject mean Accuracy:")
            args.log.record(str(subject_mean))
            args.log.record(f'Accuracy = {total_mean}% ± {total_std}%')
            args.log.record("Subject mean Kappa:")
            args.log.record(str(kappa_subject_mean))
            args.log.record(f"Cohen's Kappa = {kappa_mean} ± {kappa_std}")
            args.log.record("Subject mean Balanced Accuracy:")
            args.log.record(str(balacc_subject_mean))
            args.log.record(f'Balanced Accuracy = {balacc_mean}% ± {balacc_std}%')
            args.log.record("Subject mean Macro-F1:")
            args.log.record(str(f1_subject_mean))
            args.log.record(f'Macro-F1 = {f1_mean}% ± {f1_std}%')

            print(f"\n🎉 {data_name}-{backbone_name}-{getattr(args, 'ablation', 'full')} CV实验完成!")
            print(f"📊 Accuracy = {total_mean}% ± {total_std}%")
            print(f"📊 Cohen's Kappa = {kappa_mean} ± {kappa_std}")
            print(f"📊 Balanced Accuracy = {balacc_mean}% ± {balacc_std}%")
            print(f"📊 Macro-F1 = {f1_mean}% ± {f1_std}%")
            print(f"✅ Fold metrics saved to: {fold_csv}")
            print(f"✅ Subject-seed metrics saved to: {subject_seed_csv}")
            print(f"✅ Subject-mean metrics saved to: {subject_mean_csv}")
            print(f"✅ Seed-summary metrics saved to: {seed_summary_csv}")
            print(f"✅ Overall-summary metrics saved to: {summary_csv}")

    if overall_rows:
        all_summary_csv = os.path.join(
            cli_args.csv_dir,
            f"cv_results_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        )
        pd.DataFrame(overall_rows).to_csv(all_summary_csv, index=False, encoding="utf-8-sig")
        print(f"\n📁 所有CV汇总结果已保存到: {all_summary_csv}")
