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

from ptflops import get_model_complexity_info
from utils.data_augment import data_aug
from utils.contrastive_loss import NTXentLoss
from utils.network import (
    backbone_net,
    backbone_net_deep,
    backbone_net_shallow,
    backbone_net_ifnet,
    backbone_net_fbcnet,
    backbone_net_adfcnn,
    backbone_net_conformer,
    backbone_net_dbconformer,
    backbone_net_fbmsnet,
    backbone_net_ifmambanet,
    backbone_net_mscformer,
    backbone_net_msvtnet,
    encoder,
    projector
)

try:
    from utils.network import backbone_net_CTNet
except Exception:
    backbone_net_CTNet = None
from utils.LogRecord import LogRecord
from utils.dataloader import read_mi_within_tar
from utils.utils import fix_random_seed, data_loader_within

warnings.filterwarnings('ignore')
import torch.nn.functional as F


# =========================
# Losses
# =========================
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
    x_t, x_s = torch.chunk(features, 2, dim=-1)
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
            'EEGNet',
            'deep',
            'shallow',
            'ADFCNN',
            'Conformer',
            'DBConformer',
            'MSTDualNet',
            'CTNet',
            'MSCFormer',
            'MSVTNet'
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
    """统计可训练参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_empty_efficiency_metrics(total_params=None):
    return {
        "trainable_params": float(total_params) if total_params is not None else np.nan,
        "ptflops_macs": "N/A",
        "ptflops_params": "N/A",
        "latency_mean_ms": np.nan,
        "latency_std_ms": np.nan,
        "throughput_trials_per_s": np.nan,
        "model_size_mb": np.nan,
        "peak_gpu_memory_mb": np.nan,
        "peak_gpu_reserved_mb": np.nan,
    }


def measure_inference_efficiency(model, input_shape, device, warmup=50, repeat=200):
    model.eval()
    warmup = int(max(warmup, 0))
    repeat = int(max(repeat, 1))

    x = torch.randn((1,) + tuple(input_shape), device=device)

    model_size_mb = sum(
        p.numel() * p.element_size() for p in model.parameters()
    ) / (1024 ** 2)

    times = []

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        with torch.no_grad():
            for _ in range(warmup):
                _ = model(x)

        torch.cuda.synchronize(device)

        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)

        with torch.no_grad():
            for _ in range(repeat):
                starter.record()
                _ = model(x)
                ender.record()
                torch.cuda.synchronize(device)
                times.append(starter.elapsed_time(ender))  # milliseconds

        peak_gpu_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        peak_gpu_reserved_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2)

    else:
        with torch.no_grad():
            for _ in range(warmup):
                _ = model(x)

        with torch.no_grad():
            for _ in range(repeat):
                start = time.perf_counter()
                _ = model(x)
                end = time.perf_counter()
                times.append((end - start) * 1000.0)

        peak_gpu_memory_mb = np.nan
        peak_gpu_reserved_mb = np.nan

    latency_mean_ms = float(np.mean(times))
    latency_std_ms = float(np.std(times))
    throughput = float(1000.0 / latency_mean_ms) if latency_mean_ms > 0 else np.nan

    return {
        "latency_mean_ms": latency_mean_ms,
        "latency_std_ms": latency_std_ms,
        "throughput_trials_per_s": throughput,
        "model_size_mb": float(model_size_mb),
        "peak_gpu_memory_mb": float(peak_gpu_memory_mb),
        "peak_gpu_reserved_mb": float(peak_gpu_reserved_mb),
    }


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


def train_target(args, pbar=None):
    if args.backbone == 'MVCNet':
        return train_target_mvcnet(args, pbar=pbar)
    start_total_time = time.time()

    X_src, y_src, X_tar, y_tar = read_mi_within_tar(args)
    print('X_src, y_src, X_tar, y_tar:', X_src.shape, y_src.shape, X_tar.shape, y_tar.shape)

    if getattr(args, "align", False):
        sqrt_ref_inv = fit_ea_reference_local(X_src)
        X_src = apply_ea_transform_local(X_src, sqrt_ref_inv)
        X_tar = apply_ea_transform_local(X_tar, sqrt_ref_inv)

    dset_loaders = data_loader_within_no_internal_ea(X_src, y_src, X_tar, y_tar, args)

    probe_x, probe_y = next(iter(dset_loaders["source"]))
    if probe_x.dim() == 3:
        real_chn = int(probe_x.shape[1])
        real_T = int(probe_x.shape[2])

        if args.backbone == 'FBCNet' and getattr(args, "fbcnet_drop_last_chan", False):
            real_chn = real_chn - 1

        if args.chn != real_chn or args.time_sample_num != real_T:
            print(
                f"[probe] override args.chn/time_sample_num: {args.chn},{args.time_sample_num} -> {real_chn},{real_T}")

        args.chn = real_chn
        args.time_sample_num = real_T

    if args.data_env == 'gpu' and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f'🚀 训练使用GPU: {torch.cuda.get_device_name()}')
    else:
        device = torch.device('cpu')
        print('📟 训练使用CPU')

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
        netF = netF.to(device)
        netF.eval()
        with torch.no_grad():
            dummy = torch.zeros_like(probe_x[:2]).to(device)
            dummy = adapt_input(dummy, args.backbone, args)

            feat = netF(dummy)
            if isinstance(feat, (tuple, list)):
                feat = feat[0]
            feat = feat.view(feat.size(0), -1)
            args.feature_deep_dim = int(feat.shape[1])

        netF.train()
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
                raise ValueError("CTNet 未实现：请在 utils/network.py 中添加 backbone_net_ctnet(args, return_type='xy')")
            netF, netC = backbone_net_CTNet(args, return_type='xy')
        elif args.backbone == 'MSCFormer':
            netF = backbone_net_mscformer(args, return_type='xy')
            netC = None
        else:
            raise ValueError(f"auto_feature_dim not implemented for backbone={args.backbone}")

    if args.backbone in ['FBCNet', 'Conformer', 'DBConformer', 'MSTDualNet', 'MSCFormer', 'MSVTNet']:
        base_network = netF.to(device)
        optimizer_f = optim.Adam(base_network.parameters(), lr=args.lr)
        optimizer_c = None
    else:
        netF = netF.to(device)
        netC = netC.to(device)
        base_network = nn.Sequential(netF, netC)
        optimizer_f = optim.Adam(netF.parameters(), lr=args.lr)
        optimizer_c = optim.Adam(netC.parameters(), lr=args.lr)

    total_params = count_parameters(base_network)
    print(f"\n📊 Model Parameters (trainable): {total_params:,}")
    args.log.record(f"Model Parameters: {total_params}")

    macs = "N/A"
    ptflops_params = "N/A"
    efficiency_metrics = make_empty_efficiency_metrics(total_params=total_params)

    dummy_raw = torch.zeros(1, args.chn, args.time_sample_num).to(device)
    dummy_adapted = adapt_input(dummy_raw, args.backbone, args)
    input_shape = tuple(dummy_adapted.shape[1:])

    try:
        macs, ptflops_params = get_model_complexity_info(
            base_network,
            input_shape,
            as_strings=True,
            print_per_layer_stat=False,
            verbose=False
        )
        print(f"🎯 Model MACs: {macs}")
        print(f"🎯 ptflops Params: {ptflops_params}")
        args.log.record(f"Model MACs: {macs}")
        args.log.record(f"ptflops Params: {ptflops_params}")
    except Exception as e:
        print(f"⚠️ MACs calculation failed: {e}")
        args.log.record(f"MACs calculation error: {e}")

    efficiency_metrics["ptflops_macs"] = macs
    efficiency_metrics["ptflops_params"] = ptflops_params

    if not getattr(args, "skip_efficiency", False):
        try:
            eff = measure_inference_efficiency(
                model=base_network,
                input_shape=input_shape,
                device=device,
                warmup=getattr(args, "eff_warmup", 50),
                repeat=getattr(args, "eff_repeat", 200),
            )
            efficiency_metrics.update(eff)

            print(
                f"⚡ Inference latency: "
                f"{efficiency_metrics['latency_mean_ms']:.3f} ± "
                f"{efficiency_metrics['latency_std_ms']:.3f} ms/trial"
            )
            print(f"🚀 Throughput: {efficiency_metrics['throughput_trials_per_s']:.2f} trials/s")
            print(f"💾 Model size: {efficiency_metrics['model_size_mb']:.3f} MB")
            print(f"🧠 Peak GPU memory allocated: {efficiency_metrics['peak_gpu_memory_mb']:.3f} MB")
            print(f"🧠 Peak GPU memory reserved: {efficiency_metrics['peak_gpu_reserved_mb']:.3f} MB")

            args.log.record(
                "Inference latency = {:.3f} ± {:.3f} ms/trial".format(
                    efficiency_metrics["latency_mean_ms"],
                    efficiency_metrics["latency_std_ms"],
                )
            )
            args.log.record(
                "Throughput = {:.2f} trials/s".format(
                    efficiency_metrics["throughput_trials_per_s"]
                )
            )
            args.log.record(
                "Model size = {:.3f} MB".format(efficiency_metrics["model_size_mb"])
            )
            args.log.record(
                "Peak GPU memory allocated = {:.3f} MB".format(efficiency_metrics["peak_gpu_memory_mb"])
            )
            args.log.record(
                "Peak GPU memory reserved = {:.3f} MB".format(efficiency_metrics["peak_gpu_reserved_mb"])
            )
        except Exception as e:
            print(f"⚠️ Inference efficiency measurement failed: {e}")
            args.log.record(f"Inference efficiency measurement error: {e}")
    else:
        print("⚡ Inference efficiency measurement skipped by --skip_efficiency")
        args.log.record("Inference efficiency measurement skipped by --skip_efficiency")

    if args.class_num == 2:
        class_weight = torch.tensor([1., args.weight], dtype=torch.float32).to(device)
    else:
        class_weight = None

    if getattr(args, "loss_type", "ce") == "ce":
        criterion = nn.CrossEntropyLoss(weight=class_weight)
    elif args.loss_type == "label_smooth":
        smoothing = getattr(args, "label_smoothing", 0.1)
        criterion = LabelSmoothingCrossEntropy(smoothing=smoothing, weight=class_weight).to(device)
    elif args.loss_type == "focal":
        gamma = getattr(args, "focal_gamma", 2.0)
        alpha = class_weight if class_weight is not None else None
        criterion = FocalLoss(alpha=alpha, gamma=gamma, reduction='mean').to(device)
    else:
        raise ValueError(f"Unknown loss_type: {args.loss_type}")

    max_iter = args.max_epoch * len(dset_loaders["source"])
    interval_iter = max_iter // args.max_epoch
    iter_num = 0
    base_network.train()

    iter_source = iter(dset_loaders["source"])
    acc_t_te = 0.0

    best_acc = 0.0
    metrics_t_te = {
        "acc": 0.0,
        "kappa": 0.0,
        "balanced_acc": 0.0,
        "macro_f1": 0.0,
    }

    while iter_num < max_iter:
        try:
            inputs_source, labels_source = next(iter_source)
        except:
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
            elapsed_time = time.time() - start_total_time
            base_network.eval()
            acc_t_te, y_pred_te, y_true_te, metrics_t_te = cal_acc_comb_compat(
                dset_loaders["target-online"],
                base_network,
                args=args
            )

            print(
                f"[Epoch {current_epoch:3d}/{args.max_epoch}] "
                f"Test Acc: {acc_t_te:.2f}% | "
                f"Kappa: {metrics_t_te['kappa']:.4f} | "
                f"BalAcc: {metrics_t_te['balanced_acc']:.2f}% | "
                f"Macro-F1: {metrics_t_te['macro_f1']:.2f}% | "
                f"Elapsed Time: {elapsed_time:.1f}s"
            )

            if acc_t_te > best_acc:
                best_acc = acc_t_te

            args.log.record(
                'Task: {}, Iter:{}/{}; Acc = {:.2f}%; Kappa = {:.4f}; BalAcc = {:.2f}%; MacroF1 = {:.2f}%'.format(
                    args.task_str,
                    int(iter_num // len(dset_loaders["source"])),
                    int(max_iter // len(dset_loaders["source"])),
                    acc_t_te,
                    metrics_t_te["kappa"],
                    metrics_t_te["balanced_acc"],
                    metrics_t_te["macro_f1"]
                )
            )
            base_network.train()

    total_training_time = time.time() - start_total_time
    print(f'\n✅ Subject {args.idt} training completed.')
    print(
        f'   Final Test Acc = {acc_t_te:.2f}% | '
        f"Kappa = {metrics_t_te['kappa']:.4f} | "
        f"BalAcc = {metrics_t_te['balanced_acc']:.2f}% | "
        f"Macro-F1 = {metrics_t_te['macro_f1']:.2f}% | "
        f'Best Acc = {best_acc:.2f}%'
    )
    print(f'   Total training time: {total_training_time:.2f} s')
    args.log.record(f'Subject {args.idt} total training time: {total_training_time:.2f} s')

    if pbar is not None:
        pbar.set_postfix({'Subject': f'S{args.idt}', 'Seed': args.SEED, 'Acc': f'{acc_t_te:.2f}%'})

    print('saving model...')
    os.makedirs('./runs/' + str(args.data_name) + '/', exist_ok=True)

    if args.align:
        cross_tag = "noCA" if not getattr(args, "use_cross_attn", False) else getattr(args, "cross_attn_dir", "bi")
        tem_tag = getattr(args, "temporal_type", "na")
        branch_tag = getattr(args, "branch", "na")
        proto_tag = "protoON" if getattr(args, "use_prototypes", False) else "protoOFF"
        mk_tag = "mkON" if getattr(args, "use_mk_aux", False) else "mkOFF"
        abl_tag = getattr(args, "ablation", "full")
        save_name = f"{args.backbone}_{abl_tag}_S{args.idt}_seed{args.SEED}_BR{branch_tag}_CA{cross_tag}_TEM{tem_tag}_{proto_tag}_{mk_tag}.ckpt"
        torch.save(base_network.state_dict(), os.path.join("./runs", str(args.data_name), save_name))
    else:
        torch.save(
            base_network.state_dict(),
            f'./runs/{args.data_name}/{args.backbone}_S{args.idt}_seed{args.SEED}_noEA.ckpt'
        )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return acc_t_te, total_training_time, metrics_t_te, efficiency_metrics


SUPPORTED_BACKBONES = [
    "EEGNet", "deep", "shallow", "IFNet", "IFMambaNet",
    "ADFCNN", "Conformer", "DBConformer", "MSTDualNet", "FBMSNet", "FBCNet",
    "CTNet", "MSCFormer", "MSVTNet", "MVCNet"
]
SUPPORTED_DATASETS = ["BNCI2014001", "BNCI2014002", "BNCI2015001", "BNCI2014004"]
SUPPORTED_ABLATIONS = [
    "full",
    "base_transformer",
    "no_spatial",
    "no_temporal",
    "no_dual",
    "no_cross_attn",
    "no_proto",
    "no_mk_aux",
    "single_ssm",
    "transformer_tem",
    "no_decision_enhance",
]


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
        args.feature_deep_dim = 0  # 占位

    elif args.backbone == 'FBMSNet':
        args.in_chans = args.chn
        args.auto_feature_dim = True
        args.feature_deep_dim = 0  # 占位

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
        args.fbcnet_drop_last_chan = (data_name in ['BNCI2015001', 'MI1-7', 'MI1'])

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

        if data_name == 'BNCI2015001' or data_name == 'BNCI2014002':
            args.patch_size = 128
        else:
            args.patch_size = 125

        apply_mstd_ablation(args, getattr(args, "ablation", "full"))

    else:
        raise ValueError(f"Unsupported backbone: {args.backbone}")


def apply_mstd_ablation(args, ablation: str):
    args.ablation = ablation

    args.branch = 'all'
    args.temporal_type = 'ms_ssm'
    args.use_cross_attn = True
    args.cross_attn_dir = 'bi'
    args.use_prototypes = True
    args.proto_use_linear = True
    args.use_mk_aux = True

    if ablation == 'full':
        pass
    elif ablation == 'base_transformer':
        args.branch = 'all'
        args.temporal_type = 'transformer'
        args.use_cross_attn = False
        args.use_prototypes = False
        args.use_mk_aux = False
        args.use_tcn_head = False
        args.use_branch_contrast = False

    elif ablation == 'no_spatial':
        args.branch = 'temporal'
        args.use_cross_attn = False

    elif ablation == 'no_temporal':
        args.branch = 'spatial'
        args.use_cross_attn = False
        args.use_mk_aux = False

    elif ablation == 'no_dual':
        args.branch = 'temporal'
        args.use_cross_attn = False
        args.use_prototypes = False
        args.use_mk_aux = False

    elif ablation == 'no_cross_attn':
        args.use_cross_attn = False

    elif ablation == 'no_proto':
        args.use_prototypes = False

    elif ablation == 'no_mk_aux':
        args.use_mk_aux = False

    elif ablation == 'single_ssm':
        args.temporal_type = 'ssm'

    elif ablation == 'transformer_tem':
        args.temporal_type = 'transformer'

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
        raise ValueError(f"Unknown ablation: {ablation}")

    return args


if __name__ == '__main__':
    cpu_num = 8
    torch.set_num_threads(cpu_num)

    legacy_gpu = None
    if len(sys.argv) >= 2 and sys.argv[1].isdigit():
        legacy_gpu = sys.argv[1]

        sys.argv = [sys.argv[0]] + sys.argv[2:]

    cli = argparse.ArgumentParser()
    cli.add_argument("--datasets", nargs="+", default=["BNCI2014001"], choices=SUPPORTED_DATASETS)
    cli.add_argument("--backbones", nargs="+", default=["MSTDualNet"], choices=SUPPORTED_BACKBONES)
    cli.add_argument("--ablation", type=str, default="full", choices=SUPPORTED_ABLATIONS,
                     help="MSTDualNet ablation setting. Core reviewer ablations: no_spatial, no_temporal, no_dual.")
    cli.add_argument("--gpu", type=str, default=None)
    cli.add_argument("--lr", type=float, default=1e-4)
    cli.add_argument("--batch_size", type=int, default=32)
    cli.add_argument("--max_epoch", type=int, default=200)
    cli.add_argument("--dropoutRate", type=float, default=0.25)
    cli.add_argument("--loss_type", type=str, default="label_smooth", choices=["ce", "label_smooth", "focal"])
    cli.add_argument("--label_smoothing", type=float, default=0.1)
    cli.add_argument("--focal_gamma", type=float, default=2.0)
    cli.add_argument("--lamda1", type=float, default=0.1,
                     help="MVCNet cross-view contrastive loss weight")
    cli.add_argument("--lamda2", type=float, default=0.1,
                     help="MVCNet cross-model contrastive loss weight")
    cli.add_argument("--csv_dir", type=str, default="./results_csv",
                     help="Directory used to save CSV result files")
    cli.add_argument("--eff_warmup", type=int, default=50,
                     help="Number of warm-up forward passes for inference latency measurement")
    cli.add_argument("--eff_repeat", type=int, default=200,
                     help="Number of timed forward passes for inference latency measurement")
    cli.add_argument("--skip_efficiency", action="store_true",
                     help="Skip inference latency / memory measurement")
    cli_args = cli.parse_args()

    gpu_id = cli_args.gpu if cli_args.gpu is not None else legacy_gpu
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    print(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU数量: {torch.cuda.device_count()}")
        print(f"当前GPU: {torch.cuda.current_device()}")
        print(f"GPU名称: {torch.cuda.get_device_name()}")

    seeds = [1, 2, 3, 4, 5]

    for data_name in cli_args.datasets:
        paradigm, N, chn, class_num, time_sample_num, sample_rate, trial_num = get_dataset_cfg(data_name)

        for backbone_name in cli_args.backbones:
            print("\n" + "=" * 80)
            print(f"Dataset: {data_name} | Backbone: {backbone_name} | Ablation: {cli_args.ablation}")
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
                weight=weight,
                ablation=cli_args.ablation
            )

            args.align = True
            args.lr = cli_args.lr
            args.batch_size = cli_args.batch_size
            args.max_epoch = cli_args.max_epoch
            args.dropoutRate = cli_args.dropoutRate

            args.loss_type = cli_args.loss_type
            args.label_smoothing = cli_args.label_smoothing
            args.focal_gamma = cli_args.focal_gamma
            args.lamda1 = cli_args.lamda1
            args.lamda2 = cli_args.lamda2

            args.eff_warmup = cli_args.eff_warmup
            args.eff_repeat = cli_args.eff_repeat
            args.skip_efficiency = cli_args.skip_efficiency

            args.backbone = backbone_name
            args.method = args.backbone + '_' + data_name + '_' + cli_args.ablation

            configure_backbone_args(args, data_name)

            args.data_env = 'gpu' if torch.cuda.is_available() else 'local'
            print(f"训练环境: {args.data_env}")

            total_acc = []
            total_kappa = []
            total_balacc = []
            total_f1 = []

            subject_seed_rows = []
            seed_summary_rows = []

            total_tasks = len(seeds) * N
            main_pbar = tqdm(total=total_tasks, desc=f"{data_name}-{backbone_name} 总体进度", position=0)

            for s in seeds:
                args.SEED = s
                fix_random_seed(args.SEED)
                torch.backends.cudnn.deterministic = True

                args.data = data_name
                args.local_dir = './data/' + str(data_name) + '/'
                args.result_dir = './logs/'

                my_log = LogRecord(args)
                my_log.log_init()
                my_log.record('=' * 50 + '\n' + os.path.basename(__file__) + '\n' + '=' * 50)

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
                    args.log = my_log
                    args.nsamples = math.ceil(args.trial_num / 2 * 0.8)

                    acc, train_time, metrics, efficiency_metrics = train_target(args, pbar=main_pbar)
                    sub_acc_all[idt] = metrics["acc"]
                    sub_kappa_all[idt] = metrics["kappa"]
                    sub_balacc_all[idt] = metrics["balanced_acc"]
                    sub_f1_all[idt] = metrics["macro_f1"]
                    seed_total_time += train_time

                    subject_seed_rows.append({
                        "dataset": data_name,
                        "protocol": "CO",
                        "backbone": backbone_name,
                        "ablation": getattr(args, "ablation", "full"),
                        "seed": s,
                        "subject": idt + 1,
                        "subject_index_zero_based": idt,
                        "accuracy": metrics["acc"],
                        "cohen_kappa": metrics["kappa"],
                        "balanced_accuracy": metrics["balanced_acc"],
                        "macro_f1": metrics["macro_f1"],
                        "train_time_sec": train_time,
                        "max_epoch": args.max_epoch,
                        "lr": args.lr,
                        "batch_size": args.batch_size,
                        "loss_type": getattr(args, "loss_type", "ce"),
                        "label_smoothing": getattr(args, "label_smoothing", None),
                        "trainable_params": efficiency_metrics.get("trainable_params", np.nan),
                        "ptflops_macs": efficiency_metrics.get("ptflops_macs", "N/A"),
                        "ptflops_params": efficiency_metrics.get("ptflops_params", "N/A"),
                        "latency_mean_ms": efficiency_metrics.get("latency_mean_ms", np.nan),
                        "latency_std_ms": efficiency_metrics.get("latency_std_ms", np.nan),
                        "throughput_trials_per_s": efficiency_metrics.get("throughput_trials_per_s", np.nan),
                        "model_size_mb": efficiency_metrics.get("model_size_mb", np.nan),
                        "peak_gpu_memory_mb": efficiency_metrics.get("peak_gpu_memory_mb", np.nan),
                        "peak_gpu_reserved_mb": efficiency_metrics.get("peak_gpu_reserved_mb", np.nan),
                        "eff_warmup": getattr(args, "eff_warmup", None),
                        "eff_repeat": getattr(args, "eff_repeat", None),
                    })

                    seed_pbar.update(1)
                    seed_pbar.set_postfix({'Current': f'S{idt}', 'Acc': f'{sub_acc_all[idt]:.2f}%'})
                    main_pbar.update(1)
                    main_pbar.set_postfix({'Current': f'Seed{s}-S{idt}'})

                seed_pbar.close()
                print(f"   Seed {s} total training time: {seed_total_time:.2f} s")
                args.log.record(f"Seed {s} total training time: {seed_total_time:.2f} s")

                total_acc.append(sub_acc_all)
                total_kappa.append(sub_kappa_all)
                total_balacc.append(sub_balacc_all)
                total_f1.append(sub_f1_all)

                args.log.record("\n==========================================")
                args.log.record("Accuracy per subject:")
                args.log.record(str(np.round(sub_acc_all, 3).tolist()))
                args.log.record("Kappa per subject:")
                args.log.record(str(np.round(sub_kappa_all, 4).tolist()))
                args.log.record("Balanced Accuracy per subject:")
                args.log.record(str(np.round(sub_balacc_all, 3).tolist()))
                args.log.record("Macro-F1 per subject:")
                args.log.record(str(np.round(sub_f1_all, 3).tolist()))
                args.log.record("Seed mean metrics:")
                args.log.record(
                    "Acc = {:.3f}%, Kappa = {:.4f}, BalAcc = {:.3f}%, MacroF1 = {:.3f}%".format(
                        np.mean(sub_acc_all),
                        np.mean(sub_kappa_all),
                        np.mean(sub_balacc_all),
                        np.mean(sub_f1_all)
                    )
                )

                avg_acc = np.round(np.mean(sub_acc_all), 3)
                avg_kappa = np.round(np.mean(sub_kappa_all), 4)
                avg_balacc = np.round(np.mean(sub_balacc_all), 3)
                avg_f1 = np.round(np.mean(sub_f1_all), 3)

                seed_summary_rows.append({
                    "dataset": data_name,
                    "protocol": "CO",
                    "backbone": backbone_name,
                    "ablation": getattr(args, "ablation", "full"),
                    "seed": s,
                    "accuracy_mean": float(np.mean(sub_acc_all)),
                    "cohen_kappa_mean": float(np.mean(sub_kappa_all)),
                    "balanced_accuracy_mean": float(np.mean(sub_balacc_all)),
                    "macro_f1_mean": float(np.mean(sub_f1_all)),
                    "seed_total_train_time_sec": seed_total_time,
                    "latency_mean_ms_mean": float(
                        pd.DataFrame([r for r in subject_seed_rows if r["seed"] == s])["latency_mean_ms"].mean()),
                    "throughput_trials_per_s_mean": float(
                        pd.DataFrame([r for r in subject_seed_rows if r["seed"] == s])[
                            "throughput_trials_per_s"].mean()),
                    "model_size_mb_mean": float(
                        pd.DataFrame([r for r in subject_seed_rows if r["seed"] == s])["model_size_mb"].mean()),
                    "peak_gpu_memory_mb_mean": float(
                        pd.DataFrame([r for r in subject_seed_rows if r["seed"] == s])["peak_gpu_memory_mb"].mean()),
                    "peak_gpu_reserved_mb_mean": float(
                        pd.DataFrame([r for r in subject_seed_rows if r["seed"] == s])["peak_gpu_reserved_mb"].mean()),
                })

                print(
                    f"\n✅ {data_name}-{backbone_name} | Seed {s} 完成! "
                    f"Acc: {avg_acc}% | Kappa: {avg_kappa} | "
                    f"BalAcc: {avg_balacc}% | Macro-F1: {avg_f1}%"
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

            csv_dir = cli_args.csv_dir
            os.makedirs(csv_dir, exist_ok=True)

            csv_prefix = f"{data_name}_{backbone_name}_{getattr(args, 'ablation', 'full')}_CO"

            subject_seed_df = pd.DataFrame(subject_seed_rows)
            subject_seed_csv = os.path.join(csv_dir, f"{csv_prefix}_subject_seed_metrics.csv")
            subject_seed_df.to_csv(subject_seed_csv, index=False, encoding="utf-8-sig")

            subject_mean_df = (
                subject_seed_df
                .groupby(["dataset", "protocol", "backbone", "ablation", "subject", "subject_index_zero_based"],
                         as_index=False)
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
                    trainable_params=("trainable_params", "first"),
                    ptflops_macs=("ptflops_macs", "first"),
                    ptflops_params=("ptflops_params", "first"),
                    latency_mean_ms_mean=("latency_mean_ms", "mean"),
                    latency_mean_ms_std=("latency_mean_ms", "std"),
                    throughput_trials_per_s_mean=("throughput_trials_per_s", "mean"),
                    model_size_mb_mean=("model_size_mb", "mean"),
                    peak_gpu_memory_mb_mean=("peak_gpu_memory_mb", "mean"),
                    peak_gpu_reserved_mb_mean=("peak_gpu_reserved_mb", "mean"),
                    n_seeds=("seed", "count"),
                )
            )
            subject_mean_csv = os.path.join(csv_dir, f"{csv_prefix}_subject_mean_metrics.csv")
            subject_mean_df.to_csv(subject_mean_csv, index=False, encoding="utf-8-sig")

            seed_summary_df = pd.DataFrame(seed_summary_rows)
            seed_summary_csv = os.path.join(csv_dir, f"{csv_prefix}_seed_summary_metrics.csv")
            seed_summary_df.to_csv(seed_summary_csv, index=False, encoding="utf-8-sig")

            summary_df = pd.DataFrame([{
                "dataset": data_name,
                "protocol": "CO",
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
                "trainable_params": subject_seed_df["trainable_params"].iloc[0] if len(subject_seed_df) > 0 else np.nan,
                "ptflops_macs": subject_seed_df["ptflops_macs"].iloc[0] if len(subject_seed_df) > 0 else "N/A",
                "ptflops_params": subject_seed_df["ptflops_params"].iloc[0] if len(subject_seed_df) > 0 else "N/A",
                "latency_mean_ms_mean": float(subject_seed_df["latency_mean_ms"].mean()),
                "latency_mean_ms_std": float(subject_seed_df["latency_mean_ms"].std()),
                "throughput_trials_per_s_mean": float(subject_seed_df["throughput_trials_per_s"].mean()),
                "model_size_mb_mean": float(subject_seed_df["model_size_mb"].mean()),
                "peak_gpu_memory_mb_mean": float(subject_seed_df["peak_gpu_memory_mb"].mean()),
                "peak_gpu_reserved_mb_mean": float(subject_seed_df["peak_gpu_reserved_mb"].mean()),
                "eff_warmup": cli_args.eff_warmup,
                "eff_repeat": cli_args.eff_repeat,
            }])
            summary_csv = os.path.join(csv_dir, f"{csv_prefix}_summary_metrics.csv")
            summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

            args.log.record('\n' + '#' * 20 + 'CSV result files' + '#' * 20)
            args.log.record(f"Subject-seed metrics CSV: {subject_seed_csv}")
            args.log.record(f"Subject-mean metrics CSV: {subject_mean_csv}")
            args.log.record(f"Seed-summary metrics CSV: {seed_summary_csv}")
            args.log.record(f"Overall-summary metrics CSV: {summary_csv}")

            args.log.record('\n' + '#' * 20 + 'final results' + '#' * 20)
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
            args.log.record("Computational efficiency:")
            args.log.record(f"Trainable params = {summary_df['trainable_params'].iloc[0]}")
            args.log.record(f"MACs = {summary_df['ptflops_macs'].iloc[0]}")
            args.log.record(
                "Inference latency = {:.3f} ± {:.3f} ms/trial".format(
                    summary_df['latency_mean_ms_mean'].iloc[0],
                    summary_df['latency_mean_ms_std'].iloc[0],
                )
            )
            args.log.record(
                "Throughput = {:.2f} trials/s".format(
                    summary_df['throughput_trials_per_s_mean'].iloc[0]
                )
            )
            args.log.record(
                "Model size = {:.3f} MB; Peak GPU memory = {:.3f} MB".format(
                    summary_df['model_size_mb_mean'].iloc[0],
                    summary_df['peak_gpu_memory_mb_mean'].iloc[0],
                )
            )

            print(f"\n🎉 {data_name}-{backbone_name} 完成!")
            print(f"📊 Accuracy = {total_mean}% ± {total_std}%")
            print(f"📊 Cohen's Kappa = {kappa_mean} ± {kappa_std}")
            print(f"📊 Balanced Accuracy = {balacc_mean}% ± {balacc_std}%")
            print(f"📊 Macro-F1 = {f1_mean}% ± {f1_std}%")
            print(f"⚙️ Params = {summary_df['trainable_params'].iloc[0]}")
            print(f"⚙️ MACs = {summary_df['ptflops_macs'].iloc[0]}")
            print(
                "⚡ Latency = {:.3f} ± {:.3f} ms/trial".format(
                    summary_df['latency_mean_ms_mean'].iloc[0],
                    summary_df['latency_mean_ms_std'].iloc[0],
                )
            )
            print(f"🚀 Throughput = {summary_df['throughput_trials_per_s_mean'].iloc[0]:.2f} trials/s")
            print(f"💾 Model size = {summary_df['model_size_mb_mean'].iloc[0]:.3f} MB")
            print(f"🧠 Peak GPU memory = {summary_df['peak_gpu_memory_mb_mean'].iloc[0]:.3f} MB")
            print(f"✅ Subject-seed metrics saved to: {subject_seed_csv}")
            print(f"✅ Subject-mean metrics saved to: {subject_mean_csv}")
            print(f"✅ Seed-summary metrics saved to: {seed_summary_csv}")
            print(f"✅ Overall-summary metrics saved to: {summary_csv}")
