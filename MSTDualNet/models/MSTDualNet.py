import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .DBConformer import (
        PatchEmbeddingTemporal,
        PatchEmbeddingSpatial,
        Gate_FC,
        TransformerEncoder,
        ResidualAdd,
        FeedForwardBlock,
    )
except ImportError:
    from DBConformer import (
        PatchEmbeddingTemporal,
        PatchEmbeddingSpatial,
        Gate_FC,
        TransformerEncoder,
        ResidualAdd,
        FeedForwardBlock,
    )


class TemporalSSMBlock(nn.Module):
    def __init__(self, emb_size, d_conv=3, drop_p=0.1):
        super().__init__()
        self.dw_conv = nn.Conv1d(
            in_channels=emb_size,
            out_channels=emb_size,
            kernel_size=d_conv,
            padding=d_conv // 2,
            groups=emb_size,
        )
        self.in_proj = nn.Linear(emb_size, 2 * emb_size)
        self.out_proj = nn.Linear(emb_size, emb_size)
        self.dropout = nn.Dropout(drop_p)

    def forward(self, x):
        x_conv = x.transpose(1, 2)
        x_conv = self.dw_conv(x_conv)
        x_conv = x_conv.transpose(1, 2)
        u, v = torch.chunk(self.in_proj(x_conv), 2, dim=-1)
        y = u * torch.sigmoid(v)
        y = self.out_proj(y)
        y = self.dropout(y)
        return y


class SSMEncoderBlock(nn.Sequential):
    def __init__(
        self,
        emb_size,
        drop_p=0.5,
        forward_expansion=4,
        forward_drop_p=0.5,
    ):
        super().__init__(
            ResidualAdd(
                nn.Sequential(
                    nn.LayerNorm(emb_size),
                    TemporalSSMBlock(emb_size, d_conv=3, drop_p=drop_p),
                    nn.Dropout(drop_p),
                )
            ),
            ResidualAdd(
                nn.Sequential(
                    nn.LayerNorm(emb_size),
                    FeedForwardBlock(
                        emb_size,
                        expansion=forward_expansion,
                        drop_p=forward_drop_p,
                    ),
                    nn.Dropout(forward_drop_p),
                )
            ),
        )


class SSMEncoder(nn.Sequential):
    def __init__(self, depth, emb_size):
        super().__init__(*[SSMEncoderBlock(emb_size) for _ in range(depth)])


class CrossAttentionBlock(nn.Module):
    def __init__(self, emb_size, num_heads=4, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=emb_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ln = nn.LayerNorm(emb_size)

    def forward(self, q, kv):
        attn_out, _ = self.attn(q, kv, kv)
        out = self.ln(q + attn_out)
        return out


class MultiScaleSSMEncoder(nn.Module):
    def __init__(
        self,
        emb_size,
        depth=2,
        num_scales=3,
        drop_fuse=0.1,
        use_residual=True,
        use_scale_pos_emb=False,
        max_len=512,
    ):
        super().__init__()
        if num_scales < 1:
            raise ValueError("num_scales must be at least 1.")
        self.num_scales = num_scales
        self.emb_size = emb_size
        self.use_residual = use_residual
        self.use_scale_pos_emb = use_scale_pos_emb
        self.encoders = nn.ModuleList(
            [SSMEncoder(depth, emb_size) for _ in range(num_scales)]
        )
        if use_scale_pos_emb:
            self.scale_pos_emb = nn.ParameterList(
                [
                    nn.Parameter(torch.randn(1, max_len, emb_size) * 0.02)
                    for _ in range(num_scales)
                ]
            )
        else:
            self.scale_pos_emb = None
        self.fuse = nn.Linear(emb_size * num_scales, emb_size)
        self.drop = nn.Dropout(drop_fuse) if drop_fuse and drop_fuse > 0 else nn.Identity()
        self.ln = nn.LayerNorm(emb_size)

    @staticmethod
    def _downsample_ceil(x):
        x = x.transpose(1, 2)
        x = F.avg_pool1d(x, kernel_size=2, stride=2, ceil_mode=True)
        return x.transpose(1, 2)

    @staticmethod
    def _upsample_to(x, target_len):
        x = x.transpose(1, 2)
        x = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
        return x.transpose(1, 2)

    def _add_scale_pos(self, x, level):
        if self.scale_pos_emb is None:
            return x
        length = x.size(1)
        return x + self.scale_pos_emb[level][:, :length, :]

    def forward(self, x):
        length0 = x.size(1)
        feats_up = []
        x_level = x
        for level in range(self.num_scales):
            x_in = self._add_scale_pos(x_level, level)
            h = self.encoders[level](x_in)
            h_up = self._upsample_to(h, target_len=length0)
            feats_up.append(h_up)
            if level < self.num_scales - 1 and x_level.size(1) > 1:
                x_level = self._downsample_ceil(x_level)
        x_multi = torch.cat(feats_up, dim=-1)
        x_out = self.fuse(x_multi)
        x_out = self.drop(x_out)
        if self.use_residual:
            x_out = x + x_out
        x_out = self.ln(x_out)
        return x_out


class PrototypeHead(nn.Module):
    def __init__(self, in_dim, n_classes, num_prototypes=2, use_linear=True):
        super().__init__()
        self.in_dim = in_dim
        self.n_classes = n_classes
        self.num_prototypes = num_prototypes
        self.use_linear = use_linear
        if use_linear:
            self.fc = nn.Linear(in_dim, n_classes)
        self.prototypes = nn.Parameter(torch.randn(n_classes * num_prototypes, in_dim))

    def forward(self, x):
        batch_size = x.size(0)
        x_norm = F.normalize(x, dim=-1)
        proto = F.normalize(self.prototypes, dim=-1)
        sim = torch.matmul(x_norm, proto.t())
        sim = sim.view(batch_size, self.n_classes, self.num_prototypes)
        logits_proto = sim.mean(dim=-1)
        if self.use_linear:
            logits = self.fc(x) + logits_proto
        else:
            logits = logits_proto
        return x, logits


class LinearClassificationHead(nn.Module):
    def __init__(self, in_dim, n_classes):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes)

    def forward(self, x):
        return x, self.fc(x)


class MultiKernelConvBlock(nn.Module):
    def __init__(
        self,
        n_channels,
        temp_kernel_lengths=(16, 32, 64),
        F1=16,
        D=2,
        pool_length_1=8,
        pool_length_2=7,
        dropout=0.3,
        d_group=16,
    ):
        super().__init__()
        self.n_groups = len(temp_kernel_lengths)
        self.d_model = d_group * self.n_groups
        self.temporal_convs = nn.ModuleList()
        for k in temp_kernel_lengths:
            if k % 2 == 0:
                pad = (k // 2 - 1, k // 2)
            else:
                pad = (k // 2, k // 2)
            self.temporal_convs.append(
                nn.Sequential(
                    nn.ConstantPad2d((pad[0], pad[1], 0, 0), 0.0),
                    nn.Conv2d(1, F1, (1, k), bias=False),
                    nn.BatchNorm2d(F1),
                )
            )
        F2 = F1 * self.n_groups * D
        self.channel_dw_conv = nn.Sequential(
            nn.Conv2d(
                in_channels=F1 * self.n_groups,
                out_channels=F2,
                kernel_size=(n_channels, 1),
                bias=False,
                groups=F1 * self.n_groups,
            ),
            nn.BatchNorm2d(F2),
            nn.ELU(),
        )
        self.pool1 = nn.AvgPool2d((1, pool_length_1))
        self.drop1 = nn.Dropout(dropout)
        if self.d_model != F2:
            self.channel_reduction_2 = nn.Sequential(
                nn.Conv2d(F2, self.d_model, (1, 1), bias=False, groups=self.n_groups),
                nn.BatchNorm2d(self.d_model),
            )
        else:
            self.channel_reduction_2 = nn.Identity()
        self.temporal_conv_2 = nn.Sequential(
            nn.Conv2d(
                self.d_model,
                self.d_model,
                (1, 16),
                padding="same",
                bias=False,
                groups=self.n_groups,
            ),
            nn.BatchNorm2d(self.d_model),
            nn.ELU(),
        )
        self.pool2 = nn.AvgPool2d((1, pool_length_2))
        self.drop2 = nn.Dropout(dropout)

    @property
    def out_channels(self):
        return self.d_model

    def forward(self, x):
        x = x.unsqueeze(1)
        feats = [conv(x) for conv in self.temporal_convs]
        x = torch.cat(feats, dim=1)
        x = self.channel_dw_conv(x)
        x = self.pool1(x)
        x = self.drop1(x)
        x = self.channel_reduction_2(x)
        x = self.temporal_conv_2(x)
        x = self.pool2(x)
        x = self.drop2(x)
        return x.squeeze(2)


class MSTDualNet(nn.Module):
    def __init__(
        self,
        args,
        emb_size=40,
        tem_depth=2,
        chn_depth=2,
        chn=22,
        n_classes=2,
    ):
        super().__init__()
        self.args = args
        self.data_name = args.data_name
        self.D = getattr(args, "emb_size", emb_size)
        self.C = args.chn
        self.P = args.time_sample_num // args.patch_size
        self.branch = getattr(args, "branch", "all")
        self.gate_flag = getattr(args, "gate_flag", False)
        self.chn_atten_flag = getattr(args, "chn_atten_flag", True)
        self.use_cross_attn = getattr(args, "use_cross_attn", True)
        self.cross_attn_dir = getattr(args, "cross_attn_dir", "bi")
        self.cross_attn_bi_mode = getattr(args, "cross_attn_bi_mode", "sequential")
        self.use_prototypes = getattr(args, "use_prototypes", True)
        self.use_mk_aux = getattr(args, "use_mk_aux", True)
        self.mk_lambda = getattr(args, "mk_lambda", 0.3)
        tem_depth = getattr(args, "transformer_depth_tem", tem_depth)
        chn_depth = getattr(args, "transformer_depth_chn", chn_depth)
        n_classes = getattr(args, "class_num", n_classes)
        self.embedding = PatchEmbeddingTemporal(
            data_name=args.data_name,
            in_planes=args.chn,
            out_planes=self.D,
            kernel_size=63,
            radix=1,
            patch_size=args.patch_size,
            time_points=args.time_sample_num,
            num_classes=args.class_num,
        )
        self.channel_embedding = PatchEmbeddingSpatial(
            spa_dim=args.spa_dim,
            emb_size=self.D,
        )
        self.posemb_flag = getattr(args, "posemb_flag", True)
        if self.posemb_flag:
            self.pos_embedding_temporal = nn.Parameter(torch.randn(1, self.P, self.D))
            self.pos_embedding_spatial = nn.Parameter(torch.randn(1, self.C, self.D))
        temporal_type = getattr(args, "temporal_type", "ms_ssm")
        if temporal_type == "ssm":
            self.temporal_encoder = SSMEncoder(tem_depth, self.D)
        elif temporal_type == "ms_ssm":
            self.temporal_encoder = MultiScaleSSMEncoder(
                emb_size=self.D,
                depth=2,
                num_scales=3,
                drop_fuse=0.1,
                use_residual=True,
                use_scale_pos_emb=False,
                max_len=max(self.P, 64),
            )
        elif temporal_type == "transformer":
            self.temporal_encoder = TransformerEncoder(tem_depth, self.D)
        else:
            raise ValueError(f"Unknown temporal_type: {temporal_type}")
        self.spatial_transformer = TransformerEncoder(chn_depth, self.D)
        if self.use_cross_attn and self.branch == "all":
            cross_heads = getattr(args, "cross_num_heads", 4)
            self.cross_t_from_s = CrossAttentionBlock(self.D, cross_heads, dropout=0.1)
            self.cross_s_from_t = CrossAttentionBlock(self.D, cross_heads, dropout=0.1)
        if self.chn_atten_flag:
            self.spatial_attn_pool = nn.Sequential(
                nn.Linear(self.D, self.D),
                nn.Tanh(),
                nn.Linear(self.D, 1),
            )
        if self.gate_flag and self.branch == "all":
            self.gate_fc = Gate_FC(self.D)
        if self.branch in ["temporal", "spatial"]:
            head_in_dim = self.D
        else:
            head_in_dim = self.D if self.gate_flag else self.D * 2
        if self.use_prototypes:
            self.classifier = PrototypeHead(
                in_dim=head_in_dim,
                n_classes=n_classes,
                num_prototypes=getattr(args, "num_prototypes", 2),
                use_linear=getattr(args, "proto_use_linear", True),
            )
        else:
            self.classifier = LinearClassificationHead(head_in_dim, n_classes)
        self.mk_block = None
        self.mk_pool = None
        self.mk_classifier = None
        if self.use_mk_aux:
            self.mk_block = MultiKernelConvBlock(
                n_channels=args.chn,
                temp_kernel_lengths=getattr(args, "mk_kernel_lengths", (16, 32, 64)),
                F1=getattr(args, "mk_F1", 16),
                D=getattr(args, "mk_D", 2),
                pool_length_1=getattr(args, "mk_pool1", 8),
                pool_length_2=getattr(args, "mk_pool2", 7),
                dropout=getattr(args, "mk_dropout", 0.3),
                d_group=getattr(args, "mk_d_group", 16),
            )
            self.mk_pool = nn.AdaptiveAvgPool1d(1)
            self.mk_classifier = nn.Linear(self.mk_block.out_channels, n_classes)
        self._freeze_unused_branches()

    @staticmethod
    def _set_requires_grad(module, flag):
        if module is None:
            return
        if isinstance(module, nn.Parameter):
            module.requires_grad_(flag)
            return
        for p in module.parameters():
            p.requires_grad_(flag)

    def _freeze_unused_branches(self):
        branch = str(self.branch).lower()
        if branch == "temporal":
            self._set_requires_grad(self.channel_embedding, False)
            self._set_requires_grad(self.spatial_transformer, False)
            if hasattr(self, "pos_embedding_spatial"):
                self.pos_embedding_spatial.requires_grad_(False)
            if hasattr(self, "spatial_attn_pool"):
                self._set_requires_grad(self.spatial_attn_pool, False)
        elif branch == "spatial":
            self._set_requires_grad(self.embedding, False)
            self._set_requires_grad(self.temporal_encoder, False)
            if hasattr(self, "pos_embedding_temporal"):
                self.pos_embedding_temporal.requires_grad_(False)
            if self.use_mk_aux:
                self._set_requires_grad(self.mk_block, False)
                self._set_requires_grad(self.mk_pool, False)
                self._set_requires_grad(self.mk_classifier, False)
                self.use_mk_aux = False
                self.mk_block = None
                self.mk_pool = None
                self.mk_classifier = None
                self.mk_lambda = 0.0
        elif branch == "all":
            pass
        else:
            raise ValueError(f"Unknown branch: {self.branch}")

    def _compute_mk_aux_logits(self, x):
        if not self.use_mk_aux:
            return None
        mk_seq = self.mk_block(x)
        mk_vec = self.mk_pool(mk_seq).squeeze(-1)
        logits_aux = self.mk_classifier(mk_vec)
        return logits_aux

    def _encode_temporal(self, x):
        x_tem = self.embedding(x)
        if self.posemb_flag:
            x_tem = x_tem + self.pos_embedding_temporal[:, : x_tem.size(1), :]
        x_tem = self.temporal_encoder(x_tem)
        return x_tem

    def _encode_spatial(self, x):
        x_spa = self.channel_embedding(x)
        if self.posemb_flag:
            x_spa = x_spa + self.pos_embedding_spatial[:, : x_spa.size(1), :]
        x_spa = self.spatial_transformer(x_spa)
        return x_spa

    def _pool_spatial(self, x_spa):
        if self.chn_atten_flag:
            attn_scores = self.spatial_attn_pool(x_spa)
            attn_weights = torch.softmax(attn_scores, dim=1)
            x_s = torch.sum(attn_weights * x_spa, dim=1)
        else:
            x_s = x_spa.mean(dim=1)
        return x_s

    def forward(self, x):
        x = x.squeeze(1)
        branch = str(self.branch).lower()
        if branch == "temporal":
            logits_aux = self._compute_mk_aux_logits(x)
            x_tem = self._encode_temporal(x)
            x_fused = x_tem.mean(dim=1)
            x_fused, out = self.classifier(x_fused)
            if logits_aux is not None:
                out = out + self.mk_lambda * logits_aux
            return x_fused, out
        if branch == "spatial":
            x_spa = self._encode_spatial(x)
            x_fused = self._pool_spatial(x_spa)
            x_fused, out = self.classifier(x_fused)
            return x_fused, out
        if branch == "all":
            logits_aux = self._compute_mk_aux_logits(x)
            x_tem = self._encode_temporal(x)
            x_spa = self._encode_spatial(x)
            if self.use_cross_attn:
                direction = self.cross_attn_dir.lower()
                if direction in ["t2c", "time2channel", "time->channel", "time_to_channel"]:
                    x_tem = self.cross_t_from_s(x_tem, x_spa)
                elif direction in ["c2t", "channel2time", "channel->time", "channel_to_time"]:
                    x_spa = self.cross_s_from_t(x_spa, x_tem)
                elif direction in ["bi", "both", "bidirectional"]:
                    if self.cross_attn_bi_mode == "parallel":
                        x_tem_new = self.cross_t_from_s(x_tem, x_spa)
                        x_spa_new = self.cross_s_from_t(x_spa, x_tem)
                        x_tem, x_spa = x_tem_new, x_spa_new
                    else:
                        x_tem = self.cross_t_from_s(x_tem, x_spa)
                        x_spa = self.cross_s_from_t(x_spa, x_tem)
                else:
                    raise ValueError(f"Unknown cross_attn_dir: {self.cross_attn_dir}")
            x_t = x_tem.mean(dim=1)
            x_s = self._pool_spatial(x_spa)
            if self.gate_flag:
                gate = torch.sigmoid(self.gate_fc(torch.cat([x_t, x_s], dim=-1)))
                x_fused = gate * x_s + (1.0 - gate) * x_t
            else:
                x_fused = torch.cat([x_t, x_s], dim=-1)
            x_fused, out = self.classifier(x_fused)
            if logits_aux is not None:
                out = out + self.mk_lambda * logits_aux
            return x_fused, out
        raise ValueError(f"Unknown branch: {self.branch}")
