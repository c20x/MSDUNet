import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================
# 基础模块
# =========================

class DoubleConv(nn.Module):
    """标准 U-Net 的 DoubleConv 块"""
    def __init__(self, in_ch, out_ch, norm='bn'):
        super().__init__()
        Norm = nn.BatchNorm2d if norm == 'bn' else nn.InstanceNorm2d
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            Norm(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            Norm(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


# =========================
# 仅 DT-CWT 的边界注意力模块
# =========================

def _soft_shrink_pos(x, tau):
    # 只保留正向高于 tau 的能量
    return F.relu(x - tau)


class BoundaryAttentionDTCWT(nn.Module):
    """
    使用 DT-CWT 提取边界高频能量，生成 A ∈ [0,1] (B,1,H,W)

    流程：
      x -> DTCWTForward(J=1) -> 高频 yh[0] (多方向复数系数)
        -> 幅值 mag (B,C,O,H/2,W/2)
        -> 上采样到 (H,W)，方向做 softmax pooling
        -> M (B,C,H,W)
        -> 能量归一 + 软阈值 + 平滑
        -> 1x1 Conv + Sigmoid -> A (B,1,H,W)
    """
    def __init__(self,
                 in_ch,
                 shrink_tau=0.7,
                 temp=1.2,
                 energy_norm='mad',   # 'mad' 或 'l2'
                 pool_tau=1.0,
                 smooth_ks=3):
        super().__init__()
        self.shrink_tau = shrink_tau
        self.temp = temp
        self.energy_norm = energy_norm
        self.pool_tau = pool_tau

        self.smooth = nn.AvgPool2d(
            smooth_ks, stride=1, padding=smooth_ks // 2
        ) if smooth_ks > 0 else nn.Identity()

        self.to_attn = nn.Conv2d(in_ch, 1, kernel_size=1, bias=True)

        # 只保留 DT-CWT
        try:
            from pytorch_wavelets import DTCWTForward  # type: ignore
            self.dtcwt = DTCWTForward(J=1)
        except Exception as e:
            raise RuntimeError(
                "BoundaryAttentionDTCWT 需要 pytorch_wavelets.DTCWTForward，"
                "请确认已安装 pytorch_wavelets 和 pywavelets（pywt）"
            ) from e

    @staticmethod
    def _mad_norm(x, eps=1e-6):
        # x: (B,C,H,W)
        med = x.flatten(2).median(dim=-1)[0].view(x.size(0), x.size(1), 1, 1)
        mad = (x - med).abs().flatten(2).median(dim=-1)[0].view(x.size(0), x.size(1), 1, 1)
        return x / (mad + eps)

    @staticmethod
    def _l2_norm(x, eps=1e-6):
        s = torch.sqrt((x * x).mean(dim=(2, 3), keepdim=True) + eps)
        return x / s

    def _dtcwt_mag(self, x):
        """
        x: (B,C,H,W)
        return mag: (B,C,O,H/2,W/2), O=6
        """
        yl, yh = self.dtcwt(x)      # len(yh)=1
        y = yh[0]                   # (B,C,6,H/2,W/2,2) 或 (B,6,C,H/2,W/2,2)
        if y.dim() != 6 or y.size(-1) != 2:
            raise RuntimeError("Unexpected DTCWT output shape: {}".format(y.shape))

        # 处理 (B,6,C,...) 的情况
        if y.size(1) == 6:
            # (B,6,C,H,W,2) -> (B,C,6,H,W,2)
            y = y.permute(0, 2, 1, 3, 4, 5).contiguous()

        real, imag = y[..., 0], y[..., 1]      # (B,C,6,H/2,W/2)
        mag = torch.sqrt(real * real + imag * imag + 1e-6)
        return mag

    def forward(self, x):
        """
        x: (B,C,H,W)
        return A: (B,1,H,W)
        """
        B, C, H, W = x.shape

        # 1) 高频幅值
        mag = self._dtcwt_mag(x)          # (B,C,O,H/2,W/2)
        Bm, Cm, O, Hh, Wh = mag.shape
        assert Bm == B and Cm == C

        # 2) 上采样到 (H,W)，保留方向维
        mag_flat = mag.view(B, C * O, Hh, Wh)
        mag_up = F.interpolate(mag_flat, size=(H, W),
                               mode='bilinear', align_corners=False)
        mags = mag_up.view(B, C, O, H, W)    # (B,C,O,H,W)

        # 3) 方向 softmax pooling
        alpha = F.softmax(mags / self.pool_tau, dim=2)   # (B,C,O,H,W)
        M = (alpha * mags).sum(dim=2)                    # (B,C,H,W)

        # 4) 能量归一 + 软阈值 + 平滑
        if self.energy_norm == 'mad':
            M = self._mad_norm(M)
        else:
            M = self._l2_norm(M)

        M = _soft_shrink_pos(M, self.shrink_tau)
        M = self.smooth(M)

        # 5) 1x1 Conv + Sigmoid
        A = torch.sigmoid(self.to_attn(M) / self.temp)   # (B,1,H,W)
        A = A.clamp(0.0, 1.0)  # 注意：非 inplace，避免 autograd 版本问题
        return A


# =========================
# 编码器 Stage：多尺度 + 可选 A-gating + 可选 SE-like
# =========================

class EncoderStage(nn.Module):
    """
    编码器单层：

      输入: x (B,in_ch,H,W) or (B,in_ch,H/2,W/2)
      可选 with_pool: 先 MaxPool

      内部:
        1) base 特征: DoubleConv(in_ch -> out_ch)
        2) BoundaryAttentionDTCWT(base_feat) -> A_l (B,1,H',W')
        3) 多尺度膨胀卷积:
           - 如果 use_ms_gating=False:
               concat 多尺度 -> Norm -> ReLU -> 1x1 Conv -> Norm -> ReLU
           - 如果 use_ms_gating=True:
               用 A_l 生成空间可变的分支权重 α_k，做加权和
        4) 如果 use_se=True:
               SE-like 边界通道注意力 (通道权重由全局 & 边界统计决定)

      返回:
        out_l: (B,out_ch,H',W')
        A_l:   (B,1,H',W')
    """
    def __init__(self,
                 in_ch,
                 out_ch,
                 norm='bn',
                 dilations=(1, 2, 3),
                 use_ms_gating=False,
                 use_se=False,
                 with_pool=False,
                 use_attn=True,
                 shrink_tau=0.7,
                 temp=1.2,
                 energy_norm='mad',
                 pool_tau=1.0,
                 smooth_ks=3,
                 se_reduction=4):
        super().__init__()
        self.with_pool = with_pool
        self.pool = nn.MaxPool2d(2) if with_pool else None

        self.base = DoubleConv(in_ch, out_ch, norm)
        self.use_ms_gating = use_ms_gating
        self.use_se = use_se

        # 边界注意力 A
        if use_attn:
            self.attn = BoundaryAttentionDTCWT(
                out_ch,
                shrink_tau=shrink_tau,
                temp=temp,
                energy_norm=energy_norm,
                pool_tau=pool_tau,
                smooth_ks=smooth_ks
            )
        else:
            self.attn = None

        Norm = nn.BatchNorm2d if norm == 'bn' else nn.InstanceNorm2d

        # 多尺度膨胀卷积
        self.dilations = dilations
        self.ms_convs = nn.ModuleList([
            nn.Conv2d(out_ch, out_ch, 3,
                      padding=d, dilation=d, bias=False)
            for d in dilations
        ])

        if not use_ms_gating:
            self.ms_norm = Norm(out_ch * len(dilations))
            self.fuse = nn.Conv2d(out_ch * len(dilations),
                                  out_ch, 1, bias=False)
            self.fuse_norm = Norm(out_ch)
        else:
            # 用 A 产生每个 dilation 分支的空间权重
            self.alpha_conv = nn.Conv2d(1, len(dilations),
                                        kernel_size=3, padding=1)

        # SE-like 边界通道注意力
        if use_se:
            hidden = max(out_ch // se_reduction, 8)
            self.se_fc1 = nn.Linear(2 * out_ch, hidden)
            self.se_fc2 = nn.Linear(hidden, out_ch)

    def forward(self, x):
        if self.with_pool:
            x = self.pool(x)

        # 1) base 特征
        feat = self.base(x)           # (B,out_ch,H,W)
        B, C, H, W = feat.shape

        # 2) 边界注意力 A_l
        if self.attn is not None:
            A = self.attn(feat)       # (B,1,H,W)
        else:
            A = torch.zeros(B, 1, H, W,
                            device=feat.device,
                            dtype=feat.dtype)

        # 3) 多尺度卷积
        ms_feats = []
        for conv in self.ms_convs:
            f = conv(feat)
            f = F.relu(f, inplace=True)
            ms_feats.append(f)        # 每个 (B,C,H,W)

        if self.use_ms_gating:
            # A -> α_k(B,K,H,W)
            K = len(ms_feats)
            alpha = self.alpha_conv(A)          # (B,K,H,W)
            alpha = F.softmax(alpha, dim=1)     # 每个像素处，对 K 个尺度 softmax

            out = 0
            for i in range(K):
                out = out + ms_feats[i] * alpha[:, i:i+1, :, :]
        else:
            ms = torch.cat(ms_feats, dim=1)     # (B,C*K,H,W)
            ms = self.ms_norm(ms)
            ms = F.relu(ms, inplace=True)

            out = self.fuse(ms)                 # (B,C,H,W)
            out = self.fuse_norm(out)
            out = F.relu(out, inplace=True)

        # 4) SE-like 边界通道注意力
        if self.use_se:
            F_edge = out * A                           # (B,C,H,W)
            g_reg = F.adaptive_avg_pool2d(out, 1).view(B, C)
            g_edge = F.adaptive_avg_pool2d(F_edge, 1).view(B, C)
            g = torch.cat([g_reg, g_edge], dim=1)      # (B,2C)

            z = F.relu(self.se_fc1(g), inplace=True)   # (B,hidden)
            w = torch.sigmoid(self.se_fc2(z)).view(B, C, 1, 1)
            out = out * w

        return out, A




class BoundarySkipBlock(nn.Module):
    """
    BSB 完整版：在 skip 上做更强的边界残差 refine
      edge_feat = Conv_edge(skip)   -> (B, C_mid, H, W)
      A_feat    = Conv_A(A_up)      -> (B, C_mid, H, W)
      mod       = edge_feat * A_feat
      res       = Conv_res(mod)     -> (B, C_skip, H, W)
      skip_ref  = skip + tanh(gamma) * res
    """
    def __init__(self, c_skip, c_mid=None, norm='bn', gamma_init=0.3):
        super().__init__()
        Norm = nn.BatchNorm2d if norm == 'bn' else nn.InstanceNorm2d
        if c_mid is None:
            c_mid = max(c_skip // 2, 8)

        self.conv_edge = nn.Sequential(
            nn.Conv2d(c_skip, c_mid, 3, padding=1, bias=False),
            Norm(c_mid),
            nn.ReLU(inplace=True),
        )
        self.conv_A = nn.Sequential(
            nn.Conv2d(1, c_mid, 3, padding=1, bias=False),
            Norm(c_mid),
            nn.ReLU(inplace=True),
        )
        self.conv_res = nn.Sequential(
            nn.Conv2d(c_mid, c_skip, 3, padding=1, bias=False),
            Norm(c_skip),
            nn.ReLU(inplace=True),
        )
        self.gamma = nn.Parameter(torch.tensor(gamma_init, dtype=torch.float32))

    def forward(self, skip, A=None):
        if A is None:
            return skip
        B, C, H, W = skip.shape
        A_up = F.interpolate(A, size=(H, W), mode='bilinear', align_corners=False)

        edge_feat = self.conv_edge(skip)
        A_feat = self.conv_A(A_up)
        mod = edge_feat * A_feat
        res = self.conv_res(mod)

        gamma_eff = torch.tanh(self.gamma)  # (-1, 1)
        return skip + gamma_eff * res


# =========================
# BSB-Lite：跳跃连接上的边界残差 refine
# =========================

class BoundarySkipLite(nn.Module):
    """
    BSB-Lite（第一梯队）：在 skip 上做轻量残差边界 refine。

      skip_ref = skip + α * A_up * Conv(skip)

    其中 α 通过 tanh 限制在 (-1,1)，防止过于激进。
    """
    def __init__(self,
                 c_skip,
                 norm='bn',
                 alpha_init=0.2):
        super().__init__()
        Norm = nn.BatchNorm2d if norm == 'bn' else nn.InstanceNorm2d
        self.conv = nn.Sequential(
            nn.Conv2d(c_skip, c_skip, kernel_size=3, padding=1, bias=False),
            Norm(c_skip),
            nn.ReLU(inplace=True),
        )
        self.alpha = nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))

    def forward(self, skip, A=None):
        if A is None:
            return skip

        B, C, H, W = skip.shape
        A_up = F.interpolate(A, size=(H, W),
                             mode='bilinear', align_corners=False)  # (B,1,H,W)

        edge = self.conv(skip)     # (B,C,H,W)
        alpha_eff = torch.tanh(self.alpha)
        skip_ref = skip + alpha_eff * A_up * edge
        return skip_ref


class UpBlock(nn.Module):
    """
    解码上采样模块，支持三种模式：
      - bsb_mode='none'：不改 skip
      - bsb_mode='lite'：BoundarySkipLite
      - bsb_mode='full'：BoundarySkipBlock（完整版）
    """
    def __init__(self,
                 in_ch,
                 skip_ch,
                 out_ch,
                 norm='bn',
                 bilinear=True,
                 use_bsb=False,
                 bsb_mode='lite',       # 'none' | 'lite' | 'full'
                 alpha_init=0.2,        # lite 用
                 gamma_init=0.3):       # full 用
        super().__init__()
        self.use_bsb = use_bsb
        self.bsb_mode = bsb_mode

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
            self.conv_up = nn.Conv2d(in_ch, in_ch, kernel_size=1)
        else:
            self.up = nn.ConvTranspose2d(in_ch, in_ch, kernel_size=2, stride=2)
            self.conv_up = nn.Identity()

        # 依据模式构建对应 BSB
        self.bsb_lite = None
        self.bsb_full = None
        if use_bsb:
            if bsb_mode == 'lite':
                self.bsb_lite = BoundarySkipLite(skip_ch, norm=norm, alpha_init=alpha_init)
            elif bsb_mode == 'full':
                self.bsb_full = BoundarySkipBlock(skip_ch, c_mid=None, norm=norm, gamma_init=gamma_init)

        self.conv = DoubleConv(in_ch + skip_ch, out_ch, norm=norm)

    def forward(self, low_feat, skip, A=None):
        x = self.up(low_feat)
        x = self.conv_up(x)

        # 尺寸对齐
        diffY = skip.size(2) - x.size(2)
        diffX = skip.size(3) - x.size(3)
        if diffY != 0 or diffX != 0:
            x = F.pad(x, [diffX // 2, diffX - diffX // 2,
                          diffY // 2, diffY - diffY // 2])

        # 选择性 refine skip
        if self.use_bsb and A is not None:
            if self.bsb_mode == 'lite' and self.bsb_lite is not None:
                skip = self.bsb_lite(skip, A)
            elif self.bsb_mode == 'full' and self.bsb_full is not None:
                skip = self.bsb_full(skip, A)
            # 'none' 或者没提供 A：不改 skip

        x = torch.cat([skip, x], dim=1)
        out = self.conv(x)
        return out



# =========================
# 整体网络：多尺度编码 + DT-CWT 边界注意力 + 可选 BSB & gating & SE
# =========================

class MSDUNet(nn.Module):
    """
    一个可配置的 U-Net 结构：

    - Encoder（4 层）:
        enc1: in -> b
        enc2: b -> 2b
        enc3: 2b -> 4b
        enc4: 4b -> 8b
      每层都：
        * base DoubleConv
        * (可选) DT-CWT 计算 A_l
        * 多尺度膨胀卷积:
            - 默认 concat + 1x1 fuse
            - (可选) A_l 控制多尺度分支权重 (gating)
        * (可选) SE-like 边界通道注意力

    - Bottom:
        DoubleConv(8b -> 16b)

    - Decoder（4 层）:
        up1: 16b + 8b(skip4) -> 8b   （对应 A4）
        up2: 8b  + 4b(skip3) -> 4b   （对应 A3）
        up3: 4b  + 2b(skip2) -> 2b   （对应 A2）
        up4: 2b  + b (skip1) -> b    （对应 A1）
      每个 UpBlock 可选：
        * 是否对 skip 使用 BSB-Lite（用对应尺度的 A_l）

    - 输出:
        logits: (B,n_classes,H,W)
        attn_maps: {
            'A1','A2','A3','A4','A_full'
        }

    关键开关参数：
      attn_levels:       哪几层 encoder 计算 A_l（默认 (1,2,3,4)）
      ms_gating_levels:  哪几层启用多尺度 A-gating
      se_levels:          哪几层启用 SE-like 边界通道注意力
      use_bsb:           是否启用 BSB-Lite
      bsb_levels:        哪几层 skip 上用 BSB（1 对应最浅的 skip1，4 对应最深的 skip4）

    示例（只用第一梯队：最后两层 skip 用 BSB-Lite）：
      model = UNet_MS_DTCWT_Flex(
          n_channels=1,
          n_classes=1,
          base_ch=32,
          use_bsb=True,
          bsb_levels=(1, 2),          # 只在 skip1、skip2 上用 BSB
          ms_gating_levels=(),        # 不启用 encoder gating
          se_levels=(),               # 不启用 SE-like
      )
    """
    def __init__(self,
                 n_channels=1,
                 n_classes=1,
                 base_ch=64,
                 norm='bn',
                 # 哪几层计算 A_l
                 attn_levels=(1, 2, 3, 4),
                 # 哪几层 encoder 用 A 做多尺度 gating
                 ms_gating_levels=(2, 3, 4),
                 # 哪几层 encoder 用 SE-like 通道注意力
                 se_levels=(),
                 # BSB-Lite 开关 & 使用层
                 use_bsb=True,
                 bsb_levels=(1, 2),
                 bsb_mode='lite',         # ← 新增：'lite'（默认）或 'full' 或 'none'
                 bsb_alpha_init=0.2,      # lite 的强度
                 bsb_gamma_init=0.3,      # full 的强度
                 # 多尺度膨胀设置
                 ms_dilations=(1, 2, 3),
                 # DT-CWT A 的超参
                 shrink_tau=0.7,
                 temp=1.2,
                 energy_norm='mad',
                 pool_tau=1.0,
                 smooth_ks=3,
                 # BSB 的初始强度
                ):
        super().__init__()

        self.attn_levels = set(attn_levels)
        self.ms_gating_levels = set(ms_gating_levels)
        self.se_levels = set(se_levels)
        self.use_bsb = use_bsb
        self.bsb_levels = set(bsb_levels)

        b = base_ch

        # ------- Encoder 四层 -------
        self.enc1 = EncoderStage(
            in_ch=n_channels,
            out_ch=b,
            norm=norm,
            dilations=ms_dilations,
            use_ms_gating=(1 in self.ms_gating_levels),
            use_se=(1 in self.se_levels),
            with_pool=False,
            use_attn=(1 in self.attn_levels),
            shrink_tau=shrink_tau,
            temp=temp,
            energy_norm=energy_norm,
            pool_tau=pool_tau,
            smooth_ks=smooth_ks,
        )
        self.enc2 = EncoderStage(
            in_ch=b,
            out_ch=2 * b,
            norm=norm,
            dilations=ms_dilations,
            use_ms_gating=(2 in self.ms_gating_levels),
            use_se=(2 in self.se_levels),
            with_pool=True,
            use_attn=(2 in self.attn_levels),
            shrink_tau=shrink_tau,
            temp=temp,
            energy_norm=energy_norm,
            pool_tau=pool_tau,
            smooth_ks=smooth_ks,
        )
        self.enc3 = EncoderStage(
            in_ch=2 * b,
            out_ch=4 * b,
            norm=norm,
            dilations=ms_dilations,
            use_ms_gating=(3 in self.ms_gating_levels),
            use_se=(3 in self.se_levels),
            with_pool=True,
            use_attn=(3 in self.attn_levels),
            shrink_tau=shrink_tau,
            temp=temp,
            energy_norm=energy_norm,
            pool_tau=pool_tau,
            smooth_ks=smooth_ks,
        )
        self.enc4 = EncoderStage(
            in_ch=4 * b,
            out_ch=8 * b,
            norm=norm,
            dilations=ms_dilations,
            use_ms_gating=(4 in self.ms_gating_levels),
            use_se=(4 in self.se_levels),
            with_pool=True,
            use_attn=(4 in self.attn_levels),
            shrink_tau=shrink_tau,
            temp=temp,
            energy_norm=energy_norm,
            pool_tau=pool_tau,
            smooth_ks=smooth_ks,
        )

        # ------- Bottleneck -------
        self.bottom = DoubleConv(8 * b, 16 * b, norm)

        # ------- Decoder + BSB-Lite -------
        # up1 对应 skip4/A4，up4 对应 skip1/A1
        self.up1 = UpBlock(
            in_ch=16 * b, skip_ch=8 * b, out_ch=8 * b, norm=norm,
            use_bsb=(use_bsb and (4 in self.bsb_levels)),
            bsb_mode=bsb_mode,              # ★ 传入
            alpha_init=bsb_alpha_init,
            gamma_init=bsb_gamma_init,
        )
        self.up2 = UpBlock(
            in_ch=8 * b, skip_ch=4 * b, out_ch=4 * b, norm=norm,
            use_bsb=(use_bsb and (3 in self.bsb_levels)),
            bsb_mode=bsb_mode,
            alpha_init=bsb_alpha_init,
            gamma_init=bsb_gamma_init,
        )
        self.up3 = UpBlock(
            in_ch=4 * b, skip_ch=2 * b, out_ch=2 * b, norm=norm,
            use_bsb=(use_bsb and (2 in self.bsb_levels)),
            bsb_mode=bsb_mode,
            alpha_init=bsb_alpha_init,
            gamma_init=bsb_gamma_init,
        )
        self.up4 = UpBlock(
            in_ch=2 * b, skip_ch=b, out_ch=b, norm=norm,
            use_bsb=(use_bsb and (1 in self.bsb_levels)),
            bsb_mode=bsb_mode,
            alpha_init=bsb_alpha_init,
            gamma_init=bsb_gamma_init,
        )


        self.outc = nn.Conv2d(b, n_classes, kernel_size=1)

    def forward(self, x):
        x1, a1 = self.enc1(x)
        x2, a2 = self.enc2(x1)
        x3, a3 = self.enc3(x2)
        x4, a4 = self.enc4(x3)
        x5 = self.bottom(F.max_pool2d(x4, kernel_size=2))
        y = self.up1(x5, x4, a4 if 4 in self.bsb_levels else None)
        y = self.up2(y, x3, a3 if 3 in self.bsb_levels else None)
        y = self.up3(y, x2, a2 if 2 in self.bsb_levels else None)
        y = self.up4(y, x1, a1 if 1 in self.bsb_levels else None)
        maps = [a1, a2, a3, a4]
        full = torch.stack([
            F.interpolate(a, size=x.shape[-2:], mode="bilinear", align_corners=False)
            for a in maps
        ]).mean(dim=0)
        return self.outc(y), dict(A1=a1, A2=a2, A3=a3, A4=a4, A_full=full)


class ConstantPrior(nn.Module):
    def forward(self, x):
        return x.new_full((x.shape[0], 1, x.shape[2], x.shape[3]), 0.5)


class LearnedPrior(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.to_attn = original.to_attn
        self.temp = original.temp

    def forward(self, x):
        return torch.sigmoid(self.to_attn(x) / self.temp)


def make_model(variant='full'):
    if variant not in ('full', 'constant', 'learned'):
        raise ValueError(variant)
    # Initialize all shared weights before replacing the four prior generators.
    model = MSDUNet(n_channels=1, n_classes=1, base_ch=64, use_bsb=True,
                    bsb_levels=(1, 2, 3, 4), bsb_mode='full',
                    ms_gating_levels=(1,), se_levels=(1, 2, 3, 4))
    for stage in (model.enc1, model.enc2, model.enc3, model.enc4):
        if variant == 'constant':
            stage.attn = ConstantPrior()
        elif variant == 'learned':
            stage.attn = LearnedPrior(stage.attn)
    return model
