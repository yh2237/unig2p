"""UniG2P-NAR: Non-Autoregressive 4x-Upsampled CTC + Token-Level Top-1 Sparse MoE G2P model."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class NarConfig:
    enc_vocab: int = 288
    dec_vocab: int = 512  # +1 for CTC blank at id 0 -> logits dim = dec_vocab + 1 (or reuse pad=0 as CTC blank!)
    max_len: int = 192
    d_model: int = 320
    n_heads: int = 4
    n_layers: int = 6
    n_experts: int = 8
    d_expert: int = 512
    d_shared: int = 256
    upsample: int = 4
    d_refiner: int = 192
    n_refiner: int = 2
    dropout: float = 0.08
    moe_every: int = 2  # Place Sparse MoE on odd layers (layers 1, 3, 5 -> 3 MoE layers * 8 experts = 24 experts!)
    self_cond_ctc: bool = False  # Intermediate CTC + probability feedback into upper encoder layers
    self_cond_layer: int = 3  # 0-based encoder layer index after which self-conditioning is applied
    self_cond_layer2: int = -1  # Optional 2nd self-conditioning layer (e.g. 5 for Layer 6); -1 disables


class ByteCharEmbedding(nn.Module):
    """Tokenizer-free UTF-8 4-byte character embedding + multi-scale local Conv stem."""

    def __init__(self, cfg: NarConfig):
        super().__init__()
        self.byte_emb = nn.Embedding(cfg.enc_vocab, cfg.d_model // 2, padding_idx=0)
        self.proj = nn.Linear((cfg.d_model // 2) * 4, cfg.d_model, bias=False)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.dw3 = nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=3, padding=1, groups=cfg.d_model)
        self.dw5 = nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=5, padding=2, groups=cfg.d_model)
        self.stem_pw = nn.Linear(cfg.d_model, cfg.d_model)

        pos = torch.arange(cfg.max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, cfg.d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / cfg.d_model))
        pe = torch.zeros(cfg.max_len, cfg.d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, src_bytes: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        # src_bytes: [B, L, 4]
        B, L, _ = src_bytes.shape
        e = self.byte_emb(src_bytes).reshape(B, L, -1)
        x = self.norm(self.proj(e))
        # Broadcast target <lang> (pos 1) and <fmt> (pos 2) embeddings onto every token!
        cond = x[:, 1:2, :] + x[:, 2:3, :]
        x = x + cond + self.pe[:, :L, :]
        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        xt = x.transpose(1, 2)
        c = F.silu(self.dw3(xt) + self.dw5(xt)).transpose(1, 2)
        out = x + self.stem_pw(c)
        if pad_mask is not None:
            out = out.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        return out


class TokenSparseMoEFFN(nn.Module):
    """DeepSeek-style Shared FFN + Token-level Top-1 Sparse MoE FFN (true sparse per-expert MatMul in ONNX!)."""

    def __init__(self, d_model: int, n_experts: int, d_expert: int, d_shared: int, dropout: float = 0.08):
        super().__init__()
        self.n_experts = n_experts
        self.router = nn.Linear(d_model, n_experts, bias=False)
        # Lightweight always-on shared FFN
        self.s_fc1 = nn.Linear(d_model, d_shared)
        self.s_fc2 = nn.Linear(d_shared, d_model)
        # Specialized routed experts
        self.e_fc1 = nn.ModuleList([nn.Linear(d_model, d_expert) for _ in range(n_experts)])
        self.e_fc2 = nn.ModuleList([nn.Linear(d_expert, d_model) for _ in range(n_experts)])
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [B, L, D]
        B, L, D = x.shape
        x_flat = x.reshape(B * L, D)
        shared_out = self.s_fc2(self.drop(F.silu(self.s_fc1(x_flat))))

        logits = self.router(x_flat)  # [N, E]
        probs = F.softmax(logits, dim=-1)
        top_w, top_idx = probs.max(dim=-1)  # [N], [N]

        # Auxiliary load-balancing loss (Switch Transformer style)
        if self.training:
            if pad_mask is not None:
                valid = (~pad_mask.reshape(-1)).float()
                denom = valid.sum().clamp_min(1.0)
                mean_p = (probs * valid.unsqueeze(-1)).sum(0) / denom
                one_hot = F.one_hot(top_idx, self.n_experts).float()
                frac_tok = (one_hot * valid.unsqueeze(-1)).sum(0) / denom
            else:
                mean_p = probs.mean(0)
                frac_tok = F.one_hot(top_idx, self.n_experts).float().mean(0)
            aux_loss = self.n_experts * (mean_p * frac_tok).sum()
        else:
            aux_loss = x.new_zeros(())

        # True sparse dispatch: each expert only processes its routed tokens (0 FLOPs on empty [0, D] in ORT!)
        routed_out = torch.zeros_like(x_flat)
        for e in range(self.n_experts):
            idx = torch.nonzero(top_idx == e, as_tuple=False).reshape(-1)
            xe = x_flat.index_select(0, idx)
            ye = self.e_fc2[e](self.drop(F.silu(self.e_fc1[e](xe))))
            ye = ye * top_w.index_select(0, idx).unsqueeze(-1)
            routed_out = routed_out.index_add(0, idx, ye)

        return (shared_out + routed_out).reshape(B, L, D), aux_loss, top_idx.reshape(B, L)


class DenseFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.08):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(F.silu(self.fc1(x))))


class NarEncoderBlock(nn.Module):
    """Pre-Norm Bidirectional Self-Attention + DepthwiseConv1d(k=5) + Dense or Token-Sparse-MoE FFN."""

    def __init__(self, cfg: NarConfig, use_moe: bool):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.scale = self.head_dim ** -0.5
        self.use_moe = use_moe

        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, cfg.d_model * 3)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.drop1 = nn.Dropout(cfg.dropout)

        self.norm_c = nn.LayerNorm(cfg.d_model)
        self.dw = nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=5, padding=2, groups=cfg.d_model)
        self.pw = nn.Linear(cfg.d_model, cfg.d_model)
        self.drop_c = nn.Dropout(cfg.dropout)

        self.norm2 = nn.LayerNorm(cfg.d_model)
        if use_moe:
            self.ffn = TokenSparseMoEFFN(cfg.d_model, cfg.n_experts, cfg.d_expert, cfg.d_shared, cfg.dropout)
        else:
            self.ffn = DenseFFN(cfg.d_model, cfg.d_model * 2, cfg.dropout)
        self.drop2 = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None):
        B, L, D = x.shape
        y = self.norm1(x)
        qkv = self.qkv(y).view(B, L, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if pad_mask is not None:
            scores = scores.masked_fill(pad_mask[:, None, None, :], -1e4)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.drop1(self.proj(out))

        yc = self.norm_c(x)
        if pad_mask is not None:
            yc = yc.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        c = self.dw(yc.transpose(1, 2)).transpose(1, 2)
        if pad_mask is not None:
            c = c.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        x = x + self.drop_c(self.pw(F.silu(c)))

        yf = self.norm2(x)
        if self.use_moe:
            fo, aux, top_idx = self.ffn(yf, pad_mask)
            x = x + self.drop2(fo)
            return x, aux, top_idx
        x = x + self.drop2(self.ffn(yf))
        return x, x.new_zeros(()), None


class RefinerBlock(nn.Module):
    """Lightweight Conv1d(k=5) + FFN refiner operating at 4x upsampled frame rate (zero attention O(T^2) cost!)."""

    def __init__(self, dim: int, dropout: float = 0.08):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.dw = nn.Conv1d(dim, dim, kernel_size=5, padding=2, groups=dim)
        self.pw = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, up_pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        y = self.norm1(x)
        if up_pad_mask is not None:
            y = y.masked_fill(up_pad_mask, 0.0)
        c = self.dw(y.transpose(1, 2)).transpose(1, 2)
        if up_pad_mask is not None:
            c = c.masked_fill(up_pad_mask, 0.0)
        x = x + self.drop(self.pw(F.silu(c)))
        yf = self.norm2(x)
        x = x + self.drop(self.fc2(self.drop(F.silu(self.fc1(yf)))))
        if up_pad_mask is not None:
            x = x.masked_fill(up_pad_mask, 0.0)
        return x


class UniG2PNarModel(nn.Module):
    """Single-pass Non-Autoregressive 4x-CTC + Token-Level Top-1 Sparse MoE G2P model."""

    def __init__(self, cfg: NarConfig | None = None):
        super().__init__()
        self.cfg = cfg or NarConfig()
        self.emb = ByteCharEmbedding(self.cfg)
        self.layers = nn.ModuleList([
            NarEncoderBlock(self.cfg, use_moe=((i + 1) % self.cfg.moe_every == 0))
            for i in range(self.cfg.n_layers)
        ])
        self.enc_norm = nn.LayerNorm(self.cfg.d_model)
        self.upsample_proj = nn.Linear(self.cfg.d_model, self.cfg.upsample * self.cfg.d_refiner)
        self.refiners = nn.ModuleList([RefinerBlock(self.cfg.d_refiner, self.cfg.dropout) for _ in range(self.cfg.n_refiner)])
        self.out_norm = nn.LayerNorm(self.cfg.d_refiner)
        # Token 0 = CTC blank (which matches <pad>=0 in codec; valid target tokens are 4..dec_vocab-1)
        self.ctc_head = nn.Linear(self.cfg.d_refiner, self.cfg.dec_vocab)

        if self.cfg.self_cond_ctc:
            self.inter_norm = nn.LayerNorm(self.cfg.d_model)
            self.inter_upsample = nn.Linear(self.cfg.d_model, self.cfg.upsample * self.cfg.d_refiner)
            self.inter_head = nn.Linear(self.cfg.d_refiner, self.cfg.dec_vocab)
            self.cond_proj = nn.Linear(self.cfg.dec_vocab, self.cfg.d_model)
            nn.init.zeros_(self.cond_proj.weight)
            nn.init.zeros_(self.cond_proj.bias)
            if self.cfg.self_cond_layer2 >= 0:
                self.inter_norm_2 = nn.LayerNorm(self.cfg.d_model)
                self.inter_upsample_2 = nn.Linear(self.cfg.d_model, self.cfg.upsample * self.cfg.d_refiner)
                self.inter_head_2 = nn.Linear(self.cfg.d_refiner, self.cfg.dec_vocab)
                self.cond_proj_2 = nn.Linear(self.cfg.dec_vocab, self.cfg.d_model)
                nn.init.zeros_(self.cond_proj_2.weight)
                nn.init.zeros_(self.cond_proj_2.bias)

    def _apply_self_cond(
        self,
        x: torch.Tensor,
        pad_mask: torch.Tensor | None,
        inter_norm: nn.LayerNorm,
        inter_upsample: nn.Linear,
        inter_head: nn.Linear,
        cond_proj: nn.Linear,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = x.shape[0]
        x_mid = inter_norm(x[:, 3:, :])
        Lb_mid = x_mid.shape[1]
        u_mid = F.silu(inter_upsample(x_mid)).reshape(B, Lb_mid * self.cfg.upsample, self.cfg.d_refiner)
        inter_logits = inter_head(u_mid)
        probs = F.softmax(inter_logits, dim=-1).reshape(B, Lb_mid, self.cfg.upsample, self.cfg.dec_vocab).mean(dim=2)
        cond = cond_proj(probs)
        if pad_mask is not None:
            cond = cond.masked_fill(pad_mask[:, 3:].unsqueeze(-1), 0.0)
        zero_hdr = torch.zeros_like(x[:, :3, :])
        return x + torch.cat([zero_hdr, cond], dim=1), inter_logits

    def forward(self, src_bytes: torch.Tensor, pad_mask: torch.Tensor | None = None, return_inter: bool = False):
        B, L, _ = src_bytes.shape
        x = self.emb(src_bytes, pad_mask)
        aux_total = x.new_zeros(())
        routes = []
        inter_list: list[torch.Tensor] = []
        for idx, blk in enumerate(self.layers):
            x, aux, top_idx = blk(x, pad_mask)
            aux_total = aux_total + aux
            if top_idx is not None:
                routes.append(top_idx)
            if self.cfg.self_cond_ctc and idx == self.cfg.self_cond_layer:
                x, il1 = self._apply_self_cond(
                    x, pad_mask, self.inter_norm, self.inter_upsample, self.inter_head, self.cond_proj
                )
                inter_list.append(il1)
            if self.cfg.self_cond_ctc and self.cfg.self_cond_layer2 >= 0 and idx == self.cfg.self_cond_layer2:
                x, il2 = self._apply_self_cond(
                    x, pad_mask, self.inter_norm_2, self.inter_upsample_2, self.inter_head_2, self.cond_proj_2
                )
                inter_list.append(il2)
        x = self.enc_norm(x)
        x_body = x[:, 3:, :]
        if pad_mask is not None:
            x_body = x_body.masked_fill(pad_mask[:, 3:].unsqueeze(-1), 0.0)
        Lb = x_body.shape[1]
        up_pad_mask = (
            pad_mask[:, 3:].unsqueeze(-1).expand(B, Lb, self.cfg.upsample).reshape(B, Lb * self.cfg.upsample, 1)
            if pad_mask is not None
            else None
        )
        u = F.silu(self.upsample_proj(x_body)).reshape(B, Lb * self.cfg.upsample, self.cfg.d_refiner)
        if up_pad_mask is not None:
            u = u.masked_fill(up_pad_mask, 0.0)
        for ref in self.refiners:
            u = ref(u, up_pad_mask)
        logits = self.ctc_head(self.out_norm(u))
        if return_inter:
            if not inter_list:
                return logits, aux_total, routes, None
            if len(inter_list) == 1:
                return logits, aux_total, routes, inter_list[0]
            return logits, aux_total, routes, inter_list
        return logits, aux_total, routes


def upcycle_nar_state_dict(
    src_sd: dict[str, torch.Tensor],
    dst_model: UniG2PNarModel,
    noise_std: float = 1e-3,
    seed: int = 42,
) -> tuple[int, int]:
    """Sparse-upcycle a smaller MoE UniG2PNarModel checkpoint (e.g. 16 -> 32 experts + Self-Cond CTC)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dst_sd = dst_model.state_dict()
    new_sd: dict[str, torch.Tensor] = {}
    copied = 0
    upcycled = 0

    for k, dst_t in dst_sd.items():
        if k in src_sd and src_sd[k].shape == dst_t.shape and ".ffn.e_fc2." not in k:
            new_sd[k] = src_sd[k].to(dtype=dst_t.dtype, device=dst_t.device).clone()
            copied += 1
            continue

        # 1. Upcycle MoE router weights [src_E, D] -> [dst_E, D]
        if k.endswith(".ffn.router.weight") and k in src_sd:
            src_w = src_sd[k].to(dtype=dst_t.dtype, device=dst_t.device)
            src_e, dst_e = src_w.shape[0], dst_t.shape[0]
            if dst_e > src_e and dst_e % src_e == 0:
                reps = dst_e // src_e
                w = src_w.repeat(reps, 1)
                if noise_std > 0:
                    noise = torch.randn(w.shape, generator=gen, dtype=torch.float32).to(dtype=w.dtype, device=w.device) * noise_std
                    noise[:src_e] = 0.0
                    w = w + noise
                new_sd[k] = w
                upcycled += 1
                continue

        # 2. Upcycle MoE expert weights e_fc1.{e}.* / e_fc2.{e}.* from e % src_e
        if ".ffn.e_fc" in k:
            parts = k.split(".")
            # e.g. layers.1.ffn.e_fc1.18.weight
            try:
                fc_idx = next(i for i, p in enumerate(parts) if p in ("e_fc1", "e_fc2"))
                fc_name = parts[fc_idx]
                e_idx = int(parts[fc_idx + 1])
                router_key = ".".join(parts[:fc_idx]) + ".router.weight"
                if router_key in src_sd:
                    src_e = src_sd[router_key].shape[0]
                    dst_e = dst_sd[router_key].shape[0]
                    reps = dst_e // src_e if (dst_e > src_e and dst_e % src_e == 0) else 1
                    src_parts = list(parts)
                    src_parts[fc_idx + 1] = str(e_idx % src_e)
                    src_k = ".".join(src_parts)
                    if src_k in src_sd and src_sd[src_k].shape == dst_t.shape:
                        w = src_sd[src_k].to(dtype=dst_t.dtype, device=dst_t.device).clone()
                        # Compensate for softmax denominator scaling by `reps` when router rows are duplicated
                        if fc_name == "e_fc2" and reps > 1:
                            w = w * float(reps)
                        if e_idx >= src_e and noise_std > 0 and k.endswith(".weight"):
                            noise = torch.randn(w.shape, generator=gen, dtype=torch.float32).to(dtype=w.dtype, device=w.device) * noise_std
                            w = w + noise
                        new_sd[k] = w
                        upcycled += 1
                        continue
            except (StopIteration, ValueError):
                pass

        inter_map = {
            "inter_norm.weight": "enc_norm.weight",
            "inter_norm.bias": "enc_norm.bias",
            "inter_upsample.weight": "upsample_proj.weight",
            "inter_upsample.bias": "upsample_proj.bias",
            "inter_head.weight": "ctc_head.weight",
            "inter_head.bias": "ctc_head.bias",
            "inter_norm_2.weight": "enc_norm.weight",
            "inter_norm_2.bias": "enc_norm.bias",
            "inter_upsample_2.weight": "upsample_proj.weight",
            "inter_upsample_2.bias": "upsample_proj.bias",
            "inter_head_2.weight": "ctc_head.weight",
            "inter_head_2.bias": "ctc_head.bias",
        }
        if k in inter_map and inter_map[k] in src_sd and src_sd[inter_map[k]].shape == dst_t.shape:
            new_sd[k] = src_sd[inter_map[k]].to(dtype=dst_t.dtype, device=dst_t.device).clone()
            upcycled += 1
            continue

        # Zero-init residual projections of newly added Refiner blocks so step-0 output matches source exactly
        if k.startswith("refiners.") and (
            k.endswith(".pw.weight")
            or k.endswith(".pw.bias")
            or k.endswith(".fc2.weight")
            or k.endswith(".fc2.bias")
        ):
            new_sd[k] = torch.zeros_like(dst_t)
            upcycled += 1
            continue

        new_sd[k] = dst_t.clone()

    dst_model.load_state_dict(new_sd, strict=True)
    return copied, upcycled


class NarOnnxExportWrapper(nn.Module):
    """Export-clean single-pass inference wrapper supporting dynamic [B, L, 4] batches."""

    def __init__(self, model: UniG2PNarModel):
        super().__init__()
        self.model = model

    def forward(self, src_bytes: torch.Tensor) -> torch.Tensor:
        pad_mask = src_bytes[:, :, 0] == 0
        logits, _, _ = self.model(src_bytes, pad_mask)
        return logits.argmax(dim=-1)


def ctc_greedy_decode(token_ids: list[int] | np.ndarray, blank_id: int = 0) -> list[int]:
    """Standard CTC collapse: remove consecutive duplicates, then drop blank_id (0)."""
    out = []
    prev = -1
    for t in token_ids:
        ti = int(t)
        if ti != prev:
            if ti != blank_id:
                out.append(ti)
            prev = ti
    return out


def export_nar_onnx(
    model: UniG2PNarModel,
    spec: dict,
    out_path: str | Path,
    quantize_int8: bool = True,
) -> Path:
    """Export UniG2PNarModel to a standalone self-contained ONNX file compatible with UniG2POnnx.from_file."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m_cpu = model.eval().cpu()
    wrap = NarOnnxExportWrapper(m_cpu).eval()
    dummy = torch.tensor(
        [
            [[1, 0, 0, 0], [16, 0, 0, 0], [25, 0, 0, 0], [97, 0, 0, 0], [98, 0, 0, 0], [2, 0, 0, 0]],
            [[1, 0, 0, 0], [17, 0, 0, 0], [27, 0, 0, 0], [99, 0, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0]],
        ],
        dtype=torch.int64,
    )

    with tempfile.TemporaryDirectory() as td:
        fp32_path = Path(td) / "nar_fp32.onnx"
        torch.onnx.export(
            wrap,
            (dummy,),
            str(fp32_path),
            input_names=["src_bytes"],
            output_names=["ctc_ids"],
            dynamic_axes={"src_bytes": {0: "batch", 1: "seq"}, "ctc_ids": {0: "batch", 1: "out_seq"}},
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        if quantize_int8:
            raw_out = Path(td) / "nar_int8.onnx"
            quantize_dynamic(
                str(fp32_path),
                str(raw_out),
                weight_type=QuantType.QInt8,
                per_channel=True,
                op_types_to_quantize=["MatMul"],
            )
        else:
            raw_out = fp32_path

        proto = onnx.load(str(raw_out))
        meta = {
            "arch": "nar_ctc",
            "dec_layers": 0,
            "n_heads": m_cpu.cfg.n_heads,
            "head_dim": m_cpu.cfg.d_model // m_cpu.cfg.n_heads,
            "batched_nar": True,
            "nar_config": asdict(m_cpu.cfg),
        }
        for k, v in (("unig2p.spec", json.dumps(spec, ensure_ascii=False)), ("unig2p.meta", json.dumps(meta))):
            entry = proto.metadata_props.add()
            entry.key = k
            entry.value = v
        onnx.checker.check_model(proto, full_check=True)
        onnx.save(proto, str(out_path))
    return out_path
