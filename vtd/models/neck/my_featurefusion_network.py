# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
TransT FeatureFusionNetwork class.

Copy-paste from torch.nn.Transformer with modifications:
    * positional encodings are passed in MHattention
    * extra LN at the end of encoder is removed
    * decoder returns a stack of activations from all decoding layers
"""
import copy
from typing import Optional

import torch.nn.functional as F
from torch import nn, Tensor


class FeatureFusionNetwork(nn.Module):

    def __init__(self, d_model=1024, nhead=8, num_featurefusion_layers=4,
                 dim_feedforward=2048, dropout=0.1, activation="relu"):
        super().__init__()

        featurefusion_layer = FeatureFusionLayer(d_model, nhead, dim_feedforward, dropout, activation)
        self.encoder = Encoder(featurefusion_layer, num_featurefusion_layers)

        decoderCFA_layer = DecoderCFALayer(d_model, nhead, dim_feedforward, dropout, activation)
        decoderCFA_norm = nn.LayerNorm(d_model)
        self.decoder = Decoder(decoderCFA_layer, decoderCFA_norm)

        self._reset_parameters()

        self.d_model = d_model
        self.nhead = nhead

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src_temp, mask_temp, src_search, mask_search, pos_temp, pos_search):
        # src_temp: 1 1024 4 4 src_search: 1 1024 10 10 mask_temp:1 4 4 mask_search: 1 10 10  pos_temp:1 256 4 4  pos_search:1 256 10 10
        src_temp = src_temp.flatten(2).permute(2, 0, 1)# 16 1 1024 
        pos_temp = pos_temp.flatten(2).permute(2, 0, 1)# 16 1 256
        src_search = src_search.flatten(2).permute(2, 0, 1)# 100 1 1024
        pos_search = pos_search.flatten(2).permute(2, 0, 1)# 100 1 256
        mask_temp = mask_temp.flatten(1)
        mask_search = mask_search.flatten(1)

        memory_temp, memory_search = self.encoder(src1=src_temp, src2=src_search,
                                                  src1_key_padding_mask=mask_temp,
                                                  src2_key_padding_mask=mask_search,
                                                  pos_src1=pos_temp,
                                                  pos_src2=pos_search)
        
        hs = self.decoder(memory_search, memory_temp,
                          tgt_key_padding_mask=mask_search,
                          memory_key_padding_mask=mask_temp,
                          pos_enc=pos_temp, pos_dec=pos_search)
        
        return hs.unsqueeze(0).transpose(1, 2)


class Decoder(nn.Module):

    def __init__(self, decoderCFA_layer, norm=None):
        super().__init__()
        self.layers = _get_clones(decoderCFA_layer, 1)
        self.norm = norm

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos_enc: Optional[Tensor] = None,
                pos_dec: Optional[Tensor] = None):
        output = tgt

        for layer in self.layers:
            output = layer(output, memory, tgt_mask=tgt_mask,
                           memory_mask=memory_mask,
                           tgt_key_padding_mask=tgt_key_padding_mask,
                           memory_key_padding_mask=memory_key_padding_mask,
                           pos_enc=pos_enc, pos_dec=pos_dec)

        if self.norm is not None:
            output = self.norm(output)

        return output

class Encoder(nn.Module):

    def __init__(self, featurefusion_layer, num_layers):
        super().__init__()
        self.layers = _get_clones(featurefusion_layer, num_layers)
        self.num_layers = num_layers

    def forward(self, src1, src2,
                src1_mask: Optional[Tensor] = None,
                src2_mask: Optional[Tensor] = None,
                src1_key_padding_mask: Optional[Tensor] = None,
                src2_key_padding_mask: Optional[Tensor] = None,
                pos_src1: Optional[Tensor] = None,
                pos_src2: Optional[Tensor] = None):
        output1 = src1
        output2 = src2

        for layer in self.layers:
            output1, output2 = layer(output1, output2, src1_mask=src1_mask,
                                     src2_mask=src2_mask,
                                     src1_key_padding_mask=src1_key_padding_mask,
                                     src2_key_padding_mask=src2_key_padding_mask,
                                     pos_src1=pos_src1, pos_src2=pos_src2)

        return output1, output2


class DecoderCFALayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu"):
        super().__init__()

        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self, tgt, memory,
                     tgt_mask: Optional[Tensor] = None,
                     memory_mask: Optional[Tensor] = None,
                     tgt_key_padding_mask: Optional[Tensor] = None,
                     memory_key_padding_mask: Optional[Tensor] = None,
                     pos_enc: Optional[Tensor] = None,
                     pos_dec: Optional[Tensor] = None):

        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt, pos_dec),
                                   key=self.with_pos_embed(memory, pos_enc),
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        return tgt


    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos_enc: Optional[Tensor] = None,
                pos_dec: Optional[Tensor] = None):

        return self.forward_post(tgt, memory, tgt_mask, memory_mask,
                                 tgt_key_padding_mask, memory_key_padding_mask, pos_enc, pos_dec)


class FusionFeedForward(nn.Module):
    def __init__(self, d_model, p=0.1, n_vecs=None, t2t_params=None):
        super(FusionFeedForward, self).__init__()
        # We set d_ff as a default to 1960
        hd = 1960
        self.conv1 = nn.Sequential(
            nn.Linear(d_model, hd))
        self.conv2 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Dropout(p=p),
            nn.Linear(hd, d_model),
            nn.Dropout(p=p))
        assert t2t_params is not None and n_vecs is not None
        tp = t2t_params.copy()
        self.fold = nn.Fold(**tp)
        del tp['output_size']
        self.unfold = nn.Unfold(**tp)
        self.n_vecs = n_vecs

    def forward(self, x):
        x = self.conv1(x)
        b, n, c = x.size()
        normalizer = x.new_ones(b, n, 49).view(-1, self.n_vecs, 49).permute(0, 2, 1)
        x = self.unfold(self.fold(x.view(-1, self.n_vecs, c).permute(0, 2, 1)) / self.fold(normalizer)).permute(0, 2,
                                                                                                                1).contiguous().view(
            b, n, c)
        x = self.conv2(x)
        return x
    
class FeatureFusionLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu"):
        super().__init__()
 
        self.multihead_attn1 = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn2 = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn3 = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn4 = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        
        # self.ffn = FusionFeedForward(d_model, p=dropout, n_vecs=n_vecs, t2t_params=t2t_params)
        # Implementation of Feedforward model
        self.linear111 = nn.Linear(d_model, dim_feedforward)
        self.dropout110 = nn.Dropout(dropout)
        self.linear110 = nn.Linear(dim_feedforward, d_model)
        self.dropout111 = nn.Dropout(dropout)
        self.dropout112 = nn.Dropout(dropout)
        self.norm110 = nn.LayerNorm(d_model)
        self.norm111 = nn.LayerNorm(d_model)

        
        self.linear121 = nn.Linear(d_model, dim_feedforward)
        self.dropout120 = nn.Dropout(dropout)
        self.linear120 = nn.Linear(dim_feedforward, d_model)
        self.dropout121 = nn.Dropout(dropout)
        self.dropout122 = nn.Dropout(dropout)
        self.norm120 = nn.LayerNorm(d_model)
        self.norm121 = nn.LayerNorm(d_model)

        self.linear211 = nn.Linear(d_model, dim_feedforward)
        self.dropout210 = nn.Dropout(dropout)
        self.linear210 = nn.Linear(dim_feedforward, d_model)
        self.dropout211 = nn.Dropout(dropout)
        self.dropout212 = nn.Dropout(dropout)
        self.norm210 = nn.LayerNorm(d_model)
        self.norm211 = nn.LayerNorm(d_model)
        
        
        self.linear221 = nn.Linear(d_model, dim_feedforward)
        self.dropout220 = nn.Dropout(dropout)
        self.linear220 = nn.Linear(dim_feedforward, d_model)
        self.dropout221 = nn.Dropout(dropout)
        self.dropout222 = nn.Dropout(dropout)
        self.norm220 = nn.LayerNorm(d_model)
        self.norm221 = nn.LayerNorm(d_model)
        
        self.activation1 = _get_activation_fn(activation)
        self.activation2 = _get_activation_fn(activation)
        self.activation3 = _get_activation_fn(activation)
        self.activation4 = _get_activation_fn(activation)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self, src1, src2,
                     src1_mask: Optional[Tensor] = None,
                     src2_mask: Optional[Tensor] = None,
                     src1_key_padding_mask: Optional[Tensor] = None,
                     src2_key_padding_mask: Optional[Tensor] = None,
                     pos_src1: Optional[Tensor] = None,
                     pos_src2: Optional[Tensor] = None):
        
        # src1: 256 4 256
        # src2: 1024 4 256
        
        # CFA：q是主支（+位置编码），k（+位置编码）和v是分支
        src11 = self.multihead_attn1(query=self.with_pos_embed(src1, pos_src1), # （1）q：分支 + 位置编码
                                   key=self.with_pos_embed(src2, pos_src2), #（2） k：分支 + 位置编码
                                   value=src2, #（3）v：主支
                                   attn_mask=src2_mask,
                                   key_padding_mask=src2_key_padding_mask)[0] #（4）多头注意力机制 
        
        #src12: 256 4 256
        tmp1 = src1
        src1 = tmp1 + self.dropout110(src11) #（5） 残差连接
        src1 = self.norm110(src1) #（6）归一化
        src11 = self.linear110(self.dropout111(self.activation1(self.linear111(src1)))) #（7）全连接层 ——> 激活函数 ——> 全连接层
        src1 = tmp1 + self.dropout112(src11)#（8） 残差连接
        src1 = self.norm111(src1) #（9） 归一化

        src21 = self.multihead_attn2(query=self.with_pos_embed(src2, pos_src2),
                                   key=self.with_pos_embed(src1, pos_src1),
                                   value=src1,
                                   attn_mask=src1_mask,
                                   key_padding_mask=src1_key_padding_mask)[0]
        
        #src22: 1024 4 256
        tmp2 = src2
        src2 = tmp2 + self.dropout210(src21)
        src2 = self.norm210(src2)
        src21 = self.linear210(self.dropout211(self.activation2(self.linear211(src2))))
        src2 = tmp2 + self.dropout211(src21)
        src2 = self.norm211(src2)

        # CFA：q是主支（+位置编码），k（+位置编码）和v是分支
        src12 = self.multihead_attn1(query=self.with_pos_embed(src1, pos_src1), # （1）q：分支 + 位置编码
                                   key=self.with_pos_embed(src2, pos_src2), #（2） k：分支 + 位置编码
                                   value=src2, #（3）v：主支
                                   attn_mask=src2_mask,
                                   key_padding_mask=src2_key_padding_mask)[0] #（4）多头注意力机制 
        
        #src12: 256 4 256
        tmp3 = src1
        src1 = tmp3+ self.dropout120(src12) #（5） 残差连接
        src1 = self.norm120(src1) #（6）归一化
        src12 = self.linear120(self.dropout121(self.activation3(self.linear121(src1)))) #（7）全连接层 ——> 激活函数 ——> 全连接层
        src1 = tmp3 + self.dropout122(src12)#（8） 残差连接
        src1 = self.norm121(src1) #（9） 归一化

        src22 = self.multihead_attn2(query=self.with_pos_embed(src2, pos_src2),
                                   key=self.with_pos_embed(src1, pos_src1),
                                   value=src1,
                                   attn_mask=src1_mask,
                                   key_padding_mask=src1_key_padding_mask)[0]
        
        #src22: 1024 4 256
        tmp4 = src2
        src2 = tmp4 + self.dropout220(src22)
        src2 = self.norm220(src2)
        src22 = self.linear220(self.dropout221(self.activation4(self.linear221(src2))))
        src2 = tmp4 + self.dropout221(src22)
        src2 = self.norm221(src2)

        return src1, src2

    def forward(self, src1, src2,
                src1_mask: Optional[Tensor] = None,
                src2_mask: Optional[Tensor] = None,
                src1_key_padding_mask: Optional[Tensor] = None,
                src2_key_padding_mask: Optional[Tensor] = None,
                pos_src1: Optional[Tensor] = None,
                pos_src2: Optional[Tensor] = None):

        return self.forward_post(src1, src2, src1_mask, src2_mask,
                                 src1_key_padding_mask, src2_key_padding_mask, pos_src1, pos_src2)


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def build_featurefusion_network(settings):
    return FeatureFusionNetwork(
        d_model=settings.hidden_dim,
        dropout=settings.dropout,
        nhead=settings.nheads,
        dim_feedforward=settings.dim_feedforward,
        num_featurefusion_layers=settings.featurefusion_layers
    )


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")
