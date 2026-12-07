from __future__ import annotations
import torch
from torch import nn

class CNNBiGRUAttention(nn.Module):
    """Shared temporal encoder + cross-pair attention. Input: [B, pairs, time, features]."""
    def __init__(self, config: dict):
        super().__init__()
        feature_dim=int(config["feature_dim"]); num_pairs=int(config["num_pairs"])
        channels=int(config.get("cnn_channels",32)); hidden=int(config.get("hidden_dim",64))
        pair_dim=int(config.get("pair_embedding_dim",16)); heads=int(config.get("attention_heads",4))
        dropout=float(config.get("dropout",0.2)); classes=int(config.get("num_classes",3))
        self.num_pairs=num_pairs
        self.conv3=nn.Conv1d(feature_dim,channels,kernel_size=3,padding=1)
        self.conv5=nn.Conv1d(feature_dim,channels,kernel_size=5,padding=2)
        self.conv7=nn.Conv1d(feature_dim,channels,kernel_size=7,padding=3)
        self.conv_norm=nn.BatchNorm1d(channels*3)
        self.gru=nn.GRU(input_size=channels*3,hidden_size=hidden,num_layers=2,batch_first=True,bidirectional=True,dropout=dropout)
        dim=hidden*2
        self.temporal_score=nn.Linear(dim,1)
        self.pair_embedding=nn.Embedding(num_pairs,pair_dim)
        self.pair_projection=nn.Linear(pair_dim,dim)
        self.cross_attention=nn.MultiheadAttention(embed_dim=dim,num_heads=heads,dropout=dropout,batch_first=True)
        self.norm=nn.LayerNorm(dim)
        self.classifier=nn.Sequential(nn.Linear(dim*2,hidden),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden,classes))

    def forward(self,x):
        if x.ndim!=4:
            raise ValueError("Expected input tensor shape [batch, pairs, time, features].")
        b,p,t,f=x.shape
        if p!=self.num_pairs:
            raise ValueError(f"Model expects {self.num_pairs} pairs, received {p}.")
        z=x.reshape(b*p,t,f).transpose(1,2)
        z=torch.cat([torch.relu(self.conv3(z)),torch.relu(self.conv5(z)),torch.relu(self.conv7(z))],dim=1)
        z=self.conv_norm(z).transpose(1,2)
        z,_=self.gru(z)
        weights=torch.softmax(self.temporal_score(z).squeeze(-1),dim=1)
        context=torch.sum(z*weights.unsqueeze(-1),dim=1).reshape(b,p,-1)
        ids=torch.arange(p,device=x.device).unsqueeze(0).expand(b,p)
        embedded=self.pair_projection(self.pair_embedding(ids))
        combined=context+embedded
        attended,_=self.cross_attention(combined,combined,combined,need_weights=False)
        attended=self.norm(attended+combined)
        logits=self.classifier(torch.cat([context,attended],dim=-1))
        return logits
