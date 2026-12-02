import torch
from torch import nn


class SurvP_F(nn.Module):
    def __init__(
            self,
            wsi_embedding_dim=1024,
            dropout=0.1,
            num_classes=4,
            wsi_projection_dim=256,
    ):
        super(SurvP_F, self).__init__()

        # ---> wsi props
        self.wsi_embedding_dim = wsi_embedding_dim
        self.wsi_projection_dim = wsi_projection_dim

        self.wsi_projection_net = nn.Sequential(
            nn.Linear(self.wsi_embedding_dim, self.wsi_projection_dim),
        )

        # ---> logits props
        self.num_classes = num_classes
        self.dropout = nn.Dropout(dropout)
        self.to_logits = nn.Sequential(
            nn.Linear(self.wsi_projection_dim, int(self.wsi_projection_dim / 4)),
            nn.ReLU(),
            nn.Linear(int(self.wsi_projection_dim / 4), self.num_classes)
        )

    def forward(self, **kwargs):
        wsi = kwargs['x_path']

        # ---> project wsi to smaller dimension (same as pathway dimension)
        wsi_embed = self.wsi_projection_net(wsi)

        wsi_mean = torch.mean(wsi_embed, dim=1)
        wsi_mean = self.dropout(wsi_mean)

        logits = self.to_logits(wsi_mean)

        return logits
