import torch
from torch import nn


class SurvG_F(nn.Module):
    def __init__(
            self,
            gene_embedding_dim=768,
            dropout=0.1,
            num_classes=4,
            gene_projection_dim=256,
    ):
        super(SurvG_F, self).__init__()

        # ---> omics props
        self.gene_embedding_dim = gene_embedding_dim
        self.gene_projection_dim = gene_projection_dim

        self.gene_projection_net = nn.Sequential(
            nn.Linear(self.gene_embedding_dim, self.gene_projection_dim),
        )

        # ---> logits props
        self.num_classes = num_classes
        self.dropout = nn.Dropout(dropout)
        self.to_logits = nn.Sequential(
            nn.Linear(self.gene_projection_dim, int(self.gene_projection_dim / 4)),
            nn.ReLU(),
            nn.Linear(int(self.gene_projection_dim / 4), self.num_classes)
        )

    def forward(self, **kwargs):
        x_omic = kwargs['x_omic']

        # ---> project omic to smaller dimension
        omic_embed = self.gene_projection_net(x_omic)

        gene_mean = torch.mean(omic_embed, dim=1)
        gene_mean = self.dropout(gene_mean)

        logits = self.to_logits(gene_mean)

        return logits
