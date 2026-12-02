import torch
from torch import nn

from models.layers.cross_attention import FeedForward, MMAttentionLayer


def exists(val):
    return val is not None


class SurvPG_F(nn.Module):
    """P + G 双模态(无临床)基线:以 SurvPC_F 为模板逐行镜像,clinic 换成 gene。

    字段实验 08 新增:token 布局 gene 在前、WSI 在后(num_pathways=4),
    聚合后 embedding = cat([gene_postSA, wsi_postSA]) (256) -> to_logits。
    """
    def __init__(
            self,
            wsi_embedding_dim=1024,
            gene_embedding_dim=768,
            dropout=0.1,
            num_classes=4,
            wsi_projection_dim=256,
            gene_projection_dim=256,
    ):
        super(SurvPG_F, self).__init__()

        # ---> general props
        self.num_gene = 4
        self.dropout = dropout

        # ---> wsi props
        self.wsi_embedding_dim = wsi_embedding_dim
        self.wsi_projection_dim = wsi_projection_dim

        self.wsi_projection_net = nn.Sequential(
            nn.Linear(self.wsi_embedding_dim, self.wsi_projection_dim),
        )

        # ---> gene props
        self.gene_embedding_dim = gene_embedding_dim
        self.gene_projection_dim = gene_projection_dim

        self.gene_projection_net = nn.Sequential(
            nn.Linear(self.gene_embedding_dim, self.gene_projection_dim),
        )

        # ---> cross attention props
        self.identity = nn.Identity()  # use this layer to calculate ig
        self.cross_attender = MMAttentionLayer(
            dim=self.wsi_projection_dim,
            dim_head=self.wsi_projection_dim // 2,
            heads=1,
            residual=False,
            dropout=0.1,
            num_pathways=self.num_gene
        )

        # ---> logits props
        self.num_classes = num_classes
        self.feed_forward = FeedForward(self.wsi_projection_dim // 2, dropout=dropout)
        self.layer_norm = nn.LayerNorm(self.wsi_projection_dim // 2)

        # when both top and bottom blocks
        self.to_logits = nn.Sequential(
            nn.Linear(self.wsi_projection_dim, int(self.wsi_projection_dim / 4)),
            nn.ReLU(),
            nn.Linear(int(self.wsi_projection_dim / 4), self.num_classes)
        )

    def forward(self, **kwargs):

        wsi = kwargs['x_path']
        x_omic = kwargs['x_omic']
        mask = None
        return_attn = kwargs["return_attn"]

        # ---> project wsi to smaller dimension (same as pathway dimension)
        wsi_embed = self.wsi_projection_net(wsi)

        # ---> project gene to smaller dimension (same as pathway dimension)
        gene_embed = self.gene_projection_net(x_omic)

        tokens = torch.cat([gene_embed, wsi_embed], dim=1)
        # tokens = tokens.unsqueeze(0)

        if return_attn:
            mm_embed, attn_pathways, cross_attn_genepath, cross_attn_pathgene = self.cross_attender(x=tokens,
                                                                                                    mask=mask if mask is not None else None,
                                                                                                    return_attention=True)
        else:
            mm_embed = self.cross_attender(x=tokens, mask=mask if mask is not None else None, return_attention=False)

            # ---> feedforward and layer norm
        mm_embed = self.feed_forward(mm_embed)
        mm_embed = self.layer_norm(mm_embed)

        # ---> aggregate
        # modality specific mean
        gene_postSA = mm_embed[:, :self.num_gene, :]
        gene_postSA = torch.mean(gene_postSA, dim=1)

        wsi_postSA = mm_embed[:, self.num_gene:, :]
        wsi_postSA = torch.mean(wsi_postSA, dim=1)

        # when both top and bottom block
        embedding = torch.cat([gene_postSA, wsi_postSA], dim=1)  # ---> both branches
        # embedding = gene_postSA #---> top bloc only
        # embedding = wsi_postSA #---> bottom bloc only
        embedding = self.identity(embedding)

        # embedding = torch.mean(mm_embed, dim=1)
        # ---> get logits
        logits = self.to_logits(embedding)

        if return_attn:
            return logits, attn_pathways, cross_attn_genepath, cross_attn_pathgene

        return logits

    def captum(self, wsi, omic):

        # ---> unpack inputs
        mask = None
        return_attn = False

        # ---> project wsi to smaller dimension (same as pathway dimension)
        wsi_embed = self.wsi_projection_net(wsi)

        gene_embed = self.gene_projection_net(omic)

        tokens = torch.cat([gene_embed, wsi_embed], dim=1)
        tokens = self.identity(tokens)

        if return_attn:
            mm_embed, attn_pathways, cross_attn_genepath, cross_attn_pathgene = self.cross_attender(x=tokens,
                                                                                                    mask=mask if mask is not None else None,
                                                                                                    return_attention=True)
        else:
            mm_embed = self.cross_attender(x=tokens, mask=mask if mask is not None else None, return_attention=False)

        # ---> feedforward and layer norm
        mm_embed = self.feed_forward(mm_embed)
        mm_embed = self.layer_norm(mm_embed)

        # ---> aggregate
        # modality specific mean
        gene_postSA = mm_embed[:, :self.num_gene, :]
        gene_postSA = torch.mean(gene_postSA, dim=1)

        wsi_postSA = mm_embed[:, self.num_gene:, :]
        wsi_postSA = torch.mean(wsi_postSA, dim=1)

        embedding = torch.cat([gene_postSA, wsi_postSA], dim=1)
        embedding = self.identity(embedding)

        # ---> get logits
        logits = self.to_logits(embedding)

        hazards = torch.sigmoid(logits)
        survival = torch.cumprod(1 - hazards, dim=1)
        risk = -torch.sum(survival, dim=1)

        if return_attn:
            return risk, attn_pathways, cross_attn_genepath, cross_attn_pathgene
        else:
            return risk
