import torch
from mm_openfgl.flcore.calibre.calibre_utils import ntxent_loss, prototype_regularizers


class CalibreLoss(torch.nn.Module):
    """Calibre loss with contrastive main loss and prototype regularizers."""

    def __init__(self, temperature=0.5, weight_lp=1.0, weight_ln=1.0, n_clusters=10):
        super().__init__()
        self.temperature = float(temperature)
        self.weight_lp = float(weight_lp)
        self.weight_ln = float(weight_ln)
        self.n_clusters = int(n_clusters)

    def forward(self, encodings, projections):
        enc_a, enc_b = encodings
        proj_a, proj_b = projections

        main_loss = ntxent_loss(proj_a, proj_b, temperature=self.temperature)
        l_p, l_n = prototype_regularizers(
            encodings=(enc_a, enc_b),
            projections=(proj_a, proj_b),
            n_clusters=self.n_clusters,
            temperature=self.temperature,
        )
        total = main_loss + self.weight_lp * l_p + self.weight_ln * l_n
        return total