"""Model B head: negative-binomial expression readout (brief: Models / Model B; scVI decoder, GLM-PCA).

  h_c  = MLP(pooled_c)                     384 -> 512 -> 256, GELU
  eta  = h_c . e_g + b_{g,p}               e_g: gene embedding over the union vocabulary (human + mouse index space)
  rho  = softmax over genes in panel p     (unmeasured genes get eta = -inf: excluded, as totalVI does for panels)
  mu   = lib_c * rho                       lib_c = observed total counts over the panel's genes
  x ~ NB(mu, theta_{g,p})                  per-(gene, panel) inverse dispersion (scVI "gene-batch")
Loss per cell = mean NLL over that cell's measured genes.

Computed in float32 and in log space: log mu = log lib + log_softmax(eta), log(theta + mu) = logaddexp, so no 0 * log 0.
"""
import torch
import torch.nn as nn


def nb_log_prob(x, log_mu, log_theta):
    """log NB(x | mu, theta) with variance mu + mu^2 / theta; all args same shape, float32."""
    theta = log_theta.exp()
    log_t_mu = torch.logaddexp(log_theta, log_mu)
    return (torch.lgamma(x + theta) - torch.lgamma(theta) - torch.lgamma(x + 1)
            + theta * (log_theta - log_t_mu) + x * (log_mu - log_t_mu))


class ExpressionHead(nn.Module):
    needs_mask = False

    def __init__(self, vocab_size, n_panels, enc_dim=384, hidden=512, gene_dim=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(enc_dim, hidden), nn.GELU(), nn.Linear(hidden, gene_dim))
        self.gene_emb = nn.Parameter(torch.randn(vocab_size, gene_dim) * gene_dim ** -0.5)
        self.bias = nn.Parameter(torch.zeros(n_panels, vocab_size))       # b_{g,p}
        self.log_theta = nn.Parameter(torch.zeros(n_panels, vocab_size))  # log theta_{g,p}

    def encoder_kwargs(self, batch, generator=None):
        return {}

    def logits(self, pooled, panel):
        h = self.mlp(pooled.float())
        return h @ self.gene_emb.T + self.bias[panel]  # [B, V]

    def forward(self, enc_out, batch):
        e = batch["targets"]["expression"]
        logits = self.logits(enc_out["pooled"], e["panel"])
        return logits.masked_fill(e["mask"] == 0, float("-inf"))

    def nll(self, logits, batch):
        """Per-(cell, gene) NLL [B, V], zero where unmeasured."""
        e = batch["targets"]["expression"]
        m = e["mask"] > 0
        log_rho = torch.log_softmax(logits.float(), dim=1)
        log_mu = torch.log(e["lib"].clamp(min=1))[:, None] + log_rho
        log_mu = torch.where(m, log_mu, torch.zeros_like(log_mu))
        log_theta = self.log_theta[e["panel"]]
        x = torch.where(m, e["counts"], torch.zeros_like(e["counts"]))
        nll = -nb_log_prob(x, log_mu, log_theta)
        return torch.where(m, nll, torch.zeros_like(nll))

    def loss(self, logits, batch):
        m = batch["targets"]["expression"]["mask"]
        n = m.sum(1)
        per_sample = self.nll(logits, batch).sum(1) / n.clamp(min=1)
        return per_sample, n > 0
