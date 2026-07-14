
import numpy as np

def kl_divergence(mu_A, logvar_A, mu_B, logvar_B):
    """
    KL divergence between two Gaussian distributions in closed form.
    Inputs are numpy arrays, used for FedIIH server aggregation.
    """
    var_A = np.exp(logvar_A)
    var_B = np.exp(logvar_B)
    kl = 0.5 * (logvar_B - logvar_A + (var_A + (mu_A - mu_B) ** 2) / var_B - 1.0)
    return np.sum(kl)


def js_divergence(mu_A, logvar_A, mu_B, logvar_B):
    """
    Jensen–Shannon divergence between two Gaussians.
    FedIIH uses JS divergence to compute semantic / structural similarity.
    """
    var_A = np.exp(logvar_A)
    var_B = np.exp(logvar_B)

    mu_M = 0.5 * (mu_A + mu_B)
    var_M = 0.5 * (var_A + var_B)
    logvar_M = np.log(var_M)

    kl_AM = kl_divergence(mu_A, logvar_A, mu_M, logvar_M)
    kl_BM = kl_divergence(mu_B, logvar_B, mu_M, logvar_M)

    return 0.5 * (kl_AM + kl_BM)
