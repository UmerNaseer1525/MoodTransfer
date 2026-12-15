"""Global Lab mean and standard-deviation transfer (Reinhard-style baseline)."""

from .lab import clamp_lab, lab_to_rgb, rgb_to_lab


def reinhard(content, reference, eps=1e-4):
    """Match the Lab mean and standard deviation of content to reference.

    content and reference are RGB tensors shaped B,3,H,W in 0..1.
    Spatial size may differ; only global statistics are used.
    """
    content_lab = rgb_to_lab(content)
    reference_lab = rgb_to_lab(reference)
    c_mu = content_lab.mean(dim=(2, 3), keepdim=True)
    c_sd = content_lab.std(dim=(2, 3), keepdim=True).clamp_min(eps)
    r_mu = reference_lab.mean(dim=(2, 3), keepdim=True)
    r_sd = reference_lab.std(dim=(2, 3), keepdim=True).clamp_min(eps)
    transferred = (content_lab - c_mu) / c_sd * r_sd + r_mu
    return lab_to_rgb(clamp_lab(transferred)).clamp(0, 1)
