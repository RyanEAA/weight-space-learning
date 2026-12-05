"""Continual learning with diffusion models (experiments A and B; see results/diffusion/).

Modules
  device      cuda -> mps -> cpu selection and seeding
  data        Split MNIST (28x28, 5 tasks, validation split) and MNIST-1D (via wsl.data)
  unet        small 2-D / 1-D UNet denoiser with class conditioning and optional task FiLM
  diffusion   DDPM training loss, DDIM sampler with classifier-free guidance
  hyper       hypercl chunked hypernetwork generating the task-specific denoiser parts (B)
  classifiers frozen evaluation classifier, FID-style distance, Siamese match classifier
  cvae        conditional VAE generator (A-VAE)
"""
