
import numpy as np
from torch.utils.data import Subset
import os, torch
from typing import List
from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder

def load_dataset(source):
    """
    Loads the given dataset as a PyTorch Dataset.
    """
    # Dataset PyTorch existant
    if isinstance(source, Dataset):
        return source

    # Dossier organisé par classe
    if isinstance(source, str):
        return ImageFolder(source)

    # Autres formats : ajouter des convertisseurs ici

    raise ValueError("Unsupported dataset format, please add converter in load_dataset function.")

def custom_dataset(source, ratio, keep_prop=True, dom_class=None, min_ratio=0.5, seed=0):
    """
    source    : dataset qui sera transformé en dataset torchvision (MNIST, CIFAR10, ...)
    ratio     : proportion du dataset à garder (ex: 0.01 = 1%)
    keep_prop : garde les proportions du dataset original si True
    dom_class : liste des classes surreprésentées (None = équilibré)
    min_ratio : proportion du dataset prise par les classes minoritaires
    seed      : graine aléatoire (reproductibilité)
    """
    dataset = load_dataset(source)
    rng = np.random.default_rng(seed)
    targets = np.array(dataset.targets)
    classes = np.unique(targets)
    n_samples = int(ratio * len(dataset))
    class_indices = {c: np.where(targets == c)[0] for c in classes} # Nombre d'images disponibles par classe
    n_per_class = {}

    # Nombre d'images par classe
    if dom_class is not None:
      n_dom = int((1 - min_ratio) * n_samples / len(dom_class))
      n_min = int(min_ratio * n_samples / (len(classes) - len(dom_class)))
      n_per_class = {c: n_dom if c in dom_class else n_min for c in classes}
    elif keep_prop and dom_class is None:
      # Conservation des proportions originales
      for c in classes:
        proportion = len(class_indices[c]) / len(dataset)
        n_per_class[c] = int(proportion * n_samples)
    else:
      n_per_class = {c: n_samples // len(classes) for c in classes}

        

    # Tirage des indices classe par classe
    idx = []
    for c in classes:
        idx_c = class_indices[c]
        idx += list(rng.choice(idx_c, n_per_class[c], replace=False))

    return Subset(dataset, idx), idx
  

