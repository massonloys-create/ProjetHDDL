from torchvision.datasets import MNIST
import numpy as np
import matplotlib.pyplot as plt
from .dataset_creator import custom_dataset
import torch


def display_stats(dataset, name):
    if isinstance(dataset, torch.utils.data.Subset):
        base_dataset = dataset.dataset
        targets = np.array(base_dataset.targets)[dataset.indices]
    else:
        base_dataset = dataset
        targets = np.array(dataset.targets)

    classes, counts = np.unique(targets, return_counts=True)

    print(f"\n{'='*45}")
    print(f" {name}")
    print(f"{'='*45}")

    print(f"Nombre total d'images : {len(dataset)}")
    print(f"Nombre de classes     : {len(classes)}")

    print("\nRépartition par classe :")

    for c, count in zip(classes, counts):
        percentage = 100 * count / len(dataset)
        print(
            f"{base_dataset.classes[c]:12s} : "
            f"{count:5d} images ({percentage:5.2f} %)"
        )

    print(f"\nTaille d'une image : {dataset[0][0].size}")

def display_hist(dataset_OG, dataset_custom, indices):
    original_counts = np.bincount(
        np.array(dataset_OG.targets),
        minlength=10
    )

    custom_counts = np.bincount(
        np.array(dataset_custom.dataset.targets)[indices],
        minlength=10
    )

    x = np.arange(10)
    width = 0.35

    plt.figure(figsize=(12, 5))

    plt.bar(x - width/2, original_counts, width, label="Original")
    plt.bar(x + width/2, custom_counts, width, label="Custom")

    plt.xticks(x, dataset_OG.classes, rotation=45)
    plt.ylabel("Nombre d'images")
    plt.title("Comparaison de la distribution des classes")
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Chargement du dataset original
    mnist = MNIST(
        root="./data",
        train=True,
        download=True
    )


    # Création du dataset personnalisé
    ratio = 0.1

    mnist_custom, indices = custom_dataset(
        source=mnist,
        ratio=ratio,
        keep_prop=True,
        dom_class=[3,4],
        seed=42
    )
    display_stats(mnist, "MNIST ORIGINAL")
    display_stats(mnist_custom, "MNIST CUSTOM")

    display_hist(mnist, mnist_custom, indices)

    
