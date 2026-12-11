# ProjetHDDL

Projet : Does data diversity matter more than size

## Prérequis

- Git
- (ajouter ici les outils nécessaires)

## Installation

```bash
git clone https://github.com/massonloys-create/ProjetHDDL.git
cd ProjetHDDL
```


## RoadMap

Articles: 
- https://www.sciencedirect.com/science/article/pii/S2666546825000898
- https://arxiv.org/pdf/1708.00489

### Idée :
Faire 3 expériences sur différents modèles: 
- On prend un datatset (MNIST ou Cifar-10), on en garde que {1%, 10%, 20%, 50%, 75%, 90%} du dataset (à adapter  en fonction du nombre d'images dans le dataset) et on entraîne le modèle sur cette partie. On peut ensuite comparer l'accuracy du modèle (précision et recall aussi).
- On rend différentes classes surreprésentées (que les 2, puis 2 et 3, puis etc jusqu'à avoir tout uniforme) et pareil on entraîne le modèle et on regarde.
- On peut aussi tester avec 4 datasets : un gros divers (beaucoup d'images et classes équilibrées), un gros peu divers (beaucoup d'images mais une ou deux classes majoritaires), un petit divers (peu d'images et classes équilibrées) et petit peu divers (peu d'images et une ou deux classes majoritaires)

On prendrait les modèles vus en cours: CNN, AE, VAE, DINO, GAN, Transformer…

=> ATTENTION: 
- On ne peut pas juste tester sur MNIST car les données sont trop ‘simples’ (toutes centrées, fond noir…) → On pourrait prendre CIFAR-10 ou -100 car ce sont des images réelles d’animaux. On peut aussi tester sur d'autres datasets comme peinture/peintre ou MedMNIST par exemple.
- La deuxième expérience ne traite que de la diversité interclasse (surreprésentation de plusieurs classes) et non de la diversité des images en elles-mêmes (par exemple les différences d’angles de vue sur un même objet)

### Plan d’attaque : 
1. Créer les différents datasets (de diversité et taille varié)
    - Pour créer de la diversité: CIFAR-10 est evenly balanced donc on peut simplement prendre le même nombre d’individus dans chaque classe
    - Pour créer différentes tailles: prendre une portion plus ou moins grande du dataset
2. Créer les modèles à comparer (fichier model.py) : 
    - CNN
    - ViT
    - DINO
    - AE (ajouter une couche linéaire pour faire de la classification)
    - VAE (ajouter une couche linéaire pour faire de la classification)
3. Entraîner (fichier train.py) les différents modèles
    - Mettre les poids dans un dossier Weights/
    - Mettre les stats d'entraînement dans un dossier Runs/
4. Fetch les résultat et visualiser les différents résultat dans un un notebook de visualization
5. Comparer : 
    - Les différentes performance d’un même modèle en faisant varier la taille et la diversité des dataset
    - Les performances des différents modèles entre eux, pour les même diversité et même taille
6. User d'une base bibliographiue pour expliquer les différences de robustesses des différents modèles.


## Notes
- Peut-être regarder la diversité sous le prisme des augmentations: est-ce faire des augmentations rend le dataset aussi divers que si on ajoute de nouvelles images ?
- D'autres définitions de 'diversité' ?
