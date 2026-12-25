import random as rd
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Taille de l'image
w = 800
h = 600

# Caméra et repère écran 
C = np.array([0., 0.1, 1.1])
Q = np.array([0., 0.3, 0.])
r = float(w) / h
S = (-1., -1. / r, 1., 1. / r)


def rendu_base(fichier=r"images\0-figure_Initiale.png"):
    t0 = time.perf_counter()
    img = np.zeros((h, w, 3))
    for i, x in enumerate(np.linspace(S[0], S[2], w)):
        for j, y in enumerate(np.linspace(S[1], S[3], h)):
            couleur = (rd.random(), rd.random(), rd.random())
            img[h - j - 1, i] = couleur
    plt.imsave(fichier, np.clip(img, 0., 1.))
    print(f"{fichier} généré en {time.perf_counter() - t0:.3f} s")


if __name__ == "__main__":
    rendu_base()