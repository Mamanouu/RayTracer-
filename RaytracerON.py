import math
from multiprocessing import Pool
import os
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

w, h = 800, 600
acne_eps = 1e-4
materialShininess = 50
depth_max = 3
C = np.array([0., 0.1, 1.1])
Q = np.array([0., 0.3, 0.])

CONFIG = {
    "modele": "blinn",          # "ambiant", "lambert", "blinn"
    "ombres": True,             # True / False
    "reflexions": True,         # True / False
    "antialiasing": False,       # True / False
    "aa_adaptatif": True,       # True = contours uniquement, False = uniforme
    "multiprocessing": True,    # True / False
    "n_aa": 3,                  # grille n x n
    "seuil_aa": 0.08,           # seuil de gradient RGB pour AA adaptatif
    "workers": None,            # None = tous les cœurs CPU, ou entier
}

Light = {
    "position": np.array([5., 5., 0.]),
    "ambient": np.array([0.05, 0.05, 0.05]),
    "diffuse": np.array([1., 1., 1.]),
    "specular": np.array([1., 1., 1.]),
}


def normalize(x):
    """Renvoie le vecteur x normalisé (de norme 1)."""
    x = np.asarray(x, dtype=float)
    n = np.linalg.norm(x)
    return x / n if n > 0 else x


def create_Ray(O, D):
    """Rayon défini par son origine O et sa direction normalisée D."""
    D = np.asarray(D, dtype=float)
    if abs(np.linalg.norm(D) - 1.) > 1e-6:
        D = normalize(D)
    return {"origin": np.asarray(O, dtype=float), "direction": D}


def rayAt(ray, t):
    """Point du rayon : O + t d."""
    return ray["origin"] + t * ray["direction"]


def create_Sphere(C_obj, R, i, ambient=(0.2, 0.2, 0.2), diffuse=(0.6, 0.6, 0.6),
                  specular=(1., 1., 1.), reflection=0.):
    """Sphère avec composantes ambiante, diffuse, spéculaire et réflexion."""
    return {
        "type": "sphere",
        "center": np.asarray(C_obj, dtype=float),
        "radius": float(R),
        "index": i,
        "ambient": np.asarray(ambient, dtype=float),
        "diffuse": np.asarray(diffuse, dtype=float),
        "specular": np.asarray(specular, dtype=float),
        "reflection": float(reflection),
    }


def create_Plane(P, n, i, ambient=(0.2, 0.2, 0.2), diffuse=(0.6, 0.6, 0.6),
                 specular=(1., 1., 1.), reflection=0.):
    """Plan avec composantes ambiante, diffuse, spéculaire et réflexion."""
    return {
        "type": "plane",
        "position": np.asarray(P, dtype=float),
        "normal": normalize(n),
        "index": i,
        "ambient": np.asarray(ambient, dtype=float),
        "diffuse": np.asarray(diffuse, dtype=float),
        "specular": np.asarray(specular, dtype=float),
        "reflection": float(reflection),
    }


def get_Normal(obj, M):
    """Normale unitaire à l'objet au point M."""
    if obj["type"] == "sphere":
        return normalize(M - obj["center"])
    if obj["type"] == "plane":
        return obj["normal"]
    raise ValueError(f"Type d'objet inconnu : {obj['type']}")


def intersect_Sphere(ray, sphere):
    """Intersection rayon-sphère : renvoie t > 0 ou np.inf."""
    O, D = ray["origin"], ray["direction"]
    OC = O - sphere["center"]
    a, b = np.dot(D, D), np.dot(D, OC)
    c = np.dot(OC, OC) - sphere["radius"] ** 2
    delta = b * b - a * c
    if delta < 0:
        return np.inf
    s = math.sqrt(delta)
    t1, t2 = (-b - s) / a, (-b + s) / a
    return t1 if t1 > 0 else (t2 if t2 > 0 else np.inf)


def intersect_Plane(ray, plane):
    """Intersection rayon-plan : renvoie t > 0 ou np.inf."""
    dn = np.dot(ray["direction"], plane["normal"])
    if abs(dn) < 1e-12:
        return np.inf
    t = np.dot(plane["position"] - ray["origin"], plane["normal"]) / dn
    return t if t > 0 else np.inf


def intersect_Scene(ray, obj):
    """Dispatch d'intersection selon le type d'objet."""
    if obj["type"] == "sphere":
        return intersect_Sphere(ray, obj)
    if obj["type"] == "plane":
        return intersect_Plane(ray, obj)
    return np.inf


def eclairage(obj, light, P, cfg):
    """Éclairage ambiant, Lambert ou Blinn-Phong selon cfg['modele']."""
    col = obj["ambient"] * light["ambient"]
    if cfg["modele"] == "ambiant":
        return col
    N = get_Normal(obj, P)
    l = normalize(light["position"] - P)
    ndotl = max(np.dot(l, N), 0.)
    col = col + obj["diffuse"] * light["diffuse"] * ndotl
    if cfg["modele"] == "blinn" and ndotl > 0:
        c = normalize(C - P)
        h = normalize(l + c)
        ndoth = max(np.dot(h, N), 0.)
        col = col + obj["specular"] * light["specular"] * (ndoth ** (materialShininess / 4.))
    return col


def Is_in_Shadow(obj, P, N, scene_objs):
    """True si un autre objet occulte la lumière entre P et Light."""
    PL = Light["position"] - P
    dist_light = np.linalg.norm(PL)
    PE = P + acne_eps * N
    ray_shadow = create_Ray(PE, PL / dist_light)
    for obj_test in scene_objs:
        if obj_test["index"] != obj["index"]:
            if intersect_Scene(ray_shadow, obj_test) < dist_light:
                return True
    return False


def trace_ray(ray, scene_objs, cfg):
    """Renvoie (obj, P, N, col_ray) pour l'intersection la plus proche, ou None."""
    obj_min, t_min = None, np.inf
    for obj in scene_objs:
        t = intersect_Scene(ray, obj)
        if t < t_min:
            obj_min, t_min = obj, t
    if obj_min is None:
        return None
    P = rayAt(ray, t_min)
    N = get_Normal(obj_min, P)
    if cfg["ombres"] and Is_in_Shadow(obj_min, P, N, scene_objs):
        col_ray = obj_min["ambient"] * Light["ambient"]
    else:
        col_ray = eclairage(obj_min, Light, P, cfg)
    return obj_min, P, N, col_ray


def reflected_ray(dirRay, N):
    """Direction réfléchie : d' = d - 2 (d.n) n."""
    return dirRay - 2. * np.dot(dirRay, N) * N


def compute_reflection(rayTest, depth_max_val, col, scene_objs, cfg):
    """Suit le rayon réfléchi jusqu'à depth_max_val rebonds si activé."""
    if not cfg["reflexions"]:
        res = trace_ray(rayTest, scene_objs, cfg)
        return col if res is None else col + res[3]
    c = 1.
    for _ in range(depth_max_val):
        res = trace_ray(rayTest, scene_objs, cfg)
        if res is None:
            break
        obj, M, N, col_ray = res
        col = col + c * col_ray
        if obj["reflection"] == 0:
            break
        d = rayTest["direction"]
        rayTest = create_Ray(M + acne_eps * N, reflected_ray(d, N))
        c *= obj["reflection"]
    return col


# --- Contexte worker multiprocessing ---
_CTX = None


def _init_worker(ctx):
    global _CTX
    _CTX = ctx


def _couleur_point(x, y, ctx):
    scene_objs, cfg = ctx
    ray = create_Ray(C, np.array([x, y, 0.]) - C)
    return compute_reflection(ray, depth_max, np.zeros(3), scene_objs, cfg)


def _calculer_colonne(task):
    x, ys_sub, n, pas = task
    if len(ys_sub) == 0:
        return []
    if n <= 1:
        return [_couleur_point(x, y, _CTX) for y in ys_sub]
    offsets = [((k + 0.5) / n - 0.5) * pas for k in range(n)]
    inv_n2 = 1.0 / (n * n)
    out = []
    for y in ys_sub:
        acc = np.zeros(3)
        for dx in offsets:
            for dy in offsets:
                acc += _couleur_point(x + dx, y + dy, _CTX)
        out.append(acc * inv_n2)
    return out


def _exec_colonnes(tasks, pool):
    if pool is not None:
        return list(pool.imap(_calculer_colonne, tasks, chunksize=4))
    return [_calculer_colonne(t) for t in tasks]


def build_scene():
    blanc = [1., 1., 1.]
    return [
        create_Plane([0, -0.5, 0], [0, 1, 0], 0, [0.35, 0.35, 0.40], [0.75, 0.75, 0.80], [0.3, 0.3, 0.3], 0.25),
        create_Sphere([0.10, 0, -1], 0.5, 1, [0.10, 0.25, 0.60], [0.10, 0.25, 0.85], blanc, 0.35),
        create_Sphere([-0.95, -0.15, -1.5], 0.35, 2, [0.60, 0.15, 0.15], [0.85, 0.15, 0.12], blanc, 0.35),
        create_Sphere([0.72, -0.3, -0.45], 0.2, 3, [0.60, 0.45, 0.10], [0.95, 0.65, 0.10], blanc, 0.35),
    ]


def rendu(fichier, scene_objs, cfg=CONFIG, largeur=w):
    t_total = time.perf_counter()
    hauteur = largeur * 3 // 4
    ratio = float(largeur) / hauteur
    S_loc = (-1., -1. / ratio, 1., 1. / ratio)
    xs = np.linspace(S_loc[0], S_loc[2], largeur)
    ys = np.linspace(S_loc[1], S_loc[3], hauteur)
    pas = xs[1] - xs[0]
    img = np.zeros((hauteur, largeur, 3))

    ctx = (scene_objs, cfg)
    pool = None
    if cfg["multiprocessing"]:
        n_workers = cfg["workers"] or os.cpu_count()
        pool = Pool(processes=n_workers, initializer=_init_worker, initargs=(ctx,))
    else:
        _init_worker(ctx)

    t_p1 = t_p2 = 0.0
    taux_aa = 0.0

    try:
        t0 = time.perf_counter()
        if cfg["antialiasing"] and not cfg["aa_adaptatif"] and cfg["n_aa"] > 1:
            # AA uniforme direct
            tasks = [(x, ys, cfg["n_aa"], pas) for x in xs]
            for i, col in enumerate(_exec_colonnes(tasks, pool)):
                img[::-1, i] = col
            taux_aa = 100.0
            t_p1 = time.perf_counter() - t0
        else:
            # Passe 1 : 1 rayon / pixel
            tasks_1 = [(x, ys, 1, pas) for x in xs]
            for i, col in enumerate(_exec_colonnes(tasks_1, pool)):
                img[::-1, i] = col
            t_p1 = time.perf_counter() - t0

            # Passe 2 : AA adaptatif
            if cfg["antialiasing"] and cfg["n_aa"] > 1:
                t0 = time.perf_counter()
                vue = np.clip(img, 0., 1.)
                seuil = cfg["seuil_aa"]
                mask = np.zeros((hauteur, largeur), dtype=bool)
                dv = np.abs(vue[1:] - vue[:-1]).max(axis=2) > seuil
                dh = np.abs(vue[:, 1:] - vue[:, :-1]).max(axis=2) > seuil
                mask[1:] |= dv
                mask[:-1] |= dv
                mask[:, 1:] |= dh
                mask[:, :-1] |= dh
                mask_ys = mask[::-1]
                taux_aa = 100.0 * float(mask.mean())

                tasks_2 = [(x, ys[mask_ys[:, i]], cfg["n_aa"], pas) for i, x in enumerate(xs)]
                for i, col in enumerate(_exec_colonnes(tasks_2, pool)):
                    if col:
                        img[::-1, i][mask_ys[:, i]] = col
                t_p2 = time.perf_counter() - t0
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    t0 = time.perf_counter()
    plt.imsave(fichier, np.clip(img, 0., 1.))
    t_save = time.perf_counter() - t0
    t_total = time.perf_counter() - t_total

    mode_aa = "off" if not cfg["antialiasing"] else ("adaptatif" if cfg["aa_adaptatif"] else "uniforme")
    print(
        f"{fichier:<26} | mp={str(cfg['multiprocessing']):<5} | aa={mode_aa:<9} "
        f"({taux_aa:5.1f}%) | p1={t_p1:.3f}s | p2={t_p2:.3f}s | save={t_save:.3f}s | total={t_total:.3f}s"
    )
    return t_total


def comparer_temps(scene_objs, largeur=400):
    scenarios = [
        ("seq_no_aa", {"multiprocessing": False, "antialiasing": False}),
        ("mp_no_aa", {"multiprocessing": True, "antialiasing": False}),
        ("mp_aa_unif", {"multiprocessing": True, "antialiasing": True, "aa_adaptatif": False}),
        ("mp_aa_adap", {"multiprocessing": True, "antialiasing": False, "aa_adaptatif": True}),
    ]
    resultats = {}
    for nom, overrides in scenarios:
        cfg = {**CONFIG, **overrides}
        resultats[nom] = rendu(fr"images\bench_{nom}.png", scene_objs, cfg=cfg, largeur=largeur)


if __name__ == "__main__":
    scene_sujet = build_scene()
    comparer_temps(scene_sujet, largeur=400)