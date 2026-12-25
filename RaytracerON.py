import math
import numpy as np

w, h = 800, 600
C = np.array([0., 0.1, 1.1])
Q = np.array([0., 0.3, 0.])
r = float(w) / h
S = (-1., -1. / r, 1., 1. / r)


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


def create_Sphere(C_obj, R, i):
    """Sphère de centre C_obj, rayon R et index i."""
    return {
        "type": "sphere",
        "center": np.asarray(C_obj, dtype=float),
        "radius": float(R),
        "index": i,
    }


def create_Plane(P, n, i):
    """Plan passant par P, de normale unitaire n et index i."""
    return {
        "type": "plane",
        "position": np.asarray(P, dtype=float),
        "normal": normalize(n),
        "index": i,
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
    a = np.dot(D, D)
    b = np.dot(D, OC)
    c = np.dot(OC, OC) - sphere["radius"] ** 2
    delta = b * b - a * c
    if delta < 0:
        return np.inf
    s = math.sqrt(delta)
    t1 = (-b - s) / a
    if t1 > 0:
        return t1
    t2 = (-b + s) / a
    return t2 if t2 > 0 else np.inf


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