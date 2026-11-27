"""Core method extracted from the completed thesis experiments; no import-time jobs."""


import math



import numpy as np

R_G_FROM_L = np.array(
    [
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
    ]
)

CLASS_MERGE = {"Truck": "Car", "Van": "Car", "Bus": "Car"}

def normalize_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi

def format_matrix(name: str, matrix: np.ndarray) -> str:
    values = " ".join(f"{value:.16g}" for value in matrix.reshape(-1))
    return f"{name}: {values}"

def frame_transform(extrinsic: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zwróć R_L->G, t_L->G i R_G->C dla wspólnego początku w kamerze."""
    rotation_c_from_l = np.asarray(extrinsic["rotation"], dtype=float).reshape(3, 3)
    translation_c_from_l = np.asarray(
        extrinsic["translation"], dtype=float
    ).reshape(3)

    rotation_l_from_g = R_G_FROM_L.T
    rotation_c_from_g = rotation_c_from_l @ rotation_l_from_g

    # Układy C i G mają ten sam początek (środek kamery), dlatego po
    # przekształceniu G->C nie występuje translacja.
    # W idealnej kalibracji R_C<-L byłaby macierzą ortonormalną i można byłoby
    # użyć transpozycji. Pliki DAIR nie zawsze spełniają ten warunek z
    # dokładnością numeryczną, dlatego rozwiązujemy równanie R_C<-G t_G<-L=t_C<-L.
    translation_g_from_l = np.linalg.solve(
        rotation_c_from_g, translation_c_from_l
    )
    return R_G_FROM_L, translation_g_from_l, rotation_c_from_g

def convert_label(item: dict, rotation_g_from_l: np.ndarray,
                  translation_g_from_l: np.ndarray) -> str | None:
    h = float(item["3d_dimensions"]["h"])
    w = float(item["3d_dimensions"]["w"])
    length = float(item["3d_dimensions"]["l"])
    if w <= 0.0 or h <= 0.0 or length <= 0.0:
        return None

    center_l = np.array(
        [float(item["3d_location"][axis]) for axis in "xyz"], dtype=float
    )
    bottom_l = center_l - np.array([0.0, 0.0, h / 2.0])
    bottom_g = rotation_g_from_l @ bottom_l + translation_g_from_l

    yaw_l = float(item["rotation"])
    length_direction_l = np.array([math.cos(yaw_l), math.sin(yaw_l), 0.0])
    length_direction_g = rotation_g_from_l @ length_direction_l
    yaw_g = math.atan2(-length_direction_g[2], length_direction_g[0])
    alpha = normalize_angle(yaw_g - math.atan2(bottom_g[0], bottom_g[2]))

    object_class = str(item["type"]).title()
    object_class = CLASS_MERGE.get(object_class, object_class)
    bbox = item["2d_box"]
    fields = [
        object_class,
        str(item["truncated_state"]),
        str(item["occluded_state"]),
        f"{alpha:.16g}",
        str(bbox["xmin"]),
        str(bbox["ymin"]),
        str(bbox["xmax"]),
        str(bbox["ymax"]),
        f"{h:.16g}",
        f"{w:.16g}",
        f"{length:.16g}",
        *(f"{value:.16g}" for value in bottom_g),
        f"{yaw_g:.16g}",
    ]
    return " ".join(fields)
