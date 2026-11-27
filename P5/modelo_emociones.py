"""Arquitectura de la CNN de emociones y utilidades compartidas.

Lo usan el cuaderno de entrenamiento (VC_P5_entrenamiento.ipynb) y los prototipos.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Orden de las carpetas de FER2013 (orden alfabético de las clases originales)
CLASES_EN = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
CLASES = ["ENFADO", "ASCO", "MIEDO", "ALEGRIA", "NEUTRAL", "TRISTEZA", "SORPRESA"]
# Colores BGR para dibujar cada emoción
COLORES = {
    "ENFADO": (40, 40, 230),
    "ASCO": (60, 160, 60),
    "MIEDO": (140, 60, 140),
    "ALEGRIA": (0, 210, 255),
    "NEUTRAL": (180, 180, 180),
    "TRISTEZA": (200, 120, 30),
    "SORPRESA": (230, 120, 230),
}
TAM = 48
MEDIA, DESV = 0.5, 0.25

DIR_MODELOS = Path(__file__).resolve().parent / "modelos"
RUTA_CNN = DIR_MODELOS / "emociones_cnn.pt"


def _bloque(c_in, c_out, p_drop):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Dropout(p_drop),
    )


class EmoCNN(nn.Module):
    """CNN tipo VGG para imágenes 48x48 en gris.

    4 bloques conv (32-64-128-256), cada uno con dos convoluciones 3x3 + BN + ReLU,
    max-pooling y dropout. 48 -> 24 -> 12 -> 6 -> 3. Cabeza densa 2304 -> 256 -> 7.
    """

    def __init__(self, n_clases=7):
        super().__init__()
        self.features = nn.Sequential(
            _bloque(1, 32, 0.1),
            _bloque(32, 64, 0.2),
            _bloque(64, 128, 0.25),
            _bloque(128, 256, 0.3),
        )
        self.clasificador = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 3 * 3, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, n_clases),
        )

    def forward(self, x):
        return self.clasificador(self.features(x))


def a_tensor(caras):
    """Array uint8 (N,48,48) o (48,48) -> tensor float normalizado (N,1,48,48)."""
    caras = np.asarray(caras, dtype=np.float32)
    if caras.ndim == 2:
        caras = caras[None]
    t = torch.from_numpy(caras / 255.0).unsqueeze(1)
    return (t - MEDIA) / DESV


def caracteristicas_hog_lbp(caras):
    """Descriptores clásicos para el modelo SVM: HOG + histogramas LBP por celdas.

    - HOG: celdas 6x6, bloques 2x2, 9 orientaciones -> 1764 valores.
    - LBP uniforme (P=8, R=1, 10 códigos) en una rejilla 6x6 de celdas 8x8 -> 360 valores.
    """
    from skimage.feature import hog, local_binary_pattern

    caras = np.asarray(caras)
    if caras.ndim == 2:
        caras = caras[None]
    salida = []
    for c in caras:
        h = hog(c, orientations=9, pixels_per_cell=(6, 6), cells_per_block=(2, 2),
                block_norm="L2-Hys", feature_vector=True)
        lbp = local_binary_pattern(c, P=8, R=1, method="uniform")
        hists = []
        for i in range(0, TAM, 8):
            for j in range(0, TAM, 8):
                hh, _ = np.histogram(lbp[i:i + 8, j:j + 8], bins=10, range=(0, 10))
                hists.append(hh / 64.0)
        salida.append(np.concatenate([h, np.concatenate(hists)]))
    return np.asarray(salida, dtype=np.float32)


class ClasificadorEmociones:
    """Carga la CNN entrenada y devuelve probabilidades por clase.

    Usa test-time augmentation sencillo: media de la imagen y su espejo.
    """

    nombre = "CNN"

    def __init__(self, ruta=RUTA_CNN):
        torch.set_num_threads(max(1, torch.get_num_threads() // 2))
        self.modelo = EmoCNN(len(CLASES))
        self.modelo.load_state_dict(torch.load(ruta, map_location="cpu"))
        self.modelo.eval()

    @torch.no_grad()
    def probabilidades(self, caras):
        x = a_tensor(caras)
        p = torch.softmax(self.modelo(x), 1) + torch.softmax(self.modelo(torch.flip(x, [3])), 1)
        return (p / 2).numpy()


class ClasificadorEmocionesSVM:
    """Modelo clásico (HOG + LBP + PCA + SVM) guardado con joblib."""

    nombre = "SVM HOG+LBP"

    def __init__(self, ruta=DIR_MODELOS / "emociones_svm.joblib"):
        import joblib
        self.modelo = joblib.load(ruta)

    def probabilidades(self, caras):
        # El SVM se entrena sin probability=True (5 veces más lento); se usa un
        # softmax de la función de decisión one-vs-rest como pseudo-probabilidad.
        d = self.modelo.decision_function(caracteristicas_hog_lbp(caras)) * 2.0
        e = np.exp(d - d.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)
