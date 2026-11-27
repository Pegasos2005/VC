"""Utilidades comunes a los dos prototipos: detector de caras y landmarks con
MediaPipe Face Landmarker, alineado de la cara, captura de vídeo y grabación.
"""
import os
import argparse
import math
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

DIR = Path(__file__).resolve().parent
RUTA_LANDMARKER = DIR / "modelos" / "face_landmarker.task"
URL_LANDMARKER = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/1/face_landmarker.task")

# Índices de la malla de 468/478 puntos de MediaPipe
OJO_IZQ = (33, 133)      # ojo a la izquierda de la imagen (comisura exterior, interior)
OJO_DER = (362, 263)     # ojo a la derecha de la imagen (comisura interior, exterior)
LABIO_SUP, LABIO_INF = 13, 14
COMISURA_IZQ, COMISURA_DER = 61, 291
NARIZ = 1
FRENTE = 10
MENTON = 152
SIEN_IZQ, SIEN_DER = 234, 454
OVALO = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
         400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
         54, 103, 67, 109]


def descargar_modelo():
    if not RUTA_LANDMARKER.exists():
        RUTA_LANDMARKER.parent.mkdir(exist_ok=True)
        print("Descargando face_landmarker.task ...")
        urllib.request.urlretrieve(URL_LANDMARKER, RUTA_LANDMARKER)
    return str(RUTA_LANDMARKER)


class Cara:
    """Una cara detectada: landmarks en píxeles (478x3) y blendshapes (dict)."""

    def __init__(self, puntos, blend):
        self.p = puntos
        self.blend = blend

    def pt(self, i):
        return self.p[i, :2]

    def ipt(self, i):
        return tuple(int(v) for v in self.p[i, :2])

    @property
    def ojos(self):
        oi = self.p[list(OJO_IZQ), :2].mean(0)
        od = self.p[list(OJO_DER), :2].mean(0)
        return oi, od

    @property
    def dist_ojos(self):
        oi, od = self.ojos
        return float(np.linalg.norm(od - oi))

    @property
    def roll(self):
        """Inclinación de la cabeza en grados (positivo = gira en sentido horario)."""
        oi, od = self.ojos
        return math.degrees(math.atan2(od[1] - oi[1], od[0] - oi[0]))

    @property
    def caja(self):
        x0, y0 = self.p[:, :2].min(0)
        x1, y1 = self.p[:, :2].max(0)
        return int(x0), int(y0), int(x1), int(y1)

    def apertura_boca(self):
        """Distancia entre labios normalizada por la anchura de la boca."""
        alto = np.linalg.norm(self.pt(LABIO_SUP) - self.pt(LABIO_INF))
        ancho = np.linalg.norm(self.pt(COMISURA_IZQ) - self.pt(COMISURA_DER)) + 1e-6
        return float(alto / ancho)


class DetectorCaras:
    """Envuelve MediaPipe Face Landmarker en modo vídeo."""

    def __init__(self, max_caras=2, blendshapes=True):
        opciones = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=descargar_modelo()),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max_caras,
            output_face_blendshapes=blendshapes,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.det = vision.FaceLandmarker.create_from_options(opciones)
        self.t0 = time.perf_counter()
        self.ultimo_ts = -1

    def detectar(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        ts = int((time.perf_counter() - self.t0) * 1000)
        ts = max(ts, self.ultimo_ts + 1)  # los timestamps deben ser crecientes
        self.ultimo_ts = ts
        res = self.det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        caras = []
        for k, lms in enumerate(res.face_landmarks):
            p = np.array([[l.x * w, l.y * h, l.z * w] for l in lms], dtype=np.float32)
            blend = {}
            if res.face_blendshapes:
                blend = {c.category_name: c.score for c in res.face_blendshapes[k]}
            caras.append(Cara(p, blend))
        # La cara más grande primero
        caras.sort(key=lambda c: -c.dist_ojos)
        return caras

    def cerrar(self):
        self.det.close()


def alinear_cara(gris, cara, tam=48, margen=1.12):
    """Recorta la cara rotada para dejar los ojos en horizontal, en formato FER2013.

    Se calcula una única transformación afín (rotación + escala + traslación)
    a partir de los landmarks, sin rotar el fotograma completo.
    """
    oi, od = cara.ojos
    centro = (oi + od) / 2
    R = cv2.getRotationMatrix2D((float(centro[0]), float(centro[1])), cara.roll, 1.0)
    pts = cara.p[:, :2] @ R[:, :2].T + R[:, 2]
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    lado = max(x1 - x0, y1 - y0) * margen
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = tam / lado
    A = np.array([[s, 0, -s * (cx - lado / 2)], [0, s, -s * (cy - lado / 2)]])
    M = A @ np.vstack([R, [0, 0, 1]])
    return cv2.warpAffine(gris, M, (tam, tam), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


# ----------------------------------------------------------------------------
# Dibujo
# ----------------------------------------------------------------------------
def texto(img, s, org, escala=0.7, color=(255, 255, 255), grosor=2, fondo=None):
    x, y = int(org[0]), int(org[1])
    if fondo is not None:
        (tw, th), b = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, escala, grosor)
        cv2.rectangle(img, (x - 4, y - th - 6), (x + tw + 4, y + b + 2), fondo, -1)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), grosor + 2, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)


def texto_centrado(img, s, cy, escala=1.2, color=(255, 255, 255), grosor=3):
    (tw, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, escala, grosor)
    texto(img, s, ((img.shape[1] - tw) // 2, cy), escala, color, grosor)


def mezclar(img, overlay, alfa):
    cv2.addWeighted(overlay, alfa, img, 1 - alfa, 0, dst=img)


def dibujar_malla(img, cara, color=(0, 255, 0)):
    ovalo = np.array([cara.ipt(i) for i in OVALO], np.int32)
    cv2.polylines(img, [ovalo], True, color, 1, cv2.LINE_AA)
    for i in (*OJO_IZQ, *OJO_DER, LABIO_SUP, LABIO_INF, COMISURA_IZQ, COMISURA_DER, NARIZ):
        cv2.circle(img, cara.ipt(i), 2, color, -1, cv2.LINE_AA)


def rotar_puntos(pts, centro, grados):
    """Rota una lista de puntos (N,2) alrededor de centro."""
    a = math.radians(grados)
    c, s = math.cos(a), math.sin(a)
    d = np.asarray(pts, np.float32) - centro
    return np.stack([d[:, 0] * c - d[:, 1] * s, d[:, 0] * s + d[:, 1] * c], 1) + centro


class Particulas:
    """Sistema de partículas sencillo (confeti, lluvia, vapor, migas, explosiones)."""

    def __init__(self, maximo=600):
        self.p = []
        self.maximo = maximo

    def emitir(self, x, y, vx, vy, color, vida=1.0, radio=4, gravedad=400.0, tipo="circulo"):
        if len(self.p) < self.maximo:
            self.p.append({"x": x, "y": y, "vx": vx, "vy": vy, "c": color, "vida": vida,
                           "v0": vida, "r": radio, "g": gravedad, "tipo": tipo})

    def actualizar_y_dibujar(self, img, dt):
        h, w = img.shape[:2]
        vivas = []
        for q in self.p:
            q["vida"] -= dt
            q["vy"] += q["g"] * dt
            q["x"] += q["vx"] * dt
            q["y"] += q["vy"] * dt
            if q["vida"] <= 0 or not (-50 < q["x"] < w + 50 and -200 < q["y"] < h + 50):
                continue
            vivas.append(q)
            f = q["vida"] / q["v0"]
            x, y, r = int(q["x"]), int(q["y"]), max(1, int(q["r"] * (0.5 + 0.5 * f)))
            if q["tipo"] == "gota":
                cv2.line(img, (x, y), (x, y + 3 * r), q["c"], max(1, r // 2), cv2.LINE_AA)
            elif q["tipo"] == "rect":
                cv2.rectangle(img, (x - r, y - r // 2), (x + r, y + r // 2), q["c"], -1)
            elif q["tipo"] == "humo":
                cv2.circle(img, (x, y), int(q["r"] * (2 - f)), q["c"], -1, cv2.LINE_AA)
            else:
                cv2.circle(img, (x, y), r, q["c"], -1, cv2.LINE_AA)
        self.p = vivas


# ----------------------------------------------------------------------------
# Bucle de vídeo común: webcam o archivo, grabación opcional
# ----------------------------------------------------------------------------
FPS_GRABACION = 20  # fps del vídeo grabado con la webcam (--grabar)


def argumentos(descripcion):
    ap = argparse.ArgumentParser(description=descripcion)
    ap.add_argument("--fuente", default="0", help="índice de cámara o ruta a un vídeo (por defecto 0)")
    ap.add_argument("--grabar", default=None, help="guarda la salida en este .mp4")
    ap.add_argument("--ancho", type=int, default=960, help="ancho de procesado")
    ap.add_argument("--sin-espejo", action="store_true", help="no voltear la imagen de la webcam")
    return ap.parse_args()


def bucle_video(args, procesar, titulo, teclado=None):
    """Lee fotogramas, llama a procesar(frame) -> frame y muestra/graba el resultado.

    teclado(tecla) recibe cada tecla pulsada. ESC o q para salir.
    """
    fuente = int(args.fuente) if args.fuente.isdigit() else args.fuente
    es_camara = isinstance(fuente, int)
    cap = cv2.VideoCapture(fuente, cv2.CAP_DSHOW) if es_camara and os.name == "nt" else cv2.VideoCapture(fuente)
    if es_camara:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir la fuente {args.fuente}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    escritor = None
    fps, t_prev = 0.0, time.perf_counter()
    cv2.namedWindow(titulo, cv2.WINDOW_NORMAL)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if es_camara and not args.sin_espejo:
            frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        if w != args.ancho:
            frame = cv2.resize(frame, (args.ancho, int(h * args.ancho / w)))
        salida = procesar(frame)
        t = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(t - t_prev, 1e-6)
        t_prev = t
        texto(salida, f"{fps:4.1f} fps", (salida.shape[1] - 110, salida.shape[0] - 12), 0.5)
        if args.grabar:
            if escritor is None:
                escritor = cv2.VideoWriter(args.grabar, cv2.VideoWriter_fourcc(*"mp4v"),
                                           fps_in if not es_camara else FPS_GRABACION,
                                           (salida.shape[1], salida.shape[0]))
                t_inicio, escritos = t, 0
            # Con la webcam, cada fotograma se repite las veces necesarias para que el vídeo
            # dure lo mismo que la sesión real aunque el procesado vaya a menos fps.
            veces = 1 if not es_camara else int((t - t_inicio) * FPS_GRABACION) + 1 - escritos
            for _ in range(max(veces, 0)):
                escritor.write(salida)
                escritos += 1
        cv2.imshow(titulo, salida)
        k = cv2.waitKey(1) & 0xFF
        if k in (27, ord("q")):
            break
        if teclado and k != 255:
            teclado(k)
    cap.release()
    if escritor:
        escritor.release()
    cv2.destroyAllWindows()
