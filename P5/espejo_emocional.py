"""Prototipo 1 · Espejo emocional.

Detecta las caras con MediaPipe Face Landmarker, las alinea con los landmarks de los
ojos y clasifica la emoción con la CNN entrenada en VC_P5_entrenamiento.ipynb.
La escena *reacciona* a la emoción dominante con efectos anclados a la cara:

    ALEGRIA   confeti saliendo de las comisuras y tono cálido
    TRISTEZA  nube sobre la cabeza con lluvia y tono azul apagado
    ENFADO    vapor saliendo de las sienes, tono rojo y temblor
    SORPRESA  signos de exclamación sobre la cabeza y pulso de zoom
    MIEDO     viñeta oscura que parpadea
    ASCO      tono verdoso y burbujas saliendo de la boca

Modo RETO (tecla r): el programa pide una emoción y hay que imitarla antes de que
se acabe el tiempo. Cada acierto suma puntos.

Teclas:  r reto   m cambia CNN/SVM   l landmarks   e efectos   q/ESC salir

Uso:  python espejo_emocional.py [--fuente 0|video.mp4] [--grabar salida.mp4]
"""
import os
import random
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np

from comun import (MENTON, FRENTE, COMISURA_DER, COMISURA_IZQ, LABIO_INF, SIEN_DER, SIEN_IZQ,
                   DetectorCaras, Particulas, alinear_cara, argumentos, bucle_video,
                   dibujar_malla, mezclar, rotar_puntos, texto, texto_centrado)
from modelo_emociones import (CLASES, COLORES, ClasificadorEmociones, ClasificadorEmocionesSVM)

SUAVIZADO = 0.3           # peso del fotograma actual en la media exponencial
EMOCIONES_RETO = ["ALEGRIA", "SORPRESA", "ENFADO", "TRISTEZA", "NEUTRAL"]
T_RONDA = 6.0             # segundos para conseguir cada emoción
T_SOSTENER = 0.6          # segundos manteniendo la emoción para que cuente
RONDAS = 5


class Seguimiento:
    """Asocia caras entre fotogramas por cercanía y suaviza sus probabilidades."""

    def __init__(self):
        self.pistas = []  # dicts: centro, probs, visto

    def actualizar(self, caras, probs, ahora):
        nuevas = []
        libres = list(self.pistas)
        for cara, p in zip(caras, probs):
            x0, y0, x1, y1 = cara.caja
            c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
            mejor = min(libres, key=lambda t: np.linalg.norm(t["centro"] - c), default=None)
            if mejor is not None and np.linalg.norm(mejor["centro"] - c) < (x1 - x0):
                libres.remove(mejor)
                mejor["probs"] = (1 - SUAVIZADO) * mejor["probs"] + SUAVIZADO * p
                mejor["centro"], mejor["visto"] = c, ahora
                nuevas.append(mejor)
            else:
                nuevas.append({"centro": c, "probs": p.copy(), "visto": ahora})
        self.pistas = nuevas
        return [t["probs"] for t in nuevas]


class Espejo:
    def __init__(self):
        self.detector = DetectorCaras(max_caras=3, blendshapes=False)
        self.modelos = [ClasificadorEmociones()]
        try:
            self.modelos.append(ClasificadorEmocionesSVM())
        except Exception as e:  # el SVM es opcional
            print("SVM no disponible:", e)
        self.i_modelo = 0
        self.seg = Seguimiento()
        self.part = Particulas(900)
        self.ver_malla = False
        self.efectos = True
        self.t_prev = time.perf_counter()
        self.reto = None

    # ------------------------------------------------------------------ teclas
    def teclado(self, k):
        if k == ord("m"):
            self.i_modelo = (self.i_modelo + 1) % len(self.modelos)
        elif k == ord("l"):
            self.ver_malla = not self.ver_malla
        elif k == ord("e"):
            self.efectos = not self.efectos
        elif k == ord("r"):
            self.reto = None if self.reto else self.nuevo_reto()

    def nuevo_reto(self):
        objetivos = random.sample(EMOCIONES_RETO, len(EMOCIONES_RETO))
        while len(objetivos) < RONDAS:
            objetivos.append(random.choice(EMOCIONES_RETO))
        return {"objetivos": objetivos[:RONDAS], "ronda": 0, "puntos": 0, "t0": time.perf_counter(),
                "sostenido": 0.0, "mensaje": None, "t_msg": 0, "fin": False}

    # ------------------------------------------------------------------ efectos
    def efecto(self, img, cara, emo, fuerza, dt):
        h, w = img.shape[:2]
        de = cara.dist_ojos
        t = time.perf_counter()
        if emo == "ALEGRIA":
            mezclar(img, np.full_like(img, (60, 170, 255)), 0.18 * fuerza)
            for i in (COMISURA_IZQ, COMISURA_DER):
                x, y = cara.pt(i)
                for _ in range(int(6 * fuerza)):
                    col = random.choice([(0, 215, 255), (255, 80, 200), (80, 255, 120), (255, 200, 0), (60, 60, 255)])
                    self.part.emitir(x, y, random.uniform(-260, 260), random.uniform(-420, -120), col,
                                     vida=1.4, radio=int(de * 0.06) + 2, tipo="rect")
        elif emo == "TRISTEZA":
            gris = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            mezclar(img, gris, 0.6 * fuerza)
            mezclar(img, np.full_like(img, (140, 70, 20)), 0.22 * fuerza)
            # nube sobre la cabeza que sigue la inclinación
            fr = cara.pt(FRENTE)
            arriba = fr + (fr - cara.pt(MENTON)) * 0.45
            nube = rotar_puntos([[-0.9, 0], [-0.4, -0.25], [0.15, -0.35], [0.7, -0.15], [1.0, 0.1], [0.0, 0.1]],
                                (0, 0), cara.roll) * de + arriba
            for (x, y), r in zip(nube, (0.45, 0.55, 0.65, 0.55, 0.4, 0.55)):
                cv2.circle(img, (int(x), int(y)), int(r * de), (120, 110, 105), -1, cv2.LINE_AA)
            for _ in range(int(4 * fuerza)):
                x = arriba[0] + random.uniform(-1.0, 1.0) * de
                self.part.emitir(x, arriba[1] + 0.3 * de, 0, random.uniform(200, 300), (230, 160, 90),
                                 vida=1.2, radio=3, gravedad=900, tipo="gota")
        elif emo == "ENFADO":
            mezclar(img, np.full_like(img, (30, 30, 230)), 0.25 * fuerza)
            for i, sentido in ((SIEN_IZQ, -1), (SIEN_DER, 1)):
                x, y = cara.pt(i)
                if random.random() < 0.6 * fuerza:
                    self.part.emitir(x, y - 0.3 * de, sentido * random.uniform(60, 160), random.uniform(-200, -100),
                                     (235, 235, 235), vida=0.6, radio=int(de * 0.07) + 2, gravedad=-60, tipo="humo")
            if fuerza > 0.5:  # temblor
                dx, dy = np.random.randint(-6, 7, 2)
                img[:] = cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h),
                                        borderMode=cv2.BORDER_REPLICATE)
        elif emo == "SORPRESA":
            fr = cara.pt(FRENTE)
            arriba = fr + (fr - cara.pt(MENTON)) * 0.35
            s = 1 + 0.15 * np.sin(t * 12)
            for k, desp in enumerate((-0.8, 0, 0.8)):
                x, y = rotar_puntos([[desp * de, -0.2 * de * (k == 1)]], (0, 0), cara.roll)[0] + arriba
                texto(img, "!", (x - 10, y), max(1.0, s * de / 45), (60, 230, 255), 5)
            zoom = 1 + 0.06 * fuerza * (0.5 + 0.5 * np.sin(t * 10))
            M = cv2.getRotationMatrix2D(tuple(map(float, cara.pt(LABIO_INF))), 0, zoom)
            img[:] = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        elif emo == "MIEDO":
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            cx, cy = cara.pt(LABIO_INF)
            d = np.sqrt(((xx - cx) / w) ** 2 + ((yy - cy) / h) ** 2)
            parpadeo = 0.75 + 0.25 * (random.random() > 0.15)
            mascara = np.clip(1.15 - 1.6 * d, 0.05, 1)[..., None] * parpadeo
            img[:] = (img * (1 - fuerza + fuerza * mascara)).astype(np.uint8)
        elif emo == "ASCO":
            mezclar(img, np.full_like(img, (60, 200, 90)), 0.28 * fuerza)
            x, y = cara.pt(LABIO_INF)
            for _ in range(int(2 * fuerza)):
                self.part.emitir(x, y, random.uniform(-80, 80), random.uniform(20, 120), (80, 220, 120),
                                 vida=1.0, radio=int(de * 0.08) + 2, gravedad=300)

    # ------------------------------------------------------------------ paneles
    def panel_barras(self, img, probs, modelo):
        x0, y0, ancho = 12, 16, 200
        sub = img[y0 - 8:y0 + 7 * 24 + 30, x0 - 8:x0 + ancho + 110]
        mezclar(sub, np.zeros_like(sub), 0.5)
        texto(img, f"Modelo: {modelo}", (x0, y0 + 8), 0.5)
        for k, (c, p) in enumerate(zip(CLASES, probs)):
            y = y0 + 22 + k * 24
            cv2.rectangle(img, (x0 + 95, y), (x0 + 95 + int(p * ancho), y + 16), COLORES[c], -1)
            texto(img, c, (x0, y + 14), 0.45)
            texto(img, f"{p * 100:3.0f}%", (x0 + 100 + int(p * ancho), y + 14), 0.42)

    def dibujar_reto(self, img, probs):
        r = self.reto
        ahora = time.perf_counter()
        h, w = img.shape[:2]
        if r["fin"]:
            mezclar(img, np.zeros_like(img), 0.45)
            texto_centrado(img, "RETO COMPLETADO", h // 2 - 30, 1.4, (0, 230, 255))
            texto_centrado(img, f"{r['puntos']} / {RONDAS} emociones", h // 2 + 25, 1.1)
            texto_centrado(img, "pulsa r para volver a jugar", h // 2 + 70, 0.7)
            return
        objetivo = r["objetivos"][r["ronda"]]
        restante = T_RONDA - (ahora - r["t0"])
        k = CLASES.index(objetivo)
        conseguido = probs is not None and probs.argmax() == k and probs[k] > 0.45
        r["sostenido"] = r["sostenido"] + self.dt if conseguido else max(0.0, r["sostenido"] - self.dt)
        texto_centrado(img, f"Pon cara de: {objetivo}", 50, 1.2, COLORES[objetivo])
        # barra de tiempo y barra de "mantener"
        cv2.rectangle(img, (w // 2 - 150, 66), (w // 2 - 150 + int(300 * max(restante, 0) / T_RONDA), 76),
                      (255, 255, 255), -1)
        cv2.rectangle(img, (w // 2 - 150, 82), (w // 2 - 150 + int(300 * min(r["sostenido"] / T_SOSTENER, 1)), 92),
                      COLORES[objetivo], -1)
        texto(img, f"Puntos {r['puntos']}   Ronda {r['ronda'] + 1}/{RONDAS}", (w - 300, 30), 0.65)
        if r["sostenido"] >= T_SOSTENER or restante <= 0:
            exito = r["sostenido"] >= T_SOSTENER
            r["puntos"] += int(exito)
            r["mensaje"], r["t_msg"] = ("BIEN!" if exito else "TIEMPO!"), ahora
            if exito:
                for _ in range(120):
                    self.part.emitir(w / 2, h / 2, random.uniform(-500, 500), random.uniform(-600, 100),
                                     COLORES[objetivo], vida=1.5, radio=5, tipo="rect")
            r["ronda"] += 1
            r["t0"], r["sostenido"] = ahora, 0.0
            if r["ronda"] >= RONDAS:
                r["fin"] = True
        if r["mensaje"] and ahora - r["t_msg"] < 0.9:
            col = (80, 255, 80) if r["mensaje"] == "BIEN!" else (60, 60, 255)
            texto_centrado(img, r["mensaje"], h // 2, 2.2, col, 5)

    # ------------------------------------------------------------------ fotograma
    def procesar(self, frame):
        ahora = time.perf_counter()
        self.dt = min(ahora - self.t_prev, 0.1)
        self.t_prev = ahora
        caras = self.detector.detectar(frame)
        img = frame.copy()
        modelo = self.modelos[self.i_modelo]
        probs_main = None
        if caras:
            gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            recortes = np.stack([alinear_cara(gris, c) for c in caras])
            probs = self.seg.actualizar(caras, modelo.probabilidades(recortes), ahora)
            principal, probs_main = caras[0], probs[0]
            emo = CLASES[int(probs_main.argmax())]
            if self.efectos:
                self.efecto(img, principal, emo, float(np.clip((probs_main.max() - 0.3) / 0.4, 0, 1)), self.dt)
            for cara, p in zip(caras, probs):
                e = CLASES[int(p.argmax())]
                if self.ver_malla:
                    dibujar_malla(img, cara, COLORES[e])
                x0, y0, x1, y1 = cara.caja
                texto(img, f"{e} {p.max() * 100:.0f}%", (x0, y1 + 28), 0.7, COLORES[e])
            # miniatura de la cara alineada que ve el clasificador
            mini = cv2.resize(recortes[0], (96, 96), interpolation=cv2.INTER_NEAREST)
            img[-108:-12, 12:108] = cv2.cvtColor(mini, cv2.COLOR_GRAY2BGR)
            cv2.rectangle(img, (12, img.shape[0] - 108), (108, img.shape[0] - 12), (255, 255, 255), 1)
        else:
            self.seg.pistas = []
            texto_centrado(img, "No se detecta ninguna cara", img.shape[0] // 2, 0.9)
        self.part.actualizar_y_dibujar(img, self.dt)
        if probs_main is not None:
            self.panel_barras(img, probs_main, modelo.nombre)
        if self.reto:
            self.dibujar_reto(img, probs_main)
        else:
            texto(img, "r: reto  m: modelo  l: landmarks  e: efectos  q: salir",
                  (120, img.shape[0] - 14), 0.45, (220, 220, 220))
        return img


if __name__ == "__main__":
    args = argumentos("Espejo emocional: reacciona a la emoción de tu cara")
    espejo = Espejo()
    bucle_video(args, espejo.procesar, "Espejo emocional", espejo.teclado)
