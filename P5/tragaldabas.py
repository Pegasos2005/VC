"""Prototipo 2 · Tragaldabas.

Juego para 1 o 2 jugadores controlado solo con la cara (MediaPipe Face Landmarker).
Cae comida desde arriba y hay que comérsela con la boca:

  - La posición de la boca (landmarks 13/14 y comisuras 61/291) es el "cazo".
  - Solo se come con la boca ABIERTA (apertura labios / anchura boca > umbral,
    reforzado con el blendshape jawOpen).
  - Las BOMBAS restan puntos y aturden 1 s: hay que cerrar la boca para esquivarlas.
  - Levantar las CEJAS (blendshape browInnerUp) activa la CAMARA LENTA durante 3 s
    (recarga de 10 s).
  - Con 15 puntos el jugador gana una corona que sigue la inclinación de su cabeza.

Con dos caras en imagen, el jugador 1 es la cara de la izquierda y el 2 la de la derecha.
La partida dura 45 s.

Teclas:  espacio empezar/reiniciar   l landmarks   q/ESC salir
Uso:     python tragaldabas.py [--fuente 0|video.mp4] [--grabar salida.mp4]
"""
import math
import random
import time

import cv2
import numpy as np

from comun import (COMISURA_DER, COMISURA_IZQ, FRENTE, LABIO_INF, LABIO_SUP, MENTON,
                   DetectorCaras, Particulas, argumentos, bucle_video, dibujar_malla, mezclar,
                   rotar_puntos, texto, texto_centrado)

DURACION = 45.0
UMBRAL_BOCA = 0.35
T_LENTA, RECARGA_LENTA = 3.0, 10.0
PUNTOS_CORONA = 15
COLOR_JUG = [(255, 180, 40), (80, 120, 255)]

# tipo: (puntos, probabilidad, radio relativo)
ALIMENTOS = {
    "manzana": (1, 0.45, 1.0),
    "donut": (2, 0.22, 1.1),
    "estrella": (5, 0.06, 1.0),
    "bomba": (-3, 0.27, 1.05),
}


def dibujar_alimento(img, tipo, x, y, r, t):
    x, y, r = int(x), int(y), int(r)
    if tipo == "manzana":
        cv2.circle(img, (x, y), r, (40, 40, 220), -1, cv2.LINE_AA)
        cv2.circle(img, (x - r // 3, y - r // 3), r // 4, (140, 140, 255), -1, cv2.LINE_AA)
        cv2.line(img, (x, y - r), (x + 2, y - r - r // 2), (30, 70, 90), 3, cv2.LINE_AA)
        cv2.ellipse(img, (x + r // 3, y - r - r // 4), (r // 3, r // 6), -30, 0, 360, (60, 190, 60), -1, cv2.LINE_AA)
    elif tipo == "donut":
        cv2.circle(img, (x, y), r, (90, 160, 220), -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), int(r * 0.85), (190, 120, 255), -1, cv2.LINE_AA)
        for k in range(6):
            a = k * math.pi / 3 + 0.4
            cv2.line(img, (int(x + 0.6 * r * math.cos(a)), int(y + 0.6 * r * math.sin(a))),
                     (int(x + 0.7 * r * math.cos(a + 0.3)), int(y + 0.7 * r * math.sin(a + 0.3))),
                     (255, 255, 120), 2, cv2.LINE_AA)
        cv2.circle(img, (x, y), int(r * 0.32), (0, 0, 0), -1, cv2.LINE_AA)
    elif tipo == "estrella":
        pts = []
        for k in range(10):
            a = -math.pi / 2 + k * math.pi / 5 + t * 2
            rr = r * (1.2 if k % 2 == 0 else 0.5)
            pts.append((x + rr * math.cos(a), y + rr * math.sin(a)))
        cv2.fillPoly(img, [np.int32(pts)], (0, 215, 255), cv2.LINE_AA)
        cv2.polylines(img, [np.int32(pts)], True, (0, 140, 200), 2, cv2.LINE_AA)
    elif tipo == "bomba":
        cv2.circle(img, (x, y), r, (35, 35, 35), -1, cv2.LINE_AA)
        cv2.circle(img, (x - r // 3, y - r // 3), r // 5, (110, 110, 110), -1, cv2.LINE_AA)
        cv2.line(img, (x + r // 2, y - r // 2 - 2), (x + r, y - r - 4), (80, 120, 160), 3, cv2.LINE_AA)
        if int(t * 10) % 2:
            cv2.circle(img, (x + r, y - r - 4), 5, (0, 200, 255), -1, cv2.LINE_AA)


def dibujar_corona(img, cara):
    de = cara.dist_ojos
    fr = cara.pt(FRENTE)
    base = fr + (fr - cara.pt(MENTON)) * 0.12
    forma = np.array([[-1.1, 0], [1.1, 0], [1.25, -1.0], [0.6, -0.45], [0, -1.25],
                      [-0.6, -0.45], [-1.25, -1.0]]) * [de * 0.9, de * 0.8]
    pts = rotar_puntos(forma, (0, 0), cara.roll) + base
    cv2.fillPoly(img, [np.int32(pts)], (0, 200, 255), cv2.LINE_AA)
    cv2.polylines(img, [np.int32(pts)], True, (0, 120, 190), 3, cv2.LINE_AA)
    for k in (2, 4, 6):
        cv2.circle(img, tuple(np.int32(pts[k])), int(de * 0.1) + 2, (60, 60, 230), -1, cv2.LINE_AA)


class Jugador:
    def __init__(self, i):
        self.i = i
        self.puntos = 0
        self.aturdido = 0.0
        self.lenta_hasta = 0.0
        self.recarga_hasta = 0.0
        self.boca = None       # (x, y, radio)
        self.abierta = False
        self.comidos = 0


class Juego:
    def __init__(self):
        self.detector = DetectorCaras(max_caras=2, blendshapes=True)
        self.part = Particulas(800)
        self.ver_malla = False
        self.t_prev = time.perf_counter()
        self.estado = "espera"     # espera -> jugando -> fin
        self.reiniciar()

    def reiniciar(self):
        self.jugadores = [Jugador(0), Jugador(1)]
        self.objetos = []
        self.textos = []           # (x, y, texto, color, t_fin)
        self.t_inicio = time.perf_counter()
        self.t_ultimo_obj = 0.0
        self.flash = 0.0

    def teclado(self, k):
        if k == ord(" "):
            if self.estado != "jugando":
                self.reiniciar()
                self.estado = "jugando"
        elif k == ord("l"):
            self.ver_malla = not self.ver_malla

    def soltar_objeto(self, w, escala):
        tipos = list(ALIMENTOS)
        tipo = random.choices(tipos, weights=[ALIMENTOS[t][1] for t in tipos])[0]
        r = escala * ALIMENTOS[tipo][2]
        self.objetos.append({"tipo": tipo, "x": random.uniform(r, w - r), "y": -r, "r": r,
                             "vy": random.uniform(140, 220), "vx": random.uniform(-40, 40)})

    def procesar(self, frame):
        ahora = time.perf_counter()
        dt = min(ahora - self.t_prev, 0.1)
        self.t_prev = ahora
        h, w = frame.shape[:2]
        img = frame.copy()
        caras = self.detector.detectar(frame)
        caras = sorted(caras, key=lambda c: c.pt(1)[0])          # izquierda -> derecha
        activos = []
        for j, cara in zip(self.jugadores, caras):
            sup, inf = cara.pt(LABIO_SUP), cara.pt(LABIO_INF)
            ancho = np.linalg.norm(cara.pt(COMISURA_IZQ) - cara.pt(COMISURA_DER))
            apertura = max(cara.apertura_boca(), cara.blend.get("jawOpen", 0) * 0.9)
            j.abierta = apertura > UMBRAL_BOCA and j.aturdido <= 0
            j.boca = ((sup + inf) / 2, max(ancho * 0.75, 12))
            cejas = cara.blend.get("browInnerUp", 0)
            if self.estado == "jugando" and cejas > 0.6 and ahora > j.recarga_hasta:
                j.lenta_hasta, j.recarga_hasta = ahora + T_LENTA, ahora + T_LENTA + RECARGA_LENTA
                self.textos.append((cara.pt(FRENTE)[0], cara.pt(FRENTE)[1] - 40, "CAMARA LENTA", (255, 255, 0), ahora + 1.2))
            activos.append((j, cara))

        lenta = any(ahora < j.lenta_hasta for j, _ in activos)
        if lenta:
            mezclar(img, np.full_like(img, (120, 60, 0)), 0.18)

        # ---------- lógica del juego
        restante = DURACION - (ahora - self.t_inicio)
        escala = max(18.0, 0.035 * w)
        if self.estado == "jugando":
            if restante <= 0:
                self.estado = "fin"
            dificultad = 1 + (ahora - self.t_inicio) / DURACION * 1.2
            if ahora - self.t_ultimo_obj > 0.9 / dificultad:
                self.soltar_objeto(w, escala)
                self.t_ultimo_obj = ahora
            factor = (0.35 if lenta else 1.0) * dificultad
            vivos = []
            for o in self.objetos:
                o["y"] += o["vy"] * factor * dt
                o["x"] += o["vx"] * factor * dt
                comido = False
                for j, cara in activos:
                    (bx, by), br = j.boca
                    if j.abierta and math.hypot(o["x"] - bx, o["y"] - by) < br + o["r"] * 0.5:
                        self.comer(j, o, ahora)
                        comido = True
                        break
                if not comido and o["y"] < h + o["r"]:
                    vivos.append(o)
            self.objetos = vivos
            for j in self.jugadores:
                j.aturdido = max(0.0, j.aturdido - dt)

        # ---------- dibujo
        for o in self.objetos:
            dibujar_alimento(img, o["tipo"], o["x"], o["y"], o["r"], ahora)
        for j, cara in activos:
            col = COLOR_JUG[j.i]
            if self.ver_malla:
                dibujar_malla(img, cara, col)
            (bx, by), br = j.boca
            if j.aturdido > 0:
                for k in range(3):
                    a = ahora * 6 + k * 2.1
                    fr = cara.pt(FRENTE)
                    cv2.circle(img, (int(fr[0] + 0.8 * cara.dist_ojos * math.cos(a)),
                                     int(fr[1] - 20 + 12 * math.sin(a))), 7, (0, 230, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (int(bx), int(by)), int(br), (80, 255, 80) if j.abierta else col,
                       3 if j.abierta else 1, cv2.LINE_AA)
            x0, y0, x1, y1 = cara.caja
            texto(img, f"J{j.i + 1}", (x0, y1 + 26), 0.7, col)
            if j.puntos >= PUNTOS_CORONA:
                dibujar_corona(img, cara)
        self.part.actualizar_y_dibujar(img, dt)
        for (x, y, s, c, tf) in self.textos:
            sub = 1 - (tf - ahora)
            texto(img, s, (x - 20, y - 60 * sub), 0.9, c, 2)
        self.textos = [t for t in self.textos if t[4] > ahora]
        if self.flash > 0:
            mezclar(img, np.full_like(img, (0, 0, 255)), min(self.flash, 0.5))
            self.flash -= dt * 1.5

        # ---------- marcador
        for j in self.jugadores:
            if j.i == 1 and len(activos) < 2 and j.puntos == 0:
                continue
            x = 14 if j.i == 0 else w - 230
            texto(img, f"J{j.i + 1}: {j.puntos:3d}", (x, 36), 1.0, COLOR_JUG[j.i], 2)
            if ahora < j.recarga_hasta:
                carga = 1 - (j.recarga_hasta - ahora) / (T_LENTA + RECARGA_LENTA)
                cv2.rectangle(img, (x, 46), (x + int(150 * carga), 52), (255, 255, 0), -1)
        if self.estado == "jugando":
            texto_centrado(img, f"{max(restante, 0):4.1f} s", 36, 1.0)
        elif self.estado == "espera":
            mezclar(img, np.zeros_like(img), 0.35)
            texto_centrado(img, "TRAGALDABAS", h // 2 - 60, 2.0, (0, 215, 255), 4)
            texto_centrado(img, "Abre la boca para comer, cierrala ante las bombas", h // 2, 0.75)
            texto_centrado(img, "Levanta las cejas: camara lenta", h // 2 + 35, 0.75)
            texto_centrado(img, "Pulsa ESPACIO para empezar", h // 2 + 85, 0.9, (80, 255, 80))
        else:
            mezclar(img, np.zeros_like(img), 0.45)
            texto_centrado(img, "FIN DE LA PARTIDA", h // 2 - 50, 1.6, (0, 215, 255), 4)
            pts = [j.puntos for j in self.jugadores]
            if len(activos) >= 2 or pts[1] != 0:
                ganador = "EMPATE" if pts[0] == pts[1] else f"GANA J{int(np.argmax(pts)) + 1}"
                texto_centrado(img, f"J1 {pts[0]}  -  J2 {pts[1]}   {ganador}", h // 2 + 10, 1.0)
            else:
                texto_centrado(img, f"{pts[0]} puntos", h // 2 + 10, 1.2)
            texto_centrado(img, "ESPACIO para jugar otra vez", h // 2 + 60, 0.8, (80, 255, 80))
        if not activos and self.estado == "jugando":
            texto_centrado(img, "Ponte delante de la camara", h // 2, 0.9)
        return img

    def comer(self, j, o, ahora):
        pts = ALIMENTOS[o["tipo"]][0]
        j.puntos = max(0, j.puntos + pts)
        if o["tipo"] == "bomba":
            j.aturdido = 1.0
            self.flash = 0.6
            for _ in range(70):
                a, v = random.uniform(0, 2 * math.pi), random.uniform(100, 450)
                self.part.emitir(o["x"], o["y"], v * math.cos(a), v * math.sin(a),
                                 random.choice([(0, 140, 255), (0, 60, 230), (60, 60, 60)]),
                                 vida=0.8, radio=7, gravedad=200, tipo="humo")
            self.textos.append((o["x"], o["y"], f"{pts}", (60, 60, 255), ahora + 1.0))
        else:
            j.comidos += 1
            col = {"manzana": (40, 40, 220), "donut": (190, 120, 255), "estrella": (0, 215, 255)}[o["tipo"]]
            for _ in range(25):
                self.part.emitir(o["x"], o["y"], random.uniform(-200, 200), random.uniform(-300, -50),
                                 col, vida=0.7, radio=4)
            self.textos.append((o["x"], o["y"], f"+{pts}", (80, 255, 80), ahora + 1.0))


if __name__ == "__main__":
    args = argumentos("Tragaldabas: juego controlado con la cara")
    juego = Juego()
    if not args.fuente.isdigit():   # con un vídeo grabado la partida empieza sola
        juego.teclado(ord(" "))
    bucle_video(args, juego.procesar, "Tragaldabas", juego.teclado)
