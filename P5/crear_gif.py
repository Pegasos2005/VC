"""Monta el GIF de la entrega (máx. 30 s) a partir de tramos de los vídeos grabados
con --grabar en los prototipos.

Uso:
    python crear_gif.py resultados/demo.gif espejo.mp4:3-15 tragaldabas.mp4:5-20

Cada tramo es  video.mp4:inicio-fin  en segundos. Se reescala a 480 px de ancho y 10 fps
para que el GIF no pese demasiado.
"""
import sys

import cv2
import imageio.v2 as imageio

ANCHO, FPS, MAX_S = 480, 10, 30


def tramos(args):
    for a in args:
        ruta, rango = a.rsplit(":", 1)
        ini, fin = (float(v) for v in rango.split("-"))
        yield ruta, ini, fin


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    salida, fotogramas, alto = sys.argv[1], [], None
    for ruta, ini, fin in tramos(sys.argv[2:]):
        cap = cv2.VideoCapture(ruta)
        fps = cap.get(cv2.CAP_PROP_FPS) or 20
        paso = fps / FPS
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(ini * fps))
        i, siguiente = int(ini * fps), int(ini * fps)
        while i <= fin * fps:
            ok, f = cap.read()
            if not ok:
                break
            if i >= siguiente:
                if alto is None:
                    alto = int(f.shape[0] * ANCHO / f.shape[1])
                f = cv2.resize(f, (ANCHO, alto), interpolation=cv2.INTER_AREA)
                fotogramas.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
                siguiente += paso
            i += 1
        cap.release()
    fotogramas = fotogramas[:MAX_S * FPS]
    imageio.mimsave(salida, fotogramas, duration=1000 / FPS, loop=0)
    print(f"{salida}: {len(fotogramas)} fotogramas ({len(fotogramas) / FPS:.1f} s)")


if __name__ == "__main__":
    main()
