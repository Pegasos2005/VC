# Práctica 5: Detección y caracterización de caras

Dos prototipos que **reaccionan a la información extraída de la cara** en tiempo real con la webcam:

| Prototipo | Qué usa de la cara | Reacción |
|---|---|---|
| **1. Espejo emocional** ([`espejo_emocional.py`](espejo_emocional.py)) | Detección + landmarks (MediaPipe) y **emoción estimada con un modelo entrenado por nosotros** | Efectos visuales anclados a la cara según la emoción y un minijuego de imitar emociones |
| **2. Tragaldabas** ([`tragaldabas.py`](tragaldabas.py)) | Landmarks de boca, ojos y frente y *blendshapes* (MediaPipe) | Juego de 1 o 2 jugadores que se controla solo con la cara |

![Demo](resultados/demo.gif)
<!-- TODO: grabar la demo (ver sección "Grabar la demo") -->

## Contenido de la carpeta

| Ruta | Descripción |
|---|---|
| `VC_P5_entrenamiento.ipynb` | Dataset, entrenamiento y comparativa de los modelos de emociones (clásicos, CNN y DeepFace) |
| `espejo_emocional.py` | Prototipo 1 |
| `tragaldabas.py` | Prototipo 2 |
| `comun.py` | Detector MediaPipe, alineado de cara, partículas y bucle de vídeo compartidos |
| `modelo_emociones.py` | Arquitectura de la CNN, descriptores HOG+LBP y clasificadores para inferencia |
| `crear_gif.py` | Monta el GIF de la entrega a partir de los vídeos grabados |
| `modelos/` | `emociones_cnn.pt` (CNN), `emociones_svm.joblib` (SVM), `face_landmarker.task` (MediaPipe), historial y predicciones de DeepFace |
| `resultados/` | Figuras del cuaderno y tabla `comparativa_modelos.csv` |

## Instalación y ejecución

```
conda activate helen          # Python 3.11
pip install mediapipe torch torchvision scikit-learn scikit-image opencv-contrib-python deepface tf-keras kagglehub imageio
```

```
python espejo_emocional.py                       # webcam 0
python tragaldabas.py --fuente 1                 # otra cámara
python espejo_emocional.py --fuente video.mp4    # vídeo grabado
```

| Prototipo | Teclas |
|---|---|
| Espejo emocional | `r` reto · `m` cambia CNN / SVM · `l` landmarks · `e` efectos · `q` salir |
| Tragaldabas | `espacio` empezar · `l` landmarks · `q` salir |

El modelo de MediaPipe se descarga solo la primera vez. El dataset FER2013 lo descarga el cuaderno con `kagglehub`.

## Escenarios de aplicación

1. **Espejo emocional: instalación interactiva y entrenamiento de la expresión facial.**
   Un espejo en un museo, una feria o la entrada de un evento que devuelve a cada visitante su emoción convertida en efectos.
   El modo *reto* (imitar la emoción que se pide) también serviría para practicar la expresión facial de forma lúdica,
   por ejemplo en talleres de habilidades sociales, o para que un ponente vea qué cara pone mientras ensaya.
2. **Tragaldabas: juego sin manos y ejercicios faciales.**
   Se controla solo con la boca, las cejas y la posición de la cabeza, así que lo puede jugar alguien que no pueda usar las manos.
   Los gestos que pide (abrir y cerrar la boca a tiempo, levantar las cejas) son los mismos que se repiten en los ejercicios
   de rehabilitación facial, que así se convierten en un juego con puntuación.

## Prototipo 1: Espejo emocional

**Cadena de procesado por fotograma**

1. **Detección y landmarks**: MediaPipe Face Landmarker (478 puntos, hasta 3 caras, modo vídeo con seguimiento).
2. **Alineado**: con el centro de los ojos (landmarks 33/133 y 362/263) se calcula el ángulo de inclinación y se aplica
   **una sola transformación afín** (rotación, escala y recorte) que deja los ojos horizontales y la cara en un cuadrado de 48×48 en gris,
   igual que las imágenes de FER2013. La miniatura de abajo a la izquierda muestra lo que ve el clasificador.
3. **Clasificación**: CNN propia con TTA de espejo. La tecla `m` cambia al modelo clásico HOG+LBP+SVM para compararlos en directo.
4. **Suavizado temporal**: cada cara se asocia con la del fotograma anterior por cercanía y sus probabilidades se suavizan con una
   media exponencial, para que la emoción no parpadee de un fotograma a otro.
5. **Reacción** a la emoción dominante de la cara principal. La intensidad del efecto es proporcional a la confianza:

| Emoción | Efecto (anclado a landmarks) |
|---|---|
| ALEGRÍA | Confeti saliendo de las comisuras de la boca y tono cálido |
| TRISTEZA | Nube con lluvia sobre la cabeza (sigue la inclinación) e imagen desaturada azulada |
| ENFADO | Vapor saliendo de las sienes, tono rojo y temblor |
| SORPRESA | Signos de exclamación sobre la frente y pulso de zoom |
| MIEDO | Viñeta oscura que parpadea |
| ASCO | Tono verdoso y burbujas saliendo de la boca |

**Modo reto**: 5 rondas de 6 s. Cada ronda pide una emoción, y para que cuente hay que mantenerla 0,6 s.

## Prototipo 2: Tragaldabas

- Cae comida desde arriba: manzana (+1), dónut (+2), estrella (+5) y bomba (−3, que además aturde 1 s).
- La **boca** es el cazo. Su posición sale de los landmarks 13/14 (labios) y su tamaño de las comisuras 61/291.
  Solo se come con la boca abierta: la apertura (distancia entre labios / anchura de la boca) debe superar 0,35,
  reforzada con el *blendshape* `jawOpen`. Para esquivar las bombas hay que cerrarla.
- Al **levantar las cejas** (*blendshape* `browInnerUp` > 0,6) se activa la cámara lenta durante 3 s, con 10 s de recarga.
- Con 15 puntos aparece una **corona** que se coloca sobre la frente y gira con la inclinación de la cabeza.
- Con dos caras en imagen, la de la izquierda es J1 y la de la derecha J2. La partida dura 45 s y la dificultad va subiendo.

## Modelo biométrico: clasificador de emociones

Todo el proceso está en [`VC_P5_entrenamiento.ipynb`](VC_P5_entrenamiento.ipynb).

### Dataset

**FER2013**: 35 887 caras *in the wild* de 48×48 en gris, en 7 clases.
Se eligió porque es público, tiene variedad de personas, poses e iluminación, y su formato (cara recortada y centrada) coincide con el recorte
que se obtiene a partir de los landmarks. Se descartaron CK+/JAFFE (pocas imágenes y posadas) y AffectNet/RAF-DB (requieren licencia o solicitud).
Problemas conocidos: está muy **desbalanceado** (asco ≈ 1,5 %) y sus **etiquetas son ruidosas** (la precisión humana ronda el 65 %).

Partición: el *train* oficial se divide en 90 % entrenamiento y 10 % validación (estratificado); el *test* oficial (7 178) solo se usa al final.

![Distribución](resultados/fer_distribucion.png)

### Modelos

| Modelo | Descripción |
|---|---|
| Autocaras + KNN | PCA (95 % de varianza) sobre píxeles, con blanqueo, y KNN (k elegido en validación) |
| HOG + LBP + SVM | HOG (celdas 6×6) + histogramas LBP uniformes en rejilla 6×6 → estandarizado → PCA 95 % → SVM RBF con pesos de clase |
| **CNN propia** | 4 bloques conv ×2 (32-64-128-256) con BN y dropout + FC 256 (≈ 1,77 M parámetros). Aumento de datos, pesos de clase, *label smoothing*, AdamW + OneCycle, 40 épocas |
| DeepFace.analyze | Modelo de emociones de DeepFace (también entrenado con FER2013), como referencia externa |

### Resultados (test, 7 178 imágenes)

| Modelo | Accuracy | F1 macro | Entrenamiento | Inferencia (CPU) | Tamaño |
|---|---|---|---|---|---|
| Autocaras + KNN (k=1) | 0.327 | 0.355 | 5 s | 5.8 ms/cara | 29 MB |
| HOG+LBP + SVM | 0.570 | 0.557 | 16 min | 15.7 ms/cara | 71 MB |
| **CNN propia** | **0.687** | **0.663** | 75 min | 6.4 ms/cara | 7 MB |
| DeepFace.analyze | 0.564 | 0.547 | — | 9.7 ms/cara | 6 MB |

CPU: AMD Ryzen 7 5700G. Los tiempos de inferencia son con lote de 1, como en el prototipo.

![Curvas](resultados/cnn_curvas.png)
![Matrices de confusión](resultados/matrices_confusion.png)
![F1 por clase](resultados/f1_por_clase.png)

**Conclusiones**

- **Autocaras + KNN no sirve para emociones.** El PCA sobre píxeles recoge sobre todo identidad, pose e iluminación, no la expresión,
  que es local (boca y cejas). Funcionaba para el género del ejemplo de la práctica, pero aquí apenas supera el azar.
- **HOG + LBP + SVM** casi duplica al KNN gracias a los descriptores locales, pero es el modelo más pesado: 23 952 vectores soporte,
  porque las clases se solapan mucho. Es también el más lento en inferencia.
- **La CNN propia es la mejor en todo:** +12 puntos sobre la SVM, 10 veces más pequeña y 2,5 veces más rápida.
  El precio es el entrenamiento (más de 1 h en CPU) y más decisiones de diseño.
  Su 68,7 % está al nivel de la precisión humana en FER2013 (≈65 %).
- **Supera a `DeepFace.analyze` en 12 puntos** con un tamaño y una velocidad similares. Ambas son CNN entrenadas con FER2013;
  la diferencia viene del aumento de datos, los pesos de clase, el *label smoothing*, BatchNorm y el TTA.
- **Por clase:** *alegría* (F1 0,88) y *sorpresa* (0,79) son fáciles, mientras que *miedo* (0,50) y *tristeza* (0,56) se confunden entre sí y con *neutral*.
  *Asco*, con solo 436 imágenes, llega a 0,64 gracias a los pesos de clase.
- En el prototipo cambia el dominio (webcam, recorte con MediaPipe). Por eso se suavizan las probabilidades en el tiempo
  y los efectos solo se disparan con confianza suficiente.

La discusión completa está al final del cuaderno.

## Grabar la demo

```
python espejo_emocional.py --grabar espejo.mp4
python tragaldabas.py --grabar tragaldabas.mp4
python crear_gif.py resultados/demo.gif espejo.mp4:3-15 tragaldabas.mp4:5-20
```

`crear_gif.py` recorta los tramos indicados (en segundos), reduce el vídeo a 480 px y 10 fps y limita el GIF a 30 s.

## Referencias

- Goodfellow, I. et al. *Challenges in Representation Learning: A report on three machine learning contests* (FER2013), ICONIP 2013.
- MediaPipe Face Landmarker: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker
- Serengil, S. *DeepFace*: https://github.com/serengil/deepface
