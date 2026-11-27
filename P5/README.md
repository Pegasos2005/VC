# Práctica de Detección y caracterización de caras

## Autores:

#### Grupo G43
Cristian Tomás Vega Appelqvist [[GitHub](https://github.com/Pegasos2005)]  
Helena González Báez [[GitHub](https://github.com/heleengb)]

Dos prototipos que reaccionan en tiempo real a lo que se saca de la cara con la webcam. El primero, el **espejo emocional**, estima la emoción con un modelo entrenado por nosotros y le pone efectos a la cara según lo que detecta. El segundo, el **Tragaldabas**, es un juego que se controla solo con la boca y las cejas.

![Fragmento de los dos prototipos](./resultados/demo.gif)

## Contenido

| Archivo | Descripción |
|---|---|
| `VC_P5_entrenamiento.ipynb` | Notebook del modelo de emociones: dataset, entrenamiento y comparativa de los modelos (clásicos, CNN y DeepFace) |
| `espejo_emocional.py` | Prototipo 1: espejo emocional |
| `tragaldabas.py` | Prototipo 2: Tragaldabas |
| `comun.py` | Código que usan los dos prototipos: detector de MediaPipe, alineado de la cara, partículas y bucle de vídeo |
| `modelo_emociones.py` | Arquitectura de la CNN, descriptores HOG+LBP y clasificadores para usarlos en los prototipos |
| `modelos/` | `emociones_cnn.pt` (CNN), `emociones_svm.joblib` (SVM), `face_landmarker.task` (MediaPipe), historial de entrenamiento y predicciones de DeepFace |
| `resultados/` | Figuras del notebook, tabla `comparativa_modelos.csv` y el GIF de este README |

## Requisitos

```
conda create -n VC_P5 python=3.11
conda activate VC_P5
pip install mediapipe torch torchvision scikit-learn scikit-image opencv-contrib-python
pip install deepface tf-keras kagglehub    # solo para el notebook
```

El modelo de MediaPipe se descarga solo la primera vez y el dataset FER2013 lo descarga el notebook con `kagglehub`. Todo se ha ejecutado en CPU.

```
python espejo_emocional.py                       # webcam 0
python tragaldabas.py --fuente 1                 # otra cámara
python espejo_emocional.py --fuente video.mp4    # vídeo grabado
python tragaldabas.py --grabar partida.mp4       # guarda lo que sale en pantalla
```

Para parar y que se guarde bien el vídeo hay que salir con `q` o `ESC`. Con la webcam el vídeo se graba a 20 fps y a velocidad real aunque el procesado vaya más lento (cada fotograma se repite las veces que haga falta). El GIF de arriba se montó luego con `ffmpeg`.

---

## Escenarios de aplicación

1. **Espejo emocional: instalación interactiva y práctica de expresiones.** Un espejo en un museo, una feria o la entrada de un evento que le devuelve a cada visitante su emoción convertida en efectos. El modo reto (imitar la emoción que te pide) también serviría para practicar expresiones jugando, por ejemplo en talleres de habilidades sociales, o para que alguien que ensaya una charla vea qué cara pone.
2. **Tragaldabas: juego sin manos y ejercicios faciales.** Como se controla solo con la boca, las cejas y la posición de la cabeza, lo puede jugar alguien que no pueda usar las manos. Además, abrir y cerrar la boca a tiempo y levantar las cejas son los mismos gestos que se repiten en los ejercicios de rehabilitación facial, así que se convierten en un juego con puntuación.

---

## Tarea 1: Modelo de emociones

Todo el proceso está en [`VC_P5_entrenamiento.ipynb`](./VC_P5_entrenamiento.ipynb).

### Dataset
Usamos **FER2013**: 35 887 caras *in the wild* de 48×48 en gris, con 7 clases (enfado, asco, miedo, alegría, neutral, tristeza y sorpresa). Lo elegimos porque es público, tiene mucha variedad de personas, poses e iluminación, y sus imágenes (la cara recortada y centrada) se parecen a los recortes que sacamos con los landmarks. Descartamos CK+ y JAFFE porque tienen pocas imágenes y las caras son posadas, y AffectNet y RAF-DB porque hay que pedir acceso o licencia.

Tiene dos problemas conocidos: está muy **desbalanceado** (asco es solo el ~1.5 %) y sus **etiquetas tienen bastante ruido** (las personas aciertan alrededor de un 65 %).

El *train* oficial lo dividimos en 90 % para entrenar y 10 % para validación (estratificado), y el *test* oficial (7178 imágenes) solo se usa al final.

![Distribución de clases](./resultados/fer_distribucion.png)

### Modelos

| Modelo | Descripción |
| :--- | :--- |
| Autocaras + KNN | PCA (95 % de varianza) sobre los píxeles, con blanqueo, y KNN (la k se elige en validación) |
| HOG + LBP + SVM | HOG (celdas de 6×6) + histogramas LBP uniformes en una rejilla de 6×6 → estandarizado → PCA 95 % → SVM RBF con pesos de clase |
| **CNN propia** | 4 bloques de 2 convoluciones (32-64-128-256) con BatchNorm y dropout + capa densa de 256 (~1.77 M parámetros). Aumento de datos, pesos de clase, *label smoothing*, AdamW + OneCycle, 40 épocas |
| DeepFace.analyze | El modelo de emociones de DeepFace (también entrenado con FER2013), como referencia externa |

### Resultados
Sobre el test oficial (7178 imágenes):

| Modelo | Accuracy | F1 macro | Entrenamiento | Inferencia (CPU) | Tamaño |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Autocaras + KNN (k=1) | 0.327 | 0.355 | 5 s | 5.8 ms/cara | 29 MB |
| HOG+LBP + SVM | 0.570 | 0.557 | 16 min | 15.7 ms/cara | 71 MB |
| **CNN propia** | **0.687** | **0.663** | 75 min | 6.4 ms/cara | 7 MB |
| DeepFace.analyze | 0.564 | 0.547 | — | 9.7 ms/cara | 6 MB |

Tiempos en CPU (AMD Ryzen 7 5700G) y con lotes de 1 imagen, como en el prototipo.

![Curvas de entrenamiento de la CNN](./resultados/cnn_curvas.png)

![Matrices de confusión](./resultados/matrices_confusion.png)

![F1 por clase](./resultados/f1_por_clase.png)

### ¿Qué tal ha ido?
- **Autocaras + KNN no sirve para emociones.** El PCA sobre los píxeles se queda sobre todo con la identidad, la pose y la luz, no con la expresión, que está en zonas pequeñas (boca y cejas). Para el género del ejemplo de la práctica funcionaba, pero aquí apenas mejora el azar.
- **HOG + LBP + SVM** casi dobla al KNN gracias a los descriptores locales, pero es el modelo más pesado: se queda con 23 952 vectores soporte, porque las clases se solapan mucho. También es el más lento.
- **La CNN es la mejor en todo:** 12 puntos más que la SVM, 10 veces más pequeña y 2.5 veces más rápida. El precio es el entrenamiento (más de una hora en CPU) y que hay que tomar muchas más decisiones de diseño. Su 68.7 % está al nivel de lo que aciertan las personas con FER2013 (~65 %).
- **Le saca 12 puntos a `DeepFace.analyze`** con un tamaño y una velocidad parecidos. Las dos son CNN entrenadas con FER2013, así que la diferencia viene del aumento de datos, los pesos de clase, el *label smoothing*, BatchNorm y el TTA de espejo.
- **Por clases:** *alegría* (F1 0.88) y *sorpresa* (0.79) son fáciles, mientras que *miedo* (0.50) y *tristeza* (0.56) se confunden entre ellas y con *neutral*. *Asco*, con solo 436 imágenes, llega a 0.64 gracias a los pesos de clase.
- En el prototipo cambian las imágenes (webcam y recorte con MediaPipe en vez de FER2013). Por eso se suavizan las probabilidades en el tiempo y los efectos solo salen cuando hay confianza suficiente.

La discusión completa está al final del notebook.

---

## Tarea 2: Prototipo 1, espejo emocional (`espejo_emocional.py`)

### Método
En cada fotograma:

1. **Detección y landmarks**: MediaPipe Face Landmarker (478 puntos, hasta 3 caras, en modo vídeo con seguimiento).
2. **Alineado**: con el centro de los ojos (landmarks 33/133 y 362/263) se calcula cuánto está inclinada la cara y se aplica **una sola transformación afín** (rotación, escala y recorte) que deja los ojos horizontales y la cara en un cuadrado de 48×48 en gris, igual que las imágenes de FER2013. La miniatura de abajo a la izquierda es lo que ve el clasificador.
3. **Clasificación**: la CNN, con TTA de espejo. Con la `m` se cambia a HOG+LBP+SVM para comparar los dos en directo.
4. **Suavizado**: cada cara se empareja con la más cercana del fotograma anterior y sus probabilidades se suavizan con una media exponencial, para que la emoción no vaya cambiando de un fotograma a otro.
5. **Reacción** a la emoción dominante de la cara principal. Cuanta más confianza, más fuerte es el efecto:

| Emoción | Efecto (pegado a los landmarks) |
| :--- | :--- |
| ALEGRÍA | Confeti saliendo de las comisuras de la boca y tono cálido |
| TRISTEZA | Nube con lluvia sobre la cabeza (gira con la inclinación) e imagen azulada y desaturada |
| ENFADO | Vapor saliendo de las sienes, tono rojo y temblor |
| SORPRESA | Signos de exclamación sobre la frente y la imagen hace zoom |
| MIEDO | Los bordes se oscurecen y parpadean |
| ASCO | Tono verdoso y burbujas saliendo de la boca |

**Modo reto**: 5 rondas de 6 s. En cada una te pide una emoción, y para que cuente hay que mantenerla 0.6 s.

| Tecla | Acción |
|---|---|
| `r` | Modo reto |
| `m` | Cambia entre CNN y SVM |
| `l` | Ver / ocultar los landmarks |
| `e` | Activar / desactivar los efectos |
| `q` / `ESC` | Salir |

### Problemas observados
- **Miedo y asco cuestan mucho de sacar.** Son las clases que peor reconoce el modelo y hay que exagerar bastante el gesto (para el asco, arrugar la nariz y subir el labio de arriba; para el miedo, ojos muy abiertos y la boca estirada hacia los lados). Por eso el modo reto solo pide alegría, sorpresa, enfado, tristeza y neutral.
- Con la webcam la cara de neutral sale bastante a menudo aunque estés poniendo otra expresión suave: el modelo se entrenó con caras de FER2013 y las de la webcam son distintas (otra luz, otra cámara).
- En nuestro portátil todo junto va a unos 5 fps, así que se nota algo de retraso.

---

## Tarea 3: Prototipo 2, Tragaldabas (`tragaldabas.py`)

### Método
- Cae comida desde arriba: manzana (+1), dónut (+2), estrella (+5) y bomba (−3, que además te deja aturdido 1 s).
- La **boca** es el cazo. Su posición sale de los landmarks 13/14 (labios) y su tamaño, de las comisuras 61/291. Solo se come con la boca abierta: la apertura (distancia entre labios / anchura de la boca) tiene que pasar de 0.35, y además se tiene en cuenta el *blendshape* `jawOpen`. Para esquivar las bombas hay que cerrarla.
- Al **levantar las cejas** (*blendshape* `browInnerUp` > 0.6) se activa la cámara lenta durante 3 s, con 10 s de recarga.
- Con 15 puntos aparece una **corona** que se pone sobre la frente y gira con la inclinación de la cabeza.
- Con dos caras en imagen, la de la izquierda es J1 y la de la derecha J2. La partida dura 45 s y cada vez cae comida más rápido.

| Tecla | Acción |
|---|---|
| `espacio` | Empezar / volver a jugar |
| `l` | Ver / ocultar los landmarks |
| `q` / `ESC` | Salir |

### Problemas observados
- Si te mueves rápido la imagen sale movida y MediaPipe puede perder la boca durante algún fotograma.
- Con dos jugadores, si se cruzan se intercambian J1 y J2, porque se asignan solo por la posición en la imagen.

---

## Referencias

- Goodfellow, I. et al. *Challenges in Representation Learning: A report on three machine learning contests* (FER2013), ICONIP 2013.
- MediaPipe Face Landmarker: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker
- Serengil, S. *DeepFace*: https://github.com/serengil/deepface
