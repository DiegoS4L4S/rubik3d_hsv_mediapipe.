# Rubik 3D — Deteccion HSV + Gestos MediaPipe + Teclado

Aplicacion de escritorio en Python que captura las caras de un cubo Rubik con la camara web, detecta los colores de cada sticker mediante segmentacion HSV y muestra el estado del cubo en un modelo 3D interactivo. Permite rotar las caras con gestos de mano (MediaPipe) o con el teclado.

---

## Caracteristicas principales

- Deteccion de stickers por vision por computadora — Canny + contornos cuadrilateros + clasificacion HSV
- Muestreo estadistico por cara — acumula 20 muestras por celda y elige el color por voto mayoritario
- Modelo 3D en tiempo real — visualizacion con Matplotlib 3D (Poly3DCollection)
- Gestos de mano con MediaPipe — giro de muneca para rotar Frente/Izquierda; ambas manos arriba/abajo para Arriba/Abajo
- Control por teclado — notacion estandar Rubik (U/D/F/B/L/R, Shift = horario, minuscula = antihorario, Z = deshacer)
- Subproceso aislado para MediaPipe — corre en un proceso separado con multiprocessing para no bloquear la UI de PyQt6

---

## Estructura del proyecto

```
rubik3d_hsv_mediapipe.py   # Aplicacion principal
hand_landmarker.task        # Modelo MediaPipe (descargar por separado)
```

---

## Requisitos

Python 3.10+ recomendado.

```bash
pip install opencv-python PyQt6 matplotlib mediapipe numpy
```

El modelo `hand_landmarker.task` de MediaPipe debe descargarse desde [Google MediaPipe Models](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker) y colocarse en el mismo directorio que el script.

---

## Uso

```bash
python rubik3d_hsv_mediapipe.py
```

### Flujo basico

1. Apunta el cubo a la camara — la app detecta automaticamente la cara visible.
2. Selecciona la cara correspondiente (Frente, Arriba, Abajo, etc.) con los radio buttons.
3. Pulsa INICIAR CAPTURA CONTINUA y gira ligeramente el cubo para variar los angulos de iluminacion.
4. Cuando la barra de progreso llegue al 100%, detente la captura.
5. Repite para las 6 caras.
6. Pulsa APLICAR COLORES CAPTURADOS — el modelo 3D se actualiza.

### Rotaciones manuales

| Tecla (mayuscula) | Movimiento horario | Tecla (minuscula) | Movimiento antihorario |
|---|---|---|---|
| U | Arriba | u | Arriba inverso |
| D | Abajo | d | Abajo inverso |
| F | Frente | f | Frente inverso |
| B | Atras | b | Atras inverso |
| L | Izquierda | l | Izquierda inverso |
| R | Derecha | r | Derecha inverso |
| Z / z | Deshacer ultimo movimiento | | |

### Gestos MediaPipe

Activarlos con el checkbox "Activar gestos de mano".

| Gesto | Accion |
|---|---|
| Giro de muneca derecha (hacia afuera/adentro) | Frente horario / antihorario |
| Giro de muneca izquierda | Izquierda horario / antihorario |
| Ambas manos juntas hacia arriba | Arriba horario |
| Ambas manos juntas hacia abajo | Abajo horario |

---

## Detalles tecnicos

### Deteccion de stickers

1. Blur gaussiano -> Canny -> dilatacion -> findContours
2. Filtra cuadrilateros con relacion de aspecto 0.6 a 1.4
3. Umbral de area dinamico (percentil 15 de candidatos) para adaptarse a distintas distancias
4. Clustering BFS transitivo para encontrar el grupo de 9 stickers mas grande

### Clasificacion de color HSV

Mapea los valores H/S/V a 6 colores estandar del cubo: red, orange, yellow, green, blue, white.

### Arquitectura de procesos

```
Proceso principal (PyQt6)
  |-- QTimer (30 ms) -> captura de camara + deteccion HSV
  +-- GestureDetector
        +-- multiprocessing.Process -> MediaPipe HandLandmarker
              |-- frame_queue   (entrada de frames)
              |-- result_queue  (gestos detectados)
              +-- debug_queue   (landmarks para visualizar)
```

---

## Dependencias

| Paquete | Uso |
|---|---|
| opencv-python | Captura de camara, procesamiento de imagen, deteccion de contornos |
| PyQt6 | Interfaz grafica |
| matplotlib | Modelo 3D del cubo |
| mediapipe | Deteccion de landmarks de mano |
| numpy | Operaciones matriciales |

---

## Autores

Proyecto academico — Equipo 06, Grupo 9-1
Universidad Politecnica de Victoria — ITI
Semestre may-ago 2026

---

## Licencia

Uso academico. Sin licencia de distribucion comercial.
