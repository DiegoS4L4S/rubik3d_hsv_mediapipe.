import sys
import os
import cv2
import math
import numpy as np
import multiprocessing
from collections import defaultdict, deque

from PyQt6.QtCore    import QTimer, Qt, pyqtSignal, QObject
from PyQt6.QtGui     import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QVBoxLayout,
    QGridLayout, QRadioButton, QButtonGroup, QMessageBox,
    QTextEdit, QHBoxLayout, QProgressBar, QCheckBox, QFrame
)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


#══════════════════════════════════════════════════════════════════════════════
#PROCESO MediaPipe aislado del proceso principal
#══════════════════════════════════════════════════════════════════════════════

def _gesture_process(result_queue, frame_queue, debug_queue, stop_event, model_path):
    import math   as _math
    import cv2    as _cv2
    import mediapipe as _mp
    import queue  as _queue
    from mediapipe.tasks.python        import BaseOptions          as _BO
    from mediapipe.tasks.python.vision import HandLandmarker       as _HL
    from mediapipe.tasks.python.vision import HandLandmarkerOptions as _HLO

    ANGULO_UMBRAL = 25
    ENFRIAMIENTO_CUADROS = 20
    contador_enfriamiento = 0
    angulo_previo = {}
    centro_y_previo = {}

    def angle_wrist_mid(landmarks, ancho, alto):
        dx = (landmarks[9].x - landmarks[0].x) * ancho
        dy = (landmarks[9].y - landmarks[0].y) * alto
        return _math.degrees(_math.atan2(-dy, dx))

    def diferencia_angulo_corta(ang1, ang2):
        return (ang1 - ang2 + 180) % 360 - 180

    try:
        opciones = _HLO(base_options=_BO(model_asset_path=model_path), num_hands=2)
        landmarker = _HL.create_from_options(opciones)
    except Exception as e:
        print(f"[GestureProcess] Error cargando modelo MediaPipe: {e}")
        return

    while not stop_event.is_set():
        try:
            cuadro = frame_queue.get(timeout=0.1)
        except _queue.Empty:
            continue

        alto, ancho, _ = cuadro.shape
        rgb = _cv2.cvtColor(cuadro, _cv2.COLOR_BGR2RGB)
        imagen_mp = _mp.Image(image_format=_mp.ImageFormat.SRGB, data=rgb)
        resultado = landmarker.detect(imagen_mp)

        #Enviar landmarks para dibujar esqueleto en la UI
        if resultado.hand_landmarks:
            lista_manos = [hh.category_name for hand in resultado.handedness for hh in hand]
            info_debug = []
            for puntos_mano, nombre_mano in zip(resultado.hand_landmarks, lista_manos):
                etiqueta = "Izquierda" if nombre_mano == "Right" else "Derecha"
                pts = [(int(punto.x * ancho), int(punto.y * alto)) for punto in puntos_mano]
                info_debug.append((etiqueta, pts))
            try:
                if not debug_queue.full():
                    debug_queue.put_nowait(info_debug)
            except Exception:
                pass
        else:
            angulo_previo.clear()
            centro_y_previo.clear()
            try:
                if not debug_queue.full():
                    debug_queue.put_nowait([])
            except Exception:
                pass
            continue

        lista_puntos = resultado.hand_landmarks
        lista_manos = [hh.category_name for hand in resultado.handedness for hh in hand]

        #Gestion de enfriamiento
        if contador_enfriamiento > 0:
            contador_enfriamiento -= 1
            if len(lista_puntos) == 2:
                centro_y_previo['global'] = (
                    sum(sum(punto.y for punto in mano) / len(mano) for mano in lista_puntos) / 2.0
                )
            for puntos_mano, nombre_mano in zip(lista_puntos, lista_manos):
                etiqueta = "Izquierda" if nombre_mano == "Right" else "Derecha"
                angulo_previo[etiqueta] = angle_wrist_mid(puntos_mano, ancho, alto)
            continue

        #Gesto Arriba / Abajo con AMBAS manos
        if len(lista_puntos) == 2:
            y_actual = sum(sum(punto.y for punto in mano) / len(mano) for mano in lista_puntos) / 2.0
            y_previa = centro_y_previo.get('global')
            if y_previa is not None:
                dy = y_actual - y_previa
                if dy > 0.025:
                    try: result_queue.put_nowait(("Abajo",  False))
                    except Exception: pass
                    contador_enfriamiento = ENFRIAMIENTO_CUADROS
                    angulo_previo.clear()
                    centro_y_previo.clear()
                    continue
                elif dy < -0.025:
                    try: result_queue.put_nowait(("Arriba", False))
                    except Exception: pass
                    contador_enfriamiento = ENFRIAMIENTO_CUADROS
                    angulo_previo.clear()
                    centro_y_previo.clear()
                    continue
            centro_y_previo['global'] = y_actual
        else:
            centro_y_previo.pop('global', None)

        #Giro de muneca -> Frente / Izquierda
        for puntos_mano, nombre_mano in zip(lista_puntos, lista_manos):
            etiqueta = "Izquierda" if nombre_mano == "Right" else "Derecha"
            angulo_actual = angle_wrist_mid(puntos_mano, ancho, alto)
            previo = angulo_previo.get(etiqueta)
            if previo is not None:
                delta = diferencia_angulo_corta(angulo_actual, previo)
                if abs(delta) > ANGULO_UMBRAL:
                    inverso = delta < 0
                    cara = "Frente" if etiqueta == "Derecha" else "Izquierda"
                    try: result_queue.put_nowait((cara, inverso))
                    except Exception: pass
                    contador_enfriamiento = ENFRIAMIENTO_CUADROS
                    angulo_previo.clear()
                    break
            angulo_previo[etiqueta] = angulo_actual


#══════════════════════════════════════════════════════════════════════════════
#CONTROLADOR DEL SUBPROCESO DE GESTOS
#══════════════════════════════════════════════════════════════════════════════

class GestureSignal(QObject):
    gesture_detected = pyqtSignal(str, bool)


class GestureDetector:
    def __init__(self, signal_obj, model_path="hand_landmarker.task"):
        self.senal_objeto = signal_obj
        self.ruta_modelo = os.path.abspath(model_path)
        self._proceso = None
        self._evento_parada = None
        self._cola_resultados = None
        self._cola_cuadros = None
        self._cola_debug = None
        self._temporizador_consulta = QTimer()
        self._temporizador_consulta.timeout.connect(self._consultar)
        self.info_debug_ultima = []

    def iniciar(self):
        if self._proceso and self._proceso.is_alive():
            return
        self._cola_resultados = multiprocessing.Queue(maxsize=20)
        self._cola_cuadros = multiprocessing.Queue(maxsize=2)
        self._cola_debug = multiprocessing.Queue(maxsize=2)
        self._evento_parada = multiprocessing.Event()
        self._proceso = multiprocessing.Process(
            target=_gesture_process,
            args=(self._cola_resultados, self._cola_cuadros, self._cola_debug,
                  self._evento_parada, self.ruta_modelo),
            daemon=True,
        )
        self._proceso.start()
        self._temporizador_consulta.start(50)

    def detener(self):
        self._temporizador_consulta.stop()
        if self._evento_parada:
            self._evento_parada.set()
        if self._proceso:
            self._proceso.join(timeout=2)
            if self._proceso.is_alive():
                self._proceso.terminate()
        self._proceso = None

    def enviar_cuadro(self, cuadro):
        if self._cola_cuadros and self._proceso and self._proceso.is_alive():
            if self._cola_cuadros.full():
                try: self._cola_cuadros.get_nowait()
                except Exception: pass
            try: self._cola_cuadros.put_nowait(cuadro)
            except Exception: pass

    def obtener_info_debug(self):
        if self._cola_debug:
            try:
                while True:
                    self.info_debug_ultima = self._cola_debug.get_nowait()
            except Exception:
                pass
        return self.info_debug_ultima

    def _consultar(self):
        if not self._cola_resultados:
            return
        try:
            while True:
                cara, inverso = self._cola_resultados.get_nowait()
                self.senal_objeto.gesture_detected.emit(cara, inverso)
        except Exception:
            pass


#══════════════════════════════════════════════════════════════════════════════
#FUNCIONES DE DETECCION DE COLOR
#══════════════════════════════════════════════════════════════════════════════

def obtener_nombre_color_hsv(pixel_hsv):
    """Bug 5 fix: cast explicito a float."""
    h, s, v = float(pixel_hsv[0]), float(pixel_hsv[1]), float(pixel_hsv[2])
    if s < 60 and v > 150:                              return "white"
    if (h < 12 or h > 168) and s > 80 and v > 80:      return "red"
    if 12 <= h < 25  and s > 80 and v > 80:            return "orange"
    if 25 <= h < 38  and s > 80 and v > 80:            return "yellow"
    if 45 <= h < 85  and s > 70 and v > 70:            return "green"
    if 100 <= h < 130 and s > 80 and v > 70:           return "blue"
    return "gray"


def obtener_nombre_color_desde_roi(roi_bgr):
    if roi_bgr.size == 0:
        return "gray"
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    return obtener_nombre_color_hsv(cv2.mean(hsv)[:3])


def obtener_bgr_desde_nombre_color(nombre_color):
    return {
        "red":    (0, 0, 255),  "green":  (0, 255, 0),
        "blue":   (255, 0, 0),  "yellow": (0, 255, 255),
        "white":  (255, 255, 255), "orange": (0, 165, 255),
        "gray":   (128, 128, 128),
    }.get(nombre_color, (100, 100, 100))


def detectar_pegatinas_y_rejilla(cuadro):
    """Bug 2 fix: alto_cuadro/ancho_cuadro en vez de ancho/alto para no pisar con ancho_caja/alto_caja."""
    cuadro_debug = cuadro.copy()
    alto_cuadro, ancho_cuadro = cuadro.shape[:2]

    desenfocado = cv2.GaussianBlur(cuadro, (5, 5), 0)
    gris = cv2.cvtColor(desenfocado, cv2.COLOR_BGR2GRAY)
    bordes = cv2.Canny(gris, 50, 150)
    dilatado = cv2.dilate(bordes, None, iterations=1)

    contornos, _ = cv2.findContours(dilatado, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    #Bug 4 fix: umbral de area dinamico
    areas_candidatas = []
    for cnt in contornos:
        aprox = cv2.approxPolyDP(cnt, 0.04 * cv2.arcLength(cnt, True), True)
        if len(aprox) == 4:
            area = cv2.contourArea(cnt)
            if area > 200:
                x, y, ancho_caja, alto_caja = cv2.boundingRect(aprox)
                relacion_aspecto = float(ancho_caja) / alto_caja if alto_caja > 0 else 0
                if 0.6 <= relacion_aspecto <= 1.4:
                    areas_candidatas.append(area)

    umbral_area = (
        max(300, float(np.percentile(areas_candidatas, 15)))
        if len(areas_candidatas) >= 4 else 500
    )

    pegatinas = []
    cuadro_hsv = cv2.cvtColor(desenfocado, cv2.COLOR_BGR2HSV)

    for cnt in contornos:
        aprox = cv2.approxPolyDP(cnt, 0.04 * cv2.arcLength(cnt, True), True)
        if len(aprox) != 4:
            continue
        area = cv2.contourArea(cnt)
        if area < umbral_area:
            continue
        x, y, ancho_caja, alto_caja = cv2.boundingRect(aprox)
        relacion_aspecto = float(ancho_caja) / alto_caja if alto_caja > 0 else 0
        if not (0.6 <= relacion_aspecto <= 1.4):
            continue
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        margen = 5
        muestra = cuadro_hsv[
            max(0, cy - margen) : min(alto_cuadro, cy + margen),
            max(0, cx - margen) : min(ancho_cuadro, cx + margen),
        ]
        if muestra.size == 0:
            continue
        nombre_color = obtener_nombre_color_hsv(np.mean(muestra, axis=(0, 1)))
        pegatinas.append({
            'contorno': aprox, 'centro': (cx, cy),
            'bbox': (x, y, ancho_caja, alto_caja), 'color': nombre_color, 'area': area,
        })
        cv2.drawContours(cuadro_debug, [aprox], -1, (0, 255, 0), 2)
        cv2.putText(cuadro_debug, nombre_color[:3], (cx - 15, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    pegatinas.sort(key=lambda s: (s['centro'][1], s['centro'][0]))
    cv2.putText(cuadro_debug, f"Pegatinas: {len(pegatinas)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return cuadro_debug, pegatinas


def _construir_adyacencia(pegatinas, umbral_distancia=None):
    """Construye grafo de adyacencia para clustering BFS."""
    n = len(pegatinas)
    adyacencia = defaultdict(list)
    if umbral_distancia is None:
        area_mediana = float(np.median([p['area'] for p in pegatinas]))
        umbral_distancia = math.sqrt(area_mediana) * 1.8
    for i in range(n):
        for j in range(i + 1, n):
            cx1, cy1 = pegatinas[i]['centro']
            cx2, cy2 = pegatinas[j]['centro']
            if math.hypot(cx1 - cx2, cy1 - cy2) <= umbral_distancia:
                adyacencia[i].append(j)
                adyacencia[j].append(i)
    return adyacencia, umbral_distancia


def _bfs_cluster(inicio, adyacencia, visitados):
    cluster = []
    cola = deque([inicio])
    visitados.add(inicio)
    while cola:
        nodo = cola.popleft()
        cluster.append(nodo)
        for vecino in adyacencia[nodo]:
            if vecino not in visitados:
                visitados.add(vecino)
                cola.append(vecino)
    return cluster


def detectar_cara_cubo_rejilla(cuadro):
    """
    Bug 1 fix: clustering transitivo (BFS).
    Retorna (cuadro_debug, warp|None, matriz_colores|None).
    """
    cuadro_debug, pegatinas = detectar_pegatinas_y_rejilla(cuadro)

    if len(pegatinas) < 5:
        cv2.putText(cuadro_debug, "Necesito >= 5 pegatinas", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        return cuadro_debug, None, None

    adyacencia, umbral_usado = _construir_adyacencia(pegatinas)
    visitados, clusters = set(), []
    for i in range(len(pegatinas)):
        if i not in visitados:
            cl = _bfs_cluster(i, adyacencia, visitados)
            if len(cl) >= 4:
                clusters.append(cl)

    if not clusters:
        cv2.putText(cuadro_debug, "Sin cluster valido", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        return cuadro_debug, None, None

    mejor_cluster = [pegatinas[i] for i in max(clusters, key=len)]
    cv2.putText(cuadro_debug,
                f"Cluster: {len(mejor_cluster)} | umbral:{umbral_usado:.0f}px",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

    todos_x = [p['centro'][0] for p in mejor_cluster]
    todos_y = [p['centro'][1] for p in mejor_cluster]
    margen = 30
    min_x = max(0,               min(todos_x) - margen)
    min_y = max(0,               min(todos_y) - margen)
    max_x = min(cuadro.shape[1], max(todos_x) + margen)
    max_y = min(cuadro.shape[0], max(todos_y) + margen)

    lado = 300
    pts_rect = np.array([[min_x,min_y],[max_x,min_y],[max_x,max_y],[min_x,max_y]], np.float32)
    destino = np.array([[0,0],[lado,0],[lado,lado],[0,lado]], np.float32)
    warp = cv2.warpPerspective(cuadro, cv2.getPerspectiveTransform(pts_rect, destino), (lado, lado))

    tam_celda = lado // 3
    matriz_colores = [["gray"] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            x1, y1 = j * tam_celda, i * tam_celda
            x2, y2 = x1 + tam_celda, y1 + tam_celda
            mg = int(tam_celda * 0.25)
            roi = warp[y1+mg:y2-mg, x1+mg:x2-mg]
            if roi.size > 0:
                color = obtener_nombre_color_desde_roi(roi)
                matriz_colores[i][j] = color
                bgr = obtener_bgr_desde_nombre_color(color)
                cv2.rectangle(warp, (x1, y1), (x2, y2), bgr, 3)
                cv2.putText(warp, color[:3], (x1+5, y1+25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)

    cuadro_debug[0:lado, 0:lado] = warp
    cv2.rectangle(cuadro_debug, (0,0), (lado,lado), (0,255,0), 2)
    return cuadro_debug, warp, matriz_colores


#══════════════════════════════════════════════════════════════════════════════
#RECOLECTOR DE MUESTRAS
#══════════════════════════════════════════════════════════════════════════════

class RecolectorMuestrasColor:
    def __init__(self, num_muestras_objetivo=20):
        self.num_muestras_objetivo = num_muestras_objetivo
        self.muestras = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    def agregar_muestra(self, nombre_cara, fila, columna, color):
        if len(self.muestras[nombre_cara][fila][columna]) < self.num_muestras_objetivo:
            self.muestras[nombre_cara][fila][columna].append(color)
            return True
        return False

    def obtener_conteo_muestra(self, nombre_cara, fila, columna):
        return len(self.muestras[nombre_cara][fila][columna])

    def obtener_porcentaje_progreso(self, nombre_cara):
        total_necesario = 9 * self.num_muestras_objetivo
        total_muestras = sum(
            len(self.muestras[nombre_cara][r][c])
            for r in range(3) for c in range(3)
        )
        return (total_muestras / total_necesario * 100) if total_necesario > 0 else 0

    def calcular_color_promedio(self, nombre_cara, fila, columna):
        lista = self.muestras[nombre_cara][fila][columna]
        if not lista:
            return "gray"
        conteos = {}
        for c in lista:
            conteos[c] = conteos.get(c, 0) + 1
        return max(conteos, key=conteos.get)

    def calcular_todos_promedios(self, nombre_cara):
        return [
            [self.calcular_color_promedio(nombre_cara, r, c) for c in range(3)]
            for r in range(3)
        ]

    def esta_cara_completa(self, nombre_cara):
        return all(
            len(self.muestras[nombre_cara][r][c]) >= self.num_muestras_objetivo
            for r in range(3) for c in range(3)
        )

    def reiniciar_cara(self, nombre_cara):
        self.muestras[nombre_cara].clear()

    def reiniciar_todo(self):
        self.muestras.clear()


#══════════════════════════════════════════════════════════════════════════════
#VENTANA PRINCIPAL
#══════════════════════════════════════════════════════════════════════════════

CARAS = ["Arriba", "Abajo", "Izquierda", "Derecha", "Frente", "Atras"]

#Mapa de teclas 
#Mayuscula = horario, minuscula = antihorario; Z/z = deshacer.
MAPA_TECLAS = {
    Qt.Key.Key_U: ("Arriba",    False), Qt.Key.Key_D: ("Abajo",     False),
    Qt.Key.Key_F: ("Frente",    False), Qt.Key.Key_B: ("Atras",     False),
    Qt.Key.Key_L: ("Izquierda", False), Qt.Key.Key_R: ("Derecha",   False),
}



class AplicacionCapturaRubik(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Rubik 3D — Deteccion HSV + MediaPipe + Teclado")
        self.setGeometry(100, 100, 1500, 970)

        self.mapa_pintura = {
            "red":    [0.9, 0,   0  ], "green":  [0,   0.8, 0  ],
            "blue":   [0,   0,   1  ], "yellow": [1,   1,   0  ],
            "white":  [1,   1,   1  ], "orange": [1,   0.5, 0  ],
            "gray":   [0.3, 0.3, 0.3],
        }

        #Estado de captura continua
        self.captura_activa = False
        self.cara_actual = "Frente"
        self.recolector_muestras = RecolectorMuestrasColor(num_muestras_objetivo=20)
        self.imagenes_capturadas = {k: None  for k in CARAS}
        self.colores_capturados = {k: [["gray"]*3 for _ in range(3)] for k in CARAS}
        self.fotograma_actual = None
        self.warp_actual = None
        self.matriz_colores_actual = None
        self.historial_movimientos = []

        #MediaPipe
        self.senal_gestos = GestureSignal()
        self.senal_gestos.gesture_detected.connect(self._al_gesto)
        self.detector_gestos = GestureDetector(self.senal_gestos)

        self.iniciar_interfaz()
        self.iniciar_camara_inteligente()
        self.inicializar_modelo_3d()

        #Para capturar teclas en la ventana principal
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    #─────────────────────────────────────────────────────────────────────────
    #INTERFAZ
    #─────────────────────────────────────────────────────────────────────────
    def iniciar_interfaz(self):
        layout = QGridLayout(self)
        layout.setSpacing(8)

        #-- Titulo -----------------------------------------------------------
        titulo = QLabel(
            "<h3>Rubik 3D — Captura por Muestreo + Gestos MediaPipe + Teclado</h3>"
        )
        layout.addWidget(titulo, 0, 0, 1, 5)

        #-- Video en vivo ----------------------------------------------------
        self.etiqueta_video = QLabel("Buscando camara...")
        self.etiqueta_video.setFixedSize(500, 500)
        self.etiqueta_video.setStyleSheet("background:#000; border:2px solid #555;")
        layout.addWidget(self.etiqueta_video, 1, 0)

        #-- Panel izquierdo: seleccion de cara + captura --------------------
        panel_cap = QVBoxLayout()
        panel_cap.addWidget(QLabel("<b>Cara a capturar:</b>"))

        self.grupo_radio = QButtonGroup(self)
        self.grupo_radio.buttonClicked.connect(self.cambiar_cara)
        for i, c in enumerate(CARAS):
            btn = QRadioButton(c)
            self.grupo_radio.addButton(btn, i)
            panel_cap.addWidget(btn)
            if c == "Frente":
                btn.setChecked(True)

        panel_cap.addSpacing(8)

        self.boton_capturar = QPushButton("INICIAR CAPTURA CONTINUA")
        self.boton_capturar.setStyleSheet(
            "background:#4CAF50;color:white;font-weight:bold;padding:10px;")
        self.boton_capturar.clicked.connect(self.alternar_captura)

        self.boton_aplicar = QPushButton("APLICAR COLORES CAPTURADOS")
        self.boton_aplicar.setStyleSheet(
            "background:#2196F3;color:white;font-weight:bold;padding:10px;")
        self.boton_aplicar.clicked.connect(self.aplicar_colores_capturados)
        self.boton_aplicar.setEnabled(False)

        boton_reiniciar_cara = QPushButton("REINICIAR CAPTURA ACTUAL")
        boton_reiniciar_cara.setStyleSheet(
            "background:#FF9800;color:white;font-weight:bold;padding:10px;")
        boton_reiniciar_cara.clicked.connect(self.reiniciar_captura_actual)

        boton_reiniciar_todo = QPushButton("ELIMINAR TODAS LAS CARAS")
        boton_reiniciar_todo.setStyleSheet(
            "background:#F44336;color:white;font-weight:bold;padding:10px;")
        boton_reiniciar_todo.clicked.connect(self.reiniciar_todas)

        for w in [self.boton_capturar, self.boton_aplicar, boton_reiniciar_cara, boton_reiniciar_todo]:
            panel_cap.addWidget(w)
        panel_cap.addStretch()
        layout.addLayout(panel_cap, 1, 1)

        #-- Panel central: barras de progreso --------------------------------
        panel_prog = QVBoxLayout()
        panel_prog.addWidget(QLabel("<b>Progreso de captura:</b>"))
        self.barras_progreso = {}
        for cara in CARAS:
            barra = QProgressBar()
            barra.setRange(0, 100)
            barra.setValue(0)
            barra.setFormat(f"{cara}: %p%")
            self.barras_progreso[cara] = barra
            panel_prog.addWidget(QLabel(cara))
            panel_prog.addWidget(barra)
        panel_prog.addStretch()
        layout.addLayout(panel_prog, 1, 2)

        #-- Vista previa de cara capturada -----------------------------------
        prev_col = QVBoxLayout()
        prev_col.addWidget(QLabel("<h3>Imagen Detectada</h3>"))
        self.etiqueta_previa = QLabel("Captura Guardada")
        self.etiqueta_previa.setFixedSize(300, 300)
        self.etiqueta_previa.setStyleSheet(
            "background:#ddd; border:2px solid #0078d7;")
        self.etiqueta_previa.setAlignment(Qt.AlignmentFlag.AlignCenter)
        prev_col.addWidget(self.etiqueta_previa)
        prev_col.addStretch()
        layout.addLayout(prev_col, 1, 3)

        #-- Panel derecho: giros + MediaPipe + teclado -----------------------
        panel_giros = QVBoxLayout()

        #--- Botones de rotacion (12 botones, 2 columnas) -------------------
        panel_giros.addWidget(QLabel("<b>Rotar cara:</b>"))
        cuadricula_giros = QGridLayout()
        cuadricula_giros.setSpacing(3)
        giros = [
            ("Arriba  ↻", "Arriba",    False), ("Arriba  ↺", "Arriba",    True),
            ("Abajo   ↻", "Abajo",     False), ("Abajo   ↺", "Abajo",     True),
            ("Frente  ↻", "Frente",    False), ("Frente  ↺", "Frente",    True),
            ("Atras   ↻", "Atras",     False), ("Atras   ↺", "Atras",     True),
            ("Izq     ↻", "Izquierda", False), ("Izq     ↺", "Izquierda", True),
            ("Der     ↻", "Derecha",   False), ("Der     ↺", "Derecha",   True),
        ]
        for idx, (texto, cara, inv) in enumerate(giros):
            b = QPushButton(texto)
            b.setStyleSheet("padding:4px; font-family:monospace;")
            b.clicked.connect(lambda _, c=cara, i=inv: self._girar(c, i))
            cuadricula_giros.addWidget(b, idx // 2, idx % 2)
        panel_giros.addLayout(cuadricula_giros)

        #--- Deshacer --------------------------------------------------------
        boton_deshacer = QPushButton("↩ Deshacer ultimo  [Z]")
        boton_deshacer.setStyleSheet(
            "background:#FF9800;color:white;font-weight:bold;padding:6px;")
        boton_deshacer.clicked.connect(self.deshacer_movimiento)
        panel_giros.addWidget(boton_deshacer)

        #--- Separador -------------------------------------------------------
        separador = QFrame()
        separador.setFrameShape(QFrame.Shape.HLine)
        separador.setStyleSheet("color:#555;")
        panel_giros.addWidget(separador)

        #--- Referencia de teclas --------------------------------------------
        panel_giros.addWidget(QLabel("<b>Teclas de movimiento:</b>"))
        referencia = QLabel(
            "U/u -> Arriba  ↻/↺\n"
            "D/d -> Abajo   ↻/↺\n"
            "F/f -> Frente  ↻/↺\n"
            "B/b -> Atras   ↻/↺\n"
            "L/l -> Izq     ↻/↺\n"
            "R/r -> Der     ↻/↺\n"
            "Z/z -> Deshacer"
        )
        referencia.setStyleSheet(
            "font-family:monospace; font-size:11px; "
            "background:#1a1a1a; color:#0f0; padding:6px; border-radius:4px;")
        panel_giros.addWidget(referencia)

        #--- Separador -------------------------------------------------------
        separador2 = QFrame()
        separador2.setFrameShape(QFrame.Shape.HLine)
        separador2.setStyleSheet("color:#555;")
        panel_giros.addWidget(separador2)

        #--- Gestos MediaPipe ------------------------------------------------
        panel_giros.addWidget(QLabel("<b>Gestos MediaPipe:</b>"))

        self.check_gestos = QCheckBox("Activar gestos de mano")
        self.check_gestos.setToolTip(
            "Giro muneca derecha   -> Frente ↻/↺\n"
            "Giro muneca izquierda -> Izquierda ↻/↺\n"
            "Ambas manos ↑/↓       -> Arriba / Abajo"
        )
        self.check_gestos.toggled.connect(self._alternar_gestos)
        panel_giros.addWidget(self.check_gestos)

        self.etiqueta_estado_gestos = QLabel("Gestos: inactivos")
        self.etiqueta_estado_gestos.setStyleSheet("color:#888; font-size:11px;")
        panel_giros.addWidget(self.etiqueta_estado_gestos)

        panel_giros.addWidget(QLabel("Ultimo gesto detectado:"))
        self.etiqueta_ultimo_gesto = QLabel("—")
        self.etiqueta_ultimo_gesto.setStyleSheet("color:#0078d7; font-weight:bold;")
        panel_giros.addWidget(self.etiqueta_ultimo_gesto)

        panel_giros.addStretch()
        layout.addLayout(panel_giros, 1, 4)

        #-- Modelo 3D --------------------------------------------------------
        self.figura_3d = Figure(figsize=(5, 4))
        self.lienzo_3d = FigureCanvas(self.figura_3d)
        layout.addWidget(self.lienzo_3d, 2, 0, 1, 5)

        #-- Log --------------------------------------------------------------
        self.etiqueta_log = QTextEdit()
        self.etiqueta_log.setReadOnly(True)
        self.etiqueta_log.setFixedHeight(90)
        self.etiqueta_log.setStyleSheet(
            "background:#111;color:#0f0;font-family:monospace;font-size:12px;")
        self.etiqueta_log.setPlaceholderText("Log de movimientos y captura...")
        layout.addWidget(self.etiqueta_log, 3, 0, 1, 5)

        #-- Barra de estado --------------------------------------------------
        self.etiqueta_estado = QLabel("⚫ Captura inactiva")
        self.etiqueta_estado.setStyleSheet("font-weight:bold; color:#888;")
        layout.addWidget(self.etiqueta_estado, 4, 0, 1, 5)

    #─────────────────────────────────────────────────────────────────────────
    #TECLADO
    #─────────────────────────────────────────────────────────────────────────
    def keyPressEvent(self, evento):
        """
        Notacion estandar Rubik:
          Mayuscula (Shift) -> giro horario   (inverso=False)
          Minuscula         -> giro antihorario (inverso=True)
          Z / z             -> deshacer
        """
        tecla = evento.key()
        modificadores = evento.modifiers()
        shift = bool(modificadores & Qt.KeyboardModifier.ShiftModifier)

        #Z / z = deshacer
        if tecla in (Qt.Key.Key_Z,):
            self.deshacer_movimiento()
            return

        #Mapa: tecla -> cara 
        mapa_cara = {
            Qt.Key.Key_U: "Arriba",    Qt.Key.Key_D: "Abajo",
            Qt.Key.Key_F: "Frente",    Qt.Key.Key_B: "Atras",
            Qt.Key.Key_L: "Izquierda", Qt.Key.Key_R: "Derecha",
        }
        if tecla in mapa_cara:
            cara = mapa_cara[tecla]
            #Shift=mayuscula -> horario (inverso=False)
            #Sin shift=minuscula -> antihorario (inverso=True)
            inverso = not shift
            self._girar(cara, inverso)

        super().keyPressEvent(evento)

    #─────────────────────────────────────────────────────────────────────────
    #CAMARA
    #─────────────────────────────────────────────────────────────────────────
    def iniciar_camara_inteligente(self):
        orden = [2, 4, 3, 5, 0, 1]
        camara_ok = False
        print("Buscando camaras...")
        for indice in orden:
            cap = cv2.VideoCapture(indice, cv2.CAP_V4L2)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                ret, _ = cap.read()
                if ret:
                    self.camara = cap
                    camara_ok = True
                    print(f"Camara activa en indice {indice}")
                    break
                else:
                    cap.release()
        if camara_ok:
            self.temporizador = QTimer()
            self.temporizador.timeout.connect(self.actualizar_cuadro)
            self.temporizador.start(30)
        else:
            QMessageBox.critical(self, "Error", "No se encontro ninguna camara.")

    def actualizar_cuadro(self):
        ret, cuadro = self.camara.read()
        if not ret:
            return

        #Deteccion de cara del cubo (en BGR)
        cuadro_salida, warp, matriz_colores = detectar_cara_cubo_rejilla(cuadro)

        self.fotograma_actual = cuadro_salida
        self.warp_actual = warp
        self.matriz_colores_actual = matriz_colores

        #Captura activa: acumular muestras
        if self.captura_activa and matriz_colores is not None:
            self.agregar_muestras(matriz_colores)
            self.actualizar_progreso()

        #Dibujar esqueleto MediaPipe ANTES de convertir a RGB
        if self.check_gestos.isChecked():
            self.detector_gestos.enviar_cuadro(cuadro)
            for etiqueta, puntos in self.detector_gestos.obtener_info_debug():
                if len(puntos) > 9:
                    p0, p9 = puntos[0], puntos[9]
                    cv2.circle(cuadro_salida, p0, 6,  (0, 255, 0), -1)
                    cv2.circle(cuadro_salida, p9, 6,  (0, 255, 0), -1)
                    cv2.line(cuadro_salida,   p0, p9, (0, 0, 255), 3)   #rojo en BGR
                    cv2.putText(cuadro_salida, etiqueta, (p0[0]-20, p0[1]+30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        #Bug 3 fix: convertir BGR->RGB DESPUES de todos los dibujos
        cuadro_rgb = cv2.cvtColor(cuadro_salida, cv2.COLOR_BGR2RGB)
        alto, ancho, canales = cuadro_rgb.shape
        imagen_qt = QImage(cuadro_rgb.data, ancho, alto, canales * ancho, QImage.Format.Format_RGB888)
        self.etiqueta_video.setPixmap(
            QPixmap.fromImage(imagen_qt).scaled(500, 500,
                Qt.AspectRatioMode.KeepAspectRatio)
        )

        if warp is not None:
            self.mostrar_previa_warp(warp)
        else:
            self.etiqueta_previa.clear()
            self.etiqueta_previa.setText(
                "No se detecta\nninguna cara\n\nApunta el cubo\na la camara")

    def mostrar_previa_warp(self, warp):
        rgb = cv2.cvtColor(warp, cv2.COLOR_BGR2RGB)
        alto, ancho, canales = rgb.shape
        imagen_qt = QImage(rgb.data, ancho, alto, canales * ancho, QImage.Format.Format_RGB888)
        self.etiqueta_previa.setPixmap(
            QPixmap.fromImage(imagen_qt).scaled(300, 300,
                Qt.AspectRatioMode.KeepAspectRatio)
        )

    #─────────────────────────────────────────────────────────────────────────
    #CAPTURA POR MUESTREO
    #─────────────────────────────────────────────────────────────────────────
    def alternar_captura(self):
        if not self.captura_activa:
            self.captura_activa = True
            self.boton_capturar.setText("DETENER CAPTURA")
            self.boton_capturar.setStyleSheet(
                "background:#F44336;color:white;font-weight:bold;padding:10px;")
            self.boton_aplicar.setEnabled(True)
            self.etiqueta_estado.setText(
                "🟢 Capturando muestras... (mueve el cubo para variar angulos)")
            self.etiqueta_estado.setStyleSheet("font-weight:bold; color:#4CAF50;")
            self.etiqueta_log.append("=== INICIANDO CAPTURA CONTINUA ===")
            self.etiqueta_log.append(
                f"Objetivo: {self.recolector_muestras.num_muestras_objetivo} muestras/celda")
        else:
            self.captura_activa = False
            self.boton_capturar.setText("INICIAR CAPTURA CONTINUA")
            self.boton_capturar.setStyleSheet(
                "background:#4CAF50;color:white;font-weight:bold;padding:10px;")
            self.etiqueta_estado.setText(
                "⏹️ Captura detenida — Presiona 'Aplicar Colores' para actualizar el modelo")
            self.etiqueta_estado.setStyleSheet("font-weight:bold; color:#FF9800;")
            self.etiqueta_log.append("=== CAPTURA DETENIDA ===")
            self.mostrar_resumen_muestras()

    def agregar_muestras(self, matriz_colores):
        cara = self.cara_actual
        for fila in range(3):
            for columna in range(3):
                color = matriz_colores[fila][columna]
                if color != "gray":
                    agregado = self.recolector_muestras.agregar_muestra(cara, fila, columna, color)
                    if agregado:
                        conteo = self.recolector_muestras.obtener_conteo_muestra(cara, fila, columna)
                        objetivo = self.recolector_muestras.num_muestras_objetivo
                        if conteo % 5 == 0 and conteo <= objetivo:
                            mejor = self.recolector_muestras.calcular_color_promedio(cara, fila, columna)
                            self.etiqueta_log.append(
                                f"  {cara}[{fila},{columna}]: {conteo}/{objetivo} -> {mejor}")

    def actualizar_progreso(self):
        for cara, barra in self.barras_progreso.items():
            porcentaje = self.recolector_muestras.obtener_porcentaje_progreso(cara)
            barra.setValue(int(porcentaje))
            barra.setStyleSheet(
                "QProgressBar::chunk { background-color: #4CAF50; }"
                if self.recolector_muestras.esta_cara_completa(cara) else ""
            )

    def aplicar_colores_capturados(self):
        for cara in CARAS:
            promedio = self.recolector_muestras.calcular_todos_promedios(cara)
            self.colores_capturados[cara] = promedio
            self.imagenes_capturadas[cara] = self._crear_imagen_desde_matriz(promedio)
            total = sum(
                self.recolector_muestras.obtener_conteo_muestra(cara, r, c)
                for r in range(3) for c in range(3)
            )
            if total > 0:
                self.etiqueta_log.append(
                    f"✓ {cara}: {total} muestras procesadas")
        self.dibujar_cubo_3d()
        self.actualizar_previa()
        QMessageBox.information(self, "Exito",
            "Se han aplicado los colores promediados al modelo 3D.")

    def _crear_imagen_desde_matriz(self, matriz_colores):
        lado, celda = 300, 100
        img = np.zeros((lado, lado, 3), dtype=np.uint8)
        for i in range(3):
            for j in range(3):
                bgr = obtener_bgr_desde_nombre_color(matriz_colores[i][j])
                x1, y1 = j*celda, i*celda
                img[y1:y1+celda, x1:x1+celda] = bgr
                cv2.rectangle(img, (x1,y1), (x1+celda,y1+celda), (0,0,0), 2)
        return img

    def mostrar_resumen_muestras(self):
        self.etiqueta_log.append("--- RESUMEN DE MUESTRAS ---")
        for cara in CARAS:
            total = sum(
                self.recolector_muestras.obtener_conteo_muestra(cara, r, c)
                for r in range(3) for c in range(3)
            )
            estado = ("COMPLETA"
                      if self.recolector_muestras.esta_cara_completa(cara)
                      else f"{int(self.recolector_muestras.obtener_porcentaje_progreso(cara))}%")
            self.etiqueta_log.append(f"  {cara}: {total}/180 ({estado})")

    def reiniciar_captura_actual(self):
        if self.captura_activa:
            QMessageBox.warning(self, "Advertencia",
                "Deten la captura antes de reiniciar.")
            return
        respuesta = QMessageBox.question(self, "Confirmar",
            f"¿Reiniciar muestras de {self.cara_actual}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if respuesta == QMessageBox.StandardButton.Yes:
            self.recolector_muestras.reiniciar_cara(self.cara_actual)
            self.actualizar_progreso()
            self.etiqueta_log.append(f"🔄 Muestras reiniciadas: {self.cara_actual}")

    def reiniciar_todas(self):
        if self.captura_activa:
            self.alternar_captura()
        respuesta = QMessageBox.question(self, "Confirmar",
            "¿Eliminar TODAS las caras y TODAS las muestras?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if respuesta == QMessageBox.StandardButton.Yes:
            self.recolector_muestras.reiniciar_todo()
            for cara in CARAS:
                self.colores_capturados[cara] = [["gray"]*3 for _ in range(3)]
                self.imagenes_capturadas[cara] = None
            self.actualizar_progreso()
            self.dibujar_cubo_3d()
            self.actualizar_previa()
            self.etiqueta_log.append("🗑️ Todas las caras y muestras eliminadas")

    def cambiar_cara(self):
        self.cara_actual = self.grupo_radio.checkedButton().text()
        self.actualizar_previa()
        self.etiqueta_log.append(f"📷 Cara seleccionada: {self.cara_actual}")

    def actualizar_previa(self):
        cara = self.cara_actual
        img = self.imagenes_capturadas.get(cara)
        if img is not None:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            alto, ancho, canales = rgb.shape
            imagen_qt = QImage(rgb.data, ancho, alto, canales*ancho, QImage.Format.Format_RGB888)
            self.etiqueta_previa.setPixmap(
                QPixmap.fromImage(imagen_qt).scaled(300, 300,
                    Qt.AspectRatioMode.KeepAspectRatio)
            )
        else:
            self.etiqueta_previa.clear()
            self.etiqueta_previa.setText(
                f"Sin captura para:\n{cara}\n\nPresiona 'Aplicar Colores'")

    #─────────────────────────────────────────────────────────────────────────
    #MODELO 3D
    #─────────────────────────────────────────────────────────────────────────
    def inicializar_modelo_3d(self):
        self.ejes = self.figura_3d.add_subplot(111, projection='3d')
        self.dibujar_cubo_3d()

    def dibujar_cubo_3d(self):
        self.ejes.clear()
        self.ejes.set_xlim(0, 3)
        self.ejes.set_ylim(0, 3)
        self.ejes.set_zlim(0, 3)
        self.ejes.set_box_aspect([1, 1, 1])
        self.ejes.axis('off')
        self.ejes.view_init(elev=30, azim=-60)

        stickers, colores = [], []
        s = 0.9
        o = (1 - s) / 2

        for nombre_cara, matriz in self.colores_capturados.items():
            color_base = (
                [0.4, 0.4, 0.4, 1.0]
                if self.imagenes_capturadas[nombre_cara] is None
                else None
            )
            for r in range(3):
                for c in range(3):
                    rgba = color_base or (
                        self.mapa_pintura.get(matriz[r][c], [0.3,0.3,0.3]) + [1.0]
                    )
                    vertices = []
                    if   nombre_cara == "Frente":
                        vertices=[[c+o,0,2-r+o],[c+s+o,0,2-r+o],[c+s+o,0,2-r+s+o],[c+o,0,2-r+s+o]]
                    elif nombre_cara == "Derecha":
                        vertices=[[3,c+o,2-r+o],[3,c+s+o,2-r+o],[3,c+s+o,2-r+s+o],[3,c+o,2-r+s+o]]
                    elif nombre_cara == "Izquierda":
                        vertices=[[0,2-c+o,2-r+o],[0,2-c+s+o,2-r+o],[0,2-c+s+o,2-r+s+o],[0,2-c+o,2-r+s+o]]
                    elif nombre_cara == "Atras":
                        vertices=[[2-c+o,3,2-r+o],[2-c+s+o,3,2-r+o],[2-c+s+o,3,2-r+s+o],[2-c+o,3,2-r+s+o]]
                    elif nombre_cara == "Arriba":
                        vertices=[[c+o,r+o,3],[c+s+o,r+o,3],[c+s+o,r+s+o,3],[c+o,r+s+o,3]]
                    elif nombre_cara == "Abajo":
                        vertices=[[c+o,2-r+o,0],[c+s+o,2-r+o,0],[c+s+o,2-r+s+o,0],[c+o,2-r+s+o,0]]
                    stickers.append(vertices)
                    colores.append(rgba)

        poligono = Poly3DCollection(stickers, facecolors=colores,
                                    edgecolors='k', linewidths=0.5)
        self.ejes.add_collection3d(poligono)
        self.lienzo_3d.draw()

    #─────────────────────────────────────────────────────────────────────────
    #ROTACIONES COMPLETAS (Arriba/Abajo/Frente/Atras/Izquierda/Derecha)
    #─────────────────────────────────────────────────────────────────────────
    def _transponer(self, cara):
        m = self.colores_capturados[cara]
        temporal=m[0][0]; m[0][0]=m[2][0]; m[2][0]=m[2][2]; m[2][2]=m[0][2]; m[0][2]=temporal
        temporal=m[1][0]; m[1][0]=m[2][1]; m[2][1]=m[1][2]; m[1][2]=m[0][1]; m[0][1]=temporal

    def _girar_una_vez(self, nombre):
        cc = self.colores_capturados

        if nombre == "Arriba":
            self._transponer("Arriba")
            temporal = [cc["Frente"][0][j] for j in range(3)]
            for j in range(3):
                cc["Frente"][0][j]    = cc["Derecha"][0][j]
                cc["Derecha"][0][j]   = cc["Atras"][0][j]
                cc["Atras"][0][j]     = cc["Izquierda"][0][j]
                cc["Izquierda"][0][j] = temporal[j]

        elif nombre == "Abajo":
            self._transponer("Abajo")
            temporal = [cc["Frente"][2][j] for j in range(3)]
            for j in range(3):
                cc["Frente"][2][j]    = cc["Izquierda"][2][j]
                cc["Izquierda"][2][j] = cc["Atras"][2][j]
                cc["Atras"][2][j]     = cc["Derecha"][2][j]
                cc["Derecha"][2][j]   = temporal[j]

        elif nombre == "Frente":
            self._transponer("Frente")
            temporal = [cc["Izquierda"][i][2] for i in range(3)]
            cc["Izquierda"][0][2]=cc["Abajo"][0][0];  cc["Izquierda"][1][2]=cc["Abajo"][0][1]
            cc["Izquierda"][2][2]=cc["Abajo"][0][2];  cc["Abajo"][0][0]=cc["Derecha"][2][0]
            cc["Abajo"][0][1]=cc["Derecha"][1][0];    cc["Abajo"][0][2]=cc["Derecha"][0][0]
            cc["Derecha"][2][0]=cc["Arriba"][2][2];   cc["Derecha"][1][0]=cc["Arriba"][2][1]
            cc["Derecha"][0][0]=cc["Arriba"][2][0];   cc["Arriba"][2][2]=temporal[0]
            cc["Arriba"][2][1]=temporal[1];           cc["Arriba"][2][0]=temporal[2]

        elif nombre == "Atras":
            self._transponer("Atras")
            temporal = [cc["Arriba"][0][j] for j in range(3)]
            cc["Arriba"][0][0]=cc["Derecha"][0][2];   cc["Arriba"][0][1]=cc["Derecha"][1][2]
            cc["Arriba"][0][2]=cc["Derecha"][2][2];   cc["Derecha"][0][2]=cc["Abajo"][2][2]
            cc["Derecha"][1][2]=cc["Abajo"][2][1];    cc["Derecha"][2][2]=cc["Abajo"][2][0]
            cc["Abajo"][2][2]=cc["Izquierda"][2][0];  cc["Abajo"][2][1]=cc["Izquierda"][1][0]
            cc["Abajo"][2][0]=cc["Izquierda"][0][0];  cc["Izquierda"][2][0]=temporal[0]
            cc["Izquierda"][1][0]=temporal[1];        cc["Izquierda"][0][0]=temporal[2]

        elif nombre == "Izquierda":
            self._transponer("Izquierda")
            temporal = [cc["Frente"][i][0] for i in range(3)]
            for i in range(3):
                cc["Frente"][i][0] = cc["Arriba"][i][0]
            cc["Arriba"][0][0]=cc["Atras"][2][2]; cc["Arriba"][1][0]=cc["Atras"][1][2]
            cc["Arriba"][2][0]=cc["Atras"][0][2]; cc["Atras"][2][2]=cc["Abajo"][0][0]
            cc["Atras"][1][2]=cc["Abajo"][1][0];  cc["Atras"][0][2]=cc["Abajo"][2][0]
            cc["Abajo"][0][0]=temporal[0]; cc["Abajo"][1][0]=temporal[1]; cc["Abajo"][2][0]=temporal[2]

        elif nombre == "Derecha":
            self._transponer("Derecha")
            temporal = [cc["Arriba"][i][2] for i in range(3)]
            for i in range(3):
                cc["Arriba"][i][2] = cc["Frente"][i][2]
                cc["Frente"][i][2] = cc["Abajo"][i][2]
            cc["Abajo"][0][2]=cc["Atras"][2][0]; cc["Abajo"][1][2]=cc["Atras"][1][0]
            cc["Abajo"][2][2]=cc["Atras"][0][0]; cc["Atras"][2][0]=temporal[0]
            cc["Atras"][1][0]=temporal[1];       cc["Atras"][0][0]=temporal[2]

    def _girar(self, nombre, inverso=False):
        for _ in range(3 if inverso else 1):
            self._girar_una_vez(nombre)
        etiqueta = f"{nombre}{'⁻¹' if inverso else ' ↻'}"
        self.historial_movimientos.append((nombre, inverso))
        self.etiqueta_log.append(etiqueta)
        self.dibujar_cubo_3d()

    def deshacer_movimiento(self):
        if not self.historial_movimientos:
            return
        cara, era_inverso = self.historial_movimientos.pop()
        for _ in range(1 if era_inverso else 3):
            self._girar_una_vez(cara)
        self.etiqueta_log.append(f"↩ deshecho: {cara}{'⁻¹' if era_inverso else ' ↻'}")
        self.dibujar_cubo_3d()

    #─────────────────────────────────────────────────────────────────────────
    #MEDIAPIPE
    #─────────────────────────────────────────────────────────────────────────
    def _alternar_gestos(self, activo):
        if activo:
            self.detector_gestos.iniciar()
            self.etiqueta_estado_gestos.setText("Gestos: ACTIVOS ✔")
            self.etiqueta_estado_gestos.setStyleSheet("color:#0f0; font-size:11px;")
        else:
            self.detector_gestos.detener()
            self.etiqueta_estado_gestos.setText("Gestos: inactivos")
            self.etiqueta_estado_gestos.setStyleSheet("color:#888; font-size:11px;")

    def _al_gesto(self, cara, inverso):
        etiqueta = f"🤚 {cara}{'⁻¹' if inverso else ' ↻'}"
        self.etiqueta_ultimo_gesto.setText(etiqueta)
        self.etiqueta_log.append(f"[GESTO] {etiqueta}")
        self._girar(cara, inverso)

    #─────────────────────────────────────────────────────────────────────────
    def closeEvent(self, evento):
        self.detector_gestos.detener()
        if hasattr(self, 'camara'):
            self.camara.release()
        evento.accept()


#══════════════════════════════════════════════════════════════════════════════
def main():
    multiprocessing.set_start_method("spawn", force=True)
    aplicacion = QApplication(sys.argv)
    aplicacion.setStyle("Fusion")
    ventana = AplicacionCapturaRubik()
    ventana.show()
    sys.exit(aplicacion.exec())


if __name__ == '__main__':
    main()