import streamlit as st
from ultralytics import YOLO
from PIL import Image
import os
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO
import json
import re
from datetime import datetime

# ============================================
# CONFIGURACIÓN DE LA PÁGINA
# ============================================
st.set_page_config(
    page_title="METL - Detector de Plagas del Agave",
    page_icon="🌵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# CSS: Estilos generales
# ============================================
st.markdown("""
<style>
/* Estilos generales */
.main-header { font-size: 2.5rem; color: #2E7D32; text-align: center; margin-bottom: 1rem; }
.metric-card { background-color: #f0f2f6; padding: 1rem; border-radius: 0.5rem; border-left: 4px solid #2E7D32; }
.plaga-info { background-color: #e8f5e9; padding: 1rem; border-radius: 0.5rem; margin-bottom: 1rem; }
</style>
""", unsafe_allow_html=True)

# ============================================
# REGISTRO DE MODELOS DISPONIBLES (SOLO DETECCIÓN N, S, M)
# ============================================
BASE_PROYECTO = r'C:\Users\HOLA\Downloads\YAHIR_BARANDA_Agave_2700_BALANCE.v1-plagas_9_clases_yirolost.yolov8-obb'

MODELOS_DISPONIBLES = {
    'YOLOv8n · Nano · Detección (150 épocas)': {
        'tipo': 'Detección',
        'peso': BASE_PROYECTO + r'\runs\detect\runs\detect\plagas_nano_150ep_balanceado-2\weights\best.pt',
        'reporte': BASE_PROYECTO + r'\runs\detect\runs\detect\plagas_nano_150ep_balanceado-2\reporte_entrenamiento.txt',
        'descripcion': 'Modelo más rápido y ligero. Ideal para dispositivos con recursos limitados.',
        'params': '3.2M'
    },
    'YOLOv8s · Small · Detección (150 épocas)': {
        'tipo': 'Detección',
        'peso': BASE_PROYECTO + r'\runs\detect\runs\detect\plagas_small_150ep_max_precision\weights\best.pt',
        'reporte': BASE_PROYECTO + r'\runs\detect\runs\detect\plagas_small_150ep_max_precision\reporte_entrenamiento.txt',
        'descripcion': 'Balance óptimo entre velocidad y precisión. Recomendado para uso general.',
        'params': '11.2M'
    },
    'YOLOv8m · Medium · Detección (150 épocas)': {
        'tipo': 'Detección',
        'peso': BASE_PROYECTO + r'\runs\detect\runs\detect\plagas_medium_150ep_max_precision\weights\best.pt',
        'reporte': BASE_PROYECTO + r'\runs\detect\runs\detect\plagas_medium_150ep_max_precision\reporte_entrenamiento.txt',
        'descripcion': 'Mayor precisión y capacidad de detección. Ideal cuando la exactitud es prioritaria.',
        'params': '25.9M'
    }
}

# ============================================
# LEER MÉTRICAS DEL reporte_entrenamiento.txt
# ============================================
@st.cache_data
def leer_metricas_reporte(ruta_reporte):
    """Lee las métricas guardadas en reporte_entrenamiento.txt del modelo"""
    metricas = {}
    if not os.path.exists(ruta_reporte):
        return metricas
    try:
        with open(ruta_reporte, 'r', encoding='utf-8') as f:
            for linea in f:
                linea = linea.strip()
                if not linea:
                    continue
                if linea.startswith('- '):
                    linea = linea[2:]
                elif '✅' in linea:
                    linea = linea.replace('✅', '').strip()
                else:
                    continue
                
                if ':' not in linea:
                    continue
                
                clave, _, valor = linea.rpartition(':')
                clave = clave.strip()
                try:
                    v = float(valor.strip())
                except ValueError:
                    continue
                
                # Solo métricas de detección (Box)
                if clave.startswith('mAP50-95 (Box)') or clave.startswith('mAP@0.5:0.95'):
                    metricas['map50_95'] = v
                elif clave.startswith('mAP50 (Box)') or clave.startswith('mAP@0.5'):
                    metricas['map50'] = v
                elif clave.startswith('Precision'):
                    metricas['precision'] = v
                elif clave.startswith('Recall'):
                    metricas['recall'] = v
    except Exception:
        pass
    return metricas

# ============================================
# CARGAR MODELO SEGÚN RUTA (CON CACHÉ)
# ============================================
@st.cache_resource
def cargar_modelo(ruta_pesos):
    """Carga un modelo YOLO desde la ruta indicada"""
    return YOLO(ruta_pesos)

# ============================================
# OBTENER EL MODELO ACTUAL SELECCIONADO
# ============================================
def obtener_modelo_actual():
    """Retorna (nombre, info, modelo, metricas). Si no hay selección: (None, None, None, {})"""
    nombre = st.session_state.get('selector_modelo')
    if not nombre or nombre not in MODELOS_DISPONIBLES:
        return None, None, None, {}
    
    info = MODELOS_DISPONIBLES[nombre]
    if not os.path.exists(info['peso']):
        return nombre, info, None, {}
    
    modelo = cargar_modelo(info['peso'])
    metricas = leer_metricas_reporte(info['reporte'])
    return nombre, info, modelo, metricas

def formato_pct(valor):
    """Formatea una métrica 0-1 a porcentaje, o guion si no existe"""
    if valor is None:
        return "—"
    return f"{valor * 100:.2f}%"

# ============================================
# MAPEO DE NOMBRES CIENTÍFICOS A COMUNES
# ============================================
NOMBRES_PLAGAS = {
    'scyphophorus': {
        'comun': 'Picudo del agave',
        'cientifico': 'Scyphophorus acupunctatus',
        'descripcion': 'El picudo del agave es la plaga más destructiva. Los adultos perforan las hojas para alimentarse y poner huevos. Las larvas se alimentan del interior de la planta.',
        'prevencion': ['Eliminar plantas infestadas y quemarlas', 'Colocar trampas de feromonas (1 por hectárea)', 'Revisar plantas cada 15 días', 'Evitar heridas en las plantas durante el cultivo', 'Aplicar insecticidas sistémicos preventivos'],
        'tratamiento': ['Clorpirifos al suelo', 'Imidacloprid sistémico', 'Eliminar plantas severamente infestadas']
    },
    'acanthoderes funeraria': {
        'comun': 'Escarabajo funerario o cerambícido del agave',
        'cientifico': 'Acanthoderes funeraria',
        'descripcion': 'Escarabajo grande de color oscuro. Las larvas barrenan el tallo y las hojas, causando debilitamiento de la planta.',
        'prevencion': ['Mantener limpieza del cultivo', 'Eliminar plantas muertas', 'Colocar trampas de luz', 'Revisar periódicamente el tallo'],
        'tratamiento': ['Insecticidas de contacto', 'Eliminar adultos manualmente', 'Pintar tallos con cal']
    },
    'strategus aloeus': {
        'comun': 'Escarabajo rinoceronte o rondón',
        'cientifico': 'Strategus aloeus',
        'descripcion': 'Escarabajo grande con cuerno característico. Los adultos se alimentan de la savia y las larvas viven en materia orgánica en descomposición.',
        'prevencion': ['Eliminar materia orgánica en descomposición cerca del cultivo', 'Barreras físicas alrededor del cultivo', 'Trampas de luz o feromonas', 'Revisar plantas durante la noche'],
        'tratamiento': ['Recolección manual de adultos', 'Insecticidas piretroides', 'Control biológico con hongos entomopatógenos']
    },
    'aegiale hesperiaris': {
        'comun': 'Gusano del maguey',
        'cientifico': 'Aegiale hesperiaris',
        'descripcion': 'Larva de polilla que se alimenta de las raíces y la base del tallo. Causa amarillamiento y marchitamiento.',
        'prevencion': ['Labranza del suelo para exponer larvas', 'Eliminar malezas alrededor', 'Rotación de cultivos', 'Revisar la base de las plantas'],
        'tratamiento': ['Insecticidas al suelo', 'Nematodos entomopatógenos', 'Eliminar plantas afectadas']
    },
    'agathymus rethan': {
        'comun': 'Barrenador de pencas del agave',
        'cientifico': 'Agathymus rethan',
        'descripcion': 'Polilla cuyas larvas barrenan las pencas (hojas) del agave, creando túneles visibles.',
        'prevencion': ['Revisar hojas periódicamente', 'Eliminar hojas infestadas', 'Trampas de feromonas', 'Mantener distancia entre plantas'],
        'tratamiento': ['Podar hojas afectadas', 'Insecticidas foliares', 'Control biológico con avispas parasitoides']
    },
    'phyllophaga sp': {
        'comun': 'Gallina ciega',
        'cientifico': 'Phyllophaga sp. (también Anomala sp. y Cyclocephala sp.)',
        'descripcion': 'Larvas blancas en forma de C que viven en el suelo y se alimentan de las raíces. Los adultos son escarabajos voladores.',
        'prevencion': ['Labranza profunda del suelo', 'Eliminar materia orgánica en descomposición', 'Rotación de cultivos', 'Trampas de luz para adultos'],
        'tratamiento': ['Insecticidas granulados al suelo', 'Nematodos entomopatógenos', 'Hongos entomopatógenos (Beauveria bassiana)']
    },
    'pseudococcus agavis': {
        'comun': 'Piojo harinoso',
        'cientifico': 'Pseudococcus agavis',
        'descripcion': 'Pequeño insecto cubierto de cera blanca. Se agrupa en colonias y succiona savia, debilitando la planta.',
        'prevencion': ['Revisar axilas de las hojas', 'Evitar exceso de humedad', 'Control de hormigas (las protegen)', 'Mantener plantas bien nutridas'],
        'tratamiento': ['Aceite mineral o neem', 'Jabón potásico', 'Insecticidas sistémicos', 'Control biológico con mariquitas']
    },
    'sigmodon mascotensis': {
        'comun': 'Rata de campo',
        'cientifico': 'Sigmodon mascotensis',
        'descripcion': 'Roedor que se alimenta de las pencas y el corazón del agave. Causa daños mecánicos importantes.',
        'prevencion': ['Eliminar malezas y refugios', 'Barreras físicas alrededor del cultivo', 'Trampas mecánicas', 'Mantener limpieza del área'],
        'tratamiento': ['Trampas de captura', 'Rodenticidas (con precaución)', 'Control biológico con depredadores naturales']
    },
    'acutaspis agavis': {
        'comun': 'Escama armada',
        'cientifico': 'Acutaspis agavis',
        'descripcion': 'Pequeño insecto con cubierta protectora dura. Se adhiere a las hojas y succiona savia, causando amarillamiento.',
        'prevencion': ['Revisar envés de las hojas', 'Evitar estrés hídrico', 'Mantener plantas bien nutridas', 'Podar hojas severamente infestadas'],
        'tratamiento': ['Aceite mineral', 'Insecticidas sistémicos', 'Control biológico con avispas parasitoides']
    }
}

# ============================================
# INICIALIZAR ESTADO DE LA SESIÓN
# ============================================
if "umbral_confianza" not in st.session_state:
    st.session_state.umbral_confianza = 0.15
if "historial_detecciones" not in st.session_state:
    st.session_state.historial_detecciones = []

# ============================================
# BARRA LATERAL (MENÚ)
# ============================================
with st.sidebar:
    st.title("🌵 METL")
    st.caption("Sistema de Detección de Plagas")
    
    opcion = st.radio(
        "Selecciona una opción:",
        ["Inicio", "Detector de Plagas", "Información de Plagas"],
        index=0
    )
    
    st.divider()
    
    nombre_sel = st.session_state.get('selector_modelo')
    if nombre_sel and nombre_sel in MODELOS_DISPONIBLES:
        info_sel = MODELOS_DISPONIBLES[nombre_sel]
        metricas_sel = leer_metricas_reporte(info_sel['reporte'])
        
        lineas_info = [
            "### 📊 Información del Modelo",
            f"- **Modelo:** {nombre_sel}",
            f"- **Tarea:** {info_sel['tipo']}",
            f"- **Parámetros:** {info_sel['params']}",
            "- **Imágenes:** 6,000+",
            "- **Clases:** 9 plagas",
            "- **Épocas:** 150",
            "- **GPU:** RTX 4050",
        ]
        
        if 'map50' in metricas_sel:
            lineas_info.append(f"- **mAP50:** {metricas_sel['map50'] * 100:.2f}%")
        if 'map50_95' in metricas_sel:
            lineas_info.append(f"- **mAP50-95:** {metricas_sel['map50_95'] * 100:.2f}%")
        if 'precision' in metricas_sel:
            lineas_info.append(f"- **Precision:** {metricas_sel['precision'] * 100:.2f}%")
        if 'recall' in metricas_sel:
            lineas_info.append(f"- **Recall:** {metricas_sel['recall'] * 100:.2f}%")
            
        st.markdown("\n".join(lineas_info))
        st.divider()

    st.markdown("""
    ### Desarrollado por
    **YIRO_LOST**
    Metl - Náhuatl: Maguey/Agave
    """)

# ============================================
# PÁGINA DE INICIO
# ============================================
if opcion == "Inicio":
    st.title("Arquitectura Cloud-Based para el Reconocimiento Automatizado de Metl")
    st.markdown(f"""
    ### Bienvenido al Sistema de Detección con IA
    
    **METL** (del náhuatl *metl* = maguey/agave) es una plataforma que utiliza **Inteligencia Artificial con YOLOv8** para detectar automáticamente la presencia de **9 plagas diferentes** que afectan el cultivo del agave.

    ---
    
    #### ¿Qué puedes hacer aquí?
    | Función | Descripción |
    |---------|-------------|
    | 🔍 Detector | Sube imágenes y detecta plagas con YOLOv8n, YOLOv8s o YOLOv8m |
    | 📚 Información | Conoce las 9 plagas en detalle |

    ---
    
    #### Modelos Disponibles
    | Modelo | Tipo | Épocas | Parámetros |
    |--------|------|--------|------------|
    | YOLOv8n (Nano) | Detección | 150 | 3.2M |
    | YOLOv8s (Small) | Detección | 150 | 11.2M |
    | YOLOv8m (Medium) | Detección | 150 | 25.9M |

    ---
    
    #### ¿Por qué es importante?
    - Las plagas causan hasta 80% de pérdida en cultivos de agave
    - La detección temprana reduce pérdidas en 70%
    - Nuestro sistema cuenta con 3 modelos optimizados entrenados con 150 épocas

    ---
    
    #### ¡Comienza ahora!
    Selecciona **"Detector de Plagas"** en el menú lateral.
    """)
    
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/1/1a/Scyphophorus_acupunctatus.jpg/640px-Scyphophorus_acupunctatus.jpg",
             caption="Scyphophorus acupunctatus - Picudo del Agave", use_container_width=True)

# ============================================
# PÁGINA DEL DETECTOR
# ============================================
elif opcion == "Detector de Plagas":
    st.title("🔍 METL - Detector de Plagas")
    st.markdown("""
    ### Sistema de Detección con Inteligencia Artificial
    Selecciona el modelo deseado y sube una imagen para detectar si hay presencia de alguna de las 9 plagas del agave.
    """)
    
    st.divider()
    
    # SELECTOR DE MODELOS
    st.subheader("🤖 Selecciona el Modelo")
    st.selectbox(
        "Modelo disponible:",
        options=["⚠️ Selecciona un modelo..."] + list(MODELOS_DISPONIBLES.keys()),
        index=0,
        key='selector_modelo',
        help="Selecciona el modelo que deseas usar: Nano (rápido), Small (balanceado) o Medium (preciso)"
    )
    
    nombre, info, modelo, metricas = obtener_modelo_actual()
    
    if nombre and modelo is None:
        st.error(f"❌ No se encontró el archivo del modelo `{nombre}`. Verifica que exista: `{info['peso']}`")
    elif modelo is not None:
        st.success(f"✅ Modelo cargado: `{nombre}` · Tarea: `{info['tipo']}`")
    else:
        st.info("👆 Selecciona el modelo para comenzar a detectar.")

    # DETECTOR
    if modelo is not None:
        st.divider()
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📤 Subir Imagen")
            archivo = st.file_uploader("Selecciona una imagen", type=['jpg', 'png', 'jpeg'])
            
            if archivo:
                imagen = Image.open(archivo)
                st.image(imagen, caption="Imagen original", use_container_width=True)
        
        with col2:
            st.subheader("🎯 Resultado")
            
            if archivo:
                umbral_confianza = st.slider(
                    "📊 Umbral de confianza (confianza mínima para detectar)",
                    min_value=0.01,
                    max_value=1.0,
                    value=st.session_state.umbral_confianza,
                    step=0.01,
                    help="Valores bajos detectan más plagas (incluyendo falsos positivos). Valores altos solo detectan plagas con alta confianza."
                )
                st.session_state.umbral_confianza = umbral_confianza
                st.info(f"🎯 Umbral actual: {umbral_confianza:.2%}")
                
                if st.button("🔍 Detectar Plaga", type="primary", use_container_width=True):
                    with st.spinner(f"Analizando imagen con IA - {nombre}..."):
                        resultados = modelo.predict(imagen, conf=umbral_confianza, save=False)
                        imagen_detectada = resultados[0].plot()
                        num_detecciones = len(resultados[0].boxes)
                        
                        st.image(imagen_detectada, caption="Detección completada", use_container_width=True)
                        
                        if num_detecciones > 0:
                            st.success("✅ ¡PLAGA(S) DETECTADA(S)!")
                            st.info(f"Se encontraron {num_detecciones} plaga(s) del agave con confianza ≥ {umbral_confianza:.2%}.")
                            
                            clases_names = modelo.names
                            plagas_detectadas = {}
                            
                            for box in resultados[0].boxes:
                                clase_id = int(box.cls[0])
                                clase_nombre_cientifico = clases_names[clase_id]
                                confianza = box.conf[0].item() * 100
                                
                                clase_nombre_cientifico_lower = clase_nombre_cientifico.lower().replace('_', ' ')
                                
                                if clase_nombre_cientifico_lower in NOMBRES_PLAGAS:
                                    nombre_comun = NOMBRES_PLAGAS[clase_nombre_cientifico_lower]['comun']
                                    nombre_cientifico = NOMBRES_PLAGAS[clase_nombre_cientifico_lower]['cientifico']
                                else:
                                    nombre_comun = clase_nombre_cientifico
                                    nombre_cientifico = clase_nombre_cientifico
                                
                                if nombre_comun not in plagas_detectadas:
                                    plagas_detectadas[nombre_comun] = {
                                        'cientifico': nombre_cientifico,
                                        'confianza': confianza
                                    }
                            
                            if plagas_detectadas:
                                st.write("**Plagas detectadas:**")
                                for plaga_comun, info_plaga in plagas_detectadas.items():
                                    st.markdown(f"""
                                    - **{plaga_comun}** ({info_plaga['cientifico']}) — Confianza: {info_plaga['confianza']:.2f}%
                                    """)
                                    
                                    st.session_state.historial_detecciones.append({
                                        'fecha': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                        'modelo': nombre,
                                        'plaga': plaga_comun,
                                        'confianza': info_plaga['confianza']
                                    })
                                    
                                    if plaga_comun in [p['comun'] for p in NOMBRES_PLAGAS.values()]:
                                        for key, val in NOMBRES_PLAGAS.items():
                                            if val['comun'] == plaga_comun:
                                                st.warning(f"⚠️ **Recomendación para {plaga_comun}:** {val['tratamiento'][0]}")
                                                break
                        else:
                            st.info(f"✅ No se detectó ninguna plaga con confianza ≥ {umbral_confianza:.2%}.")
                            st.warning("""
                            💡 Consejo:
                            - Baja el umbral de confianza para detectar más plagas (puede haber falsos positivos)
                            - Sube una imagen de mejor calidad o más cercana
                            """)
            else:
                st.warning("📤 Sube una imagen para comenzar")
        
        st.divider()
        
        # MÉTRICAS
        st.subheader(f"📊 Métricas del modelo en validación")
        p = metricas.get('precision')
        r = metricas.get('recall')
        f1 = (2 * p * r / (p + r)) if (p and r) else None
        map50 = metricas.get('map50')
        
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        with col_m1:
            st.metric("F1 Score", formato_pct(f1))
        with col_m2:
            st.metric("mAP@50 (Box)", formato_pct(map50))
        with col_m3:
            st.metric("Recall", formato_pct(r))
        with col_m4:
            st.metric("Precision", formato_pct(p))
            
        st.warning("""
        ⚠️ Recomendación:
        Revisa la planta inmediatamente y considera aplicar tratamiento.
        """)
        
        st.divider()
        st.markdown(f"""
        <small>
        Nota: El modelo {nombre} fue entrenado con 6,000+ imágenes de 9 plagas diferentes durante 150 épocas usando {info['tipo']}.
        Los resultados pueden variar según la calidad de la imagen.
        </small>
        """, unsafe_allow_html=True)

# ============================================
# PÁGINA DE INFORMACIÓN DE PLAGAS
# ============================================
elif opcion == "Información de Plagas":
    st.title("📚 METL - Información de las 9 Plagas")
    st.markdown("""
    ### Conoce las plagas que detecta nuestro sistema
    Selecciona una plaga para ver información detallada sobre descripción, prevención y tratamiento.
    """)
    
    st.divider()
    
    pestanas = st.tabs([
        "Picudo del agave",
        "Escarabajo funerario",
        "Escarabajo rinoceronte",
        "Gusano del maguey",
        "Barrenador de pencas",
        "Gallina ciega",
        "Piojo harinoso",
        "Rata de campo",
        "Escama armada"
    ])
    
    with pestanas[0]:
        st.subheader("Picudo del agave")
        st.markdown(f"**{NOMBRES_PLAGAS['scyphophorus']['cientifico']}**")
        st.markdown(NOMBRES_PLAGAS['scyphophorus']['descripcion'])
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Prevención:**")
            for prev in NOMBRES_PLAGAS['scyphophorus']['prevencion']:
                st.write(f"- {prev}")
        with col2:
            st.markdown("**Tratamiento:**")
            for trat in NOMBRES_PLAGAS['scyphophorus']['tratamiento']:
                st.write(f"- {trat}")

    with pestanas[1]:
        st.subheader("Escarabajo funerario o cerambícido del agave")
        st.markdown(f"**{NOMBRES_PLAGAS['acanthoderes funeraria']['cientifico']}**")
        st.markdown(NOMBRES_PLAGAS['acanthoderes funeraria']['descripcion'])
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Prevención:**")
            for prev in NOMBRES_PLAGAS['acanthoderes funeraria']['prevencion']:
                st.write(f"- {prev}")
        with col2:
            st.markdown("**Tratamiento:**")
            for trat in NOMBRES_PLAGAS['acanthoderes funeraria']['tratamiento']:
                st.write(f"- {trat}")

    with pestanas[2]:
        st.subheader("Escarabajo rinoceronte o rondón")
        st.markdown(f"**{NOMBRES_PLAGAS['strategus aloeus']['cientifico']}**")
        st.markdown(NOMBRES_PLAGAS['strategus aloeus']['descripcion'])
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Prevención:**")
            for prev in NOMBRES_PLAGAS['strategus aloeus']['prevencion']:
                st.write(f"- {prev}")
        with col2:
            st.markdown("**Tratamiento:**")
            for trat in NOMBRES_PLAGAS['strategus aloeus']['tratamiento']:
                st.write(f"- {trat}")

    with pestanas[3]:
        st.subheader("Gusano del maguey")
        st.markdown(f"**{NOMBRES_PLAGAS['aegiale hesperiaris']['cientifico']}**")
        st.markdown(NOMBRES_PLAGAS['aegiale hesperiaris']['descripcion'])
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Prevención:**")
            for prev in NOMBRES_PLAGAS['aegiale hesperiaris']['prevencion']:
                st.write(f"- {prev}")
        with col2:
            st.markdown("**Tratamiento:**")
            for trat in NOMBRES_PLAGAS['aegiale hesperiaris']['tratamiento']:
                st.write(f"- {trat}")

    with pestanas[4]:
        st.subheader("Barrenador de pencas del agave")
        st.markdown(f"**{NOMBRES_PLAGAS['agathymus rethan']['cientifico']}**")
        st.markdown(NOMBRES_PLAGAS['agathymus rethan']['descripcion'])
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Prevención:**")
            for prev in NOMBRES_PLAGAS['agathymus rethan']['prevencion']:
                st.write(f"- {prev}")
        with col2:
            st.markdown("**Tratamiento:**")
            for trat in NOMBRES_PLAGAS['agathymus rethan']['tratamiento']:
                st.write(f"- {trat}")

    with pestanas[5]:
        st.subheader("Gallina ciega")
        st.markdown(f"**{NOMBRES_PLAGAS['phyllophaga sp']['cientifico']}**")
        st.markdown(NOMBRES_PLAGAS['phyllophaga sp']['descripcion'])
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Prevención:**")
            for prev in NOMBRES_PLAGAS['phyllophaga sp']['prevencion']:
                st.write(f"- {prev}")
        with col2:
            st.markdown("**Tratamiento:**")
            for trat in NOMBRES_PLAGAS['phyllophaga sp']['tratamiento']:
                st.write(f"- {trat}")

    with pestanas[6]:
        st.subheader("Piojo harinoso")
        st.markdown(f"**{NOMBRES_PLAGAS['pseudococcus agavis']['cientifico']}**")
        st.markdown(NOMBRES_PLAGAS['pseudococcus agavis']['descripcion'])
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Prevención:**")
            for prev in NOMBRES_PLAGAS['pseudococcus agavis']['prevencion']:
                st.write(f"- {prev}")
        with col2:
            st.markdown("**Tratamiento:**")
            for trat in NOMBRES_PLAGAS['pseudococcus agavis']['tratamiento']:
                st.write(f"- {trat}")

    with pestanas[7]:
        st.subheader("Rata de campo")
        st.markdown(f"**{NOMBRES_PLAGAS['sigmodon mascotensis']['cientifico']}**")
        st.markdown(NOMBRES_PLAGAS['sigmodon mascotensis']['descripcion'])
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Prevención:**")
            for prev in NOMBRES_PLAGAS['sigmodon mascotensis']['prevencion']:
                st.write(f"- {prev}")
        with col2:
            st.markdown("**Tratamiento:**")
            for trat in NOMBRES_PLAGAS['sigmodon mascotensis']['tratamiento']:
                st.write(f"- {trat}")

    with pestanas[8]:
        st.subheader("Escama armada")
        st.markdown(f"**{NOMBRES_PLAGAS['acutaspis agavis']['cientifico']}**")
        st.markdown(NOMBRES_PLAGAS['acutaspis agavis']['descripcion'])
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Prevención:**")
            for prev in NOMBRES_PLAGAS['acutaspis agavis']['prevencion']:
                st.write(f"- {prev}")
        with col2:
            st.markdown("**Tratamiento:**")
            for trat in NOMBRES_PLAGAS['acutaspis agavis']['tratamiento']:
                st.write(f"- {trat}")