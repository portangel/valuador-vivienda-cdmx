import streamlit as st
import pandas as pd
import joblib
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import gdown
st.set_page_config(page_title="Dashboard Valuador Inmobiliario CDMX", layout="wide")

st.title('🏠 Dashboard Valuador Inteligente de Vivienda CDMX')
st.write('Estimación de precios y proyección de plusvalía utilizando Machine Learning, datos demográficos (INEGI) y el Índice SHF.')

@st.cache_resource
def load_model():
    # Intentar cargar desde Drive primero, luego local, y si no, descargar con gdown
    drive_path = '/content/drive/MyDrive/PROYECTO_FINAL_FAD_PI/modelo_vivienda.pkl'
    local_path = 'modelo_vivienda.pkl'
    file_id = '1kjqCFgpUeVnIgdaXSpXQVWQNaihMYj7g'

    if os.path.exists(drive_path):
        return joblib.load(drive_path)
    elif os.path.exists(local_path):
        return joblib.load(local_path)
    else:
        with st.spinner("Descargando modelo entrenado (83 MB)..."):
            gdown.download(id=file_id, output=local_path, quiet=False)
        if os.path.exists(local_path):
            return joblib.load(local_path)
        return None
model = load_model()
if model is None:
    st.error("No se encontró el archivo modelo_vivienda.pkl.")
    st.stop()

# --- Estado para Casos de Uso Rápidos ---
if 'prop_type' not in st.session_state: st.session_state.prop_type = 'apartment'
if 'place' not in st.session_state: st.session_state.place = 'BenitoJuarez'
if 'sup_tot' not in st.session_state: st.session_state.sup_tot = 85
if 'sup_cov' not in st.session_state: st.session_state.sup_cov = 85
if 'lat' not in st.session_state: st.session_state.lat = 19.37
if 'lon' not in st.session_state: st.session_state.lon = -99.16
if 'pobtot' not in st.session_state: st.session_state.pobtot = 434153
if 'vivpar' not in st.session_state: st.session_state.vivpar = 161150
if 'vph_autom' not in st.session_state: st.session_state.vph_autom = 117981
if 'vph_inter' not in st.session_state: st.session_state.vph_inter = 161786
if 'indice' not in st.session_state: st.session_state.indice = 182.84

def load_case(case_num):
    if case_num == 1:
        st.session_state.prop_type, st.session_state.place, st.session_state.sup_tot, st.session_state.sup_cov, st.session_state.lat, st.session_state.lon = 'apartment', 'BenitoJuarez', 85, 85, 19.37, -99.16
        st.session_state.pobtot, st.session_state.vivpar, st.session_state.vph_autom, st.session_state.vph_inter, st.session_state.indice = 434153, 161150, 117981, 161786, 182.84
    elif case_num == 2:
        st.session_state.prop_type, st.session_state.place, st.session_state.sup_tot, st.session_state.sup_cov, st.session_state.lat, st.session_state.lon = 'house', 'Coyoacan', 220, 190, 19.34, -99.16
        st.session_state.pobtot, st.session_state.vivpar, st.session_state.vph_autom, st.session_state.vph_inter, st.session_state.indice = 614447, 182787, 109429, 157908, 178.00
    elif case_num == 3:
        st.session_state.prop_type, st.session_state.place, st.session_state.sup_tot, st.session_state.sup_cov, st.session_state.lat, st.session_state.lon = 'apartment', 'MiguelHidalgo', 130, 130, 19.43, -99.20
        st.session_state.pobtot, st.session_state.vivpar, st.session_state.vph_autom, st.session_state.vph_inter, st.session_state.indice = 414470, 123167, 83032, 124777, 183.45

# --- Barra Lateral ---
st.sidebar.header('⚡ Casos de Uso Rápidos')
col_a, col_b, col_c = st.sidebar.columns(3)
with col_a: st.button("Caso 1", on_click=load_case, args=(1,))
with col_b: st.button("Caso 2", on_click=load_case, args=(2,))
with col_c: st.button("Caso 3", on_click=load_case, args=(3,))

st.sidebar.header('Características del Inmueble')
prop_type = st.sidebar.selectbox('Tipo', ['apartment', 'house'], index=['apartment', 'house'].index(st.session_state.prop_type))
place = st.sidebar.selectbox('Alcaldía', ['AlvaroObregon', 'Azcapotzalco', 'BenitoJuarez', 'Coyoacan', 'Cuajimalpa', 'Cuauhtemoc', 'GustavoAMadero', 'Iztacalco', 'Iztapalapa', 'MagdalenaContreras', 'MiguelHidalgo', 'MilpaAlta', 'Tlahuac', 'Tlalpan', 'VenustianoCarranza', 'Xochimilco'], index=['AlvaroObregon', 'Azcapotzalco', 'BenitoJuarez', 'Coyoacan', 'Cuajimalpa', 'Cuauhtemoc', 'GustavoAMadero', 'Iztacalco', 'Iztapalapa', 'MagdalenaContreras', 'MiguelHidalgo', 'MilpaAlta', 'Tlahuac', 'Tlalpan', 'VenustianoCarranza', 'Xochimilco'].index(st.session_state.place))
sup_tot = st.sidebar.number_input('Superficie Total (m2)', min_value=20, max_value=2000, value=st.session_state.sup_tot)
sup_cov = st.sidebar.number_input('Superficie Cubierta (m2)', min_value=20, max_value=int(sup_tot), value=min(st.session_state.sup_cov, sup_tot)) # Validación sup_cov <= sup_tot
lat = st.sidebar.number_input('Latitud (Aprox)', value=st.session_state.lat, format="%.4f")
lon = st.sidebar.number_input('Longitud (Aprox)', value=st.session_state.lon, format="%.4f")

st.sidebar.markdown('---')
st.sidebar.write("Datos macroeconómicos (Ajustables)")
indice = st.sidebar.number_input('Índice SHF actual', value=st.session_state.indice)
pobtot = st.sidebar.number_input('Población de Alcaldía', value=st.session_state.pobtot)
vivpar = st.sidebar.number_input('Viviendas Particulares', value=st.session_state.vivpar)
vph_autom = st.sidebar.number_input('Viviendas con Auto', value=st.session_state.vph_autom)
vph_inter = st.sidebar.number_input('Viviendas con Internet', value=st.session_state.vph_inter)

# --- Main Content ---
input_data = pd.DataFrame([{
    'property_type': prop_type, 'places': place, 'surface_total_in_m2': sup_tot,
    'surface_covered_in_m2': sup_cov, 'lat': lat, 'lon': lon,
    'POBTOT': pobtot, 'VIVPAR_HAB': vivpar, 'VPH_AUTOM': vph_autom,
    'VPH_INTER': vph_inter, 'Indice': indice
}])

precio_pred = model.predict(input_data)[0]
precio_m2 = precio_pred / sup_tot
tasa_anual = 0.085 # 8.5% histórico
p_1y = precio_pred * (1 + tasa_anual)
p_3y = precio_pred * (1 + tasa_anual)**3

st.subheader("Resultados de Valuación")
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric(label="Precio Estimado", value=f"${precio_pred:,.0f} MXN")
with col2:
    st.metric(label="Precio por m²", value=f"${precio_m2:,.0f} MXN/m²")
with col3:
    st.metric(label="Proyección (1 Año)", value=f"${p_1y:,.0f} MXN", delta="+8.5%")
with col4:
    st.metric(label="Proyección (3 Años)", value=f"${p_3y:,.0f} MXN", delta=f"+{((1+tasa_anual)**3 - 1)*100:.1f}%")

st.markdown('---')

# --- Tabs Visuales ---
tab1, tab2 = st.tabs(["📈 Proyección de Plusvalía", "📊 Comparativa de Mercado"])

with tab1:
    st.write("Curva de apreciación estimada (basada en el Índice SHF Histórico - 8.5% anual)")
    anios = [0, 1, 2, 3]
    valores = [precio_pred * (1 + tasa_anual)**a for a in anios]
    
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(anios, valores, marker='o', linestyle='-', color='#1f77b4', linewidth=2, markersize=8)
    ax.fill_between(anios, valores, alpha=0.2, color='#1f77b4')
    ax.set_xticks(anios)
    ax.set_xticklabels(['Actual', 'Año 1', 'Año 2', 'Año 3'])
    ax.set_ylabel('Valor Estimado (MXN)')
    ax.set_title('Proyección del Valor de la Propiedad a 3 Años')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "${:,}".format(int(x))))
    plt.grid(True, linestyle='--', alpha=0.6)
    st.pyplot(fig)

with tab2:
    st.write(f"Comparativa de tu inmueble ({prop_type}) contra referencias simuladas en {place}")
    # Simulamos una distribución para la alcaldía elegida alrededor del valor predicho para dar contexto visual
    np.random.seed(42)
    median_ref = precio_pred * 0.95 # Asumimos que la predicción está un 5% por encima de la mediana simulada
    dist_precios = np.random.lognormal(mean=np.log(median_ref), sigma=0.4, size=1000)
    
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    sns.histplot(dist_precios, kde=True, color='lightgray', ax=ax2)
    ax2.axvline(median_ref, color='blue', linestyle='dashed', linewidth=2, label=f'Mediana {place}')
    ax2.axvline(precio_pred, color='red', linestyle='solid', linewidth=3, label='Tu Inmueble')
    
    ax2.set_xlim(0, max(precio_pred * 2, np.percentile(dist_precios, 95)))
    ax2.set_xlabel('Precio (MXN)')
    ax2.set_ylabel('Frecuencia')
    ax2.set_title(f'Distribución de Precios Simulada en {place}')
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "${:,.0f}M".format(x/1e6)))
    ax2.legend()
    st.pyplot(fig2)
