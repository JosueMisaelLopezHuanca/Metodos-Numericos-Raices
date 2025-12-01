import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sympy as sp

# Configuración de la página
st.set_page_config(page_title="Desafío Raíces Numéricas", layout="wide", page_icon="🏆")

st.title("🧮 Solucionador Completo: Excel + Comparativa")

# --- BASE DE DATOS DE EJERCICIOS ---
ejercicios_db = {
    "Personalizado": {"eq": "", "a": 0.0, "b": 1.0, "x0": 0.5},
    "Ejercicio 1": {
        "desc": "x^3 - e^(0.8x) = 20",
        "eq": "x**3 - exp(0.8*x) - 20", 
        "a": 0.0, "b": 5.0, "x0": 4.0
    },
    "Ejercicio 2": {
        "desc": "3sin(0.5x) - 0.5x + 2 = 0",
        "eq": "3*sin(0.5*x) - 0.5*x + 2", 
        "a": -10.0, "b": 10.0, "x0": 2.0
    },
    "Ejercicio 3": {
        "desc": "x^3 - x^2*e^(-0.5x) - 3x = -1",
        "eq": "x**3 - (x**2)*exp(-0.5*x) - 3*x + 1", 
        "a": -2.0, "b": 2.0, "x0": 0.5
    },
    "Ejercicio 4": {
        "desc": "cos^2(x) - 0.5xe^(0.3x) + 5 = 0",
        "eq": "(cos(x))**2 - 0.5*x*exp(0.3*x) + 5", 
        "a": 0.0, "b": 10.0, "x0": 5.0
    }
}

# --- SIDEBAR ---
st.sidebar.header("1. Configuración")
seleccion = st.sidebar.selectbox("Seleccione Ejercicio:", list(ejercicios_db.keys()), index=1)
datos_ej = ejercicios_db[seleccion]
ec_input = st.sidebar.text_input("Función f(x) = 0:", value=datos_ej["eq"])

st.sidebar.markdown("---")
st.sidebar.header("2. Parámetros")
col1, col2 = st.sidebar.columns(2)
a_val = col1.number_input("Bisección: a", value=datos_ej["a"])
b_val = col2.number_input("Bisección: b", value=datos_ej["b"])
x0_val = st.sidebar.number_input("Newton/Secante: x0", value=datos_ej["x0"])
x1_val = st.sidebar.number_input("Secante: x1", value=datos_ej["x0"] + 1.0)

tol = st.sidebar.number_input("Tolerancia", value=0.0001, format="%.6f")
max_iter = st.sidebar.number_input("Máx. Iteraciones", value=50)

# --- PROCESAMIENTO ---
x = sp.symbols('x')
try:
    funcion_expr = sp.sympify(ec_input)
    funcion_lamb = sp.lambdify(x, funcion_expr, "numpy")
    derivada_expr = sp.diff(funcion_expr, x)
    derivada_lamb = sp.lambdify(x, derivada_expr, "numpy")
except:
    st.error("❌ Error de sintaxis.")
    st.stop()

# --- FUNCIONES (Tablas Personalizadas) ---
def biseccion(f, a, b, tol, max_iter):
    if f(a) * f(b) >= 0: return None, "Falla: f(a)*f(b) >= 0"
    data = []
    xr = a
    for i in range(max_iter):
        xr_old = xr
        xr = (a + b) / 2
        ea = abs((xr - xr_old) / xr) * 100 if xr != 0 and i > 0 else 100
        data.append([i+1, a, b, xr, f(a), f(b), f(xr), ea])
        if abs(f(xr)) < tol or ea < tol: break
        if f(a) * f(xr) < 0: b = xr
        else: a = xr
    cols = ["Iter", "a", "b", "c", "f(a)", "f(b)", "f(c)", "Error %"]
    return pd.DataFrame(data, columns=cols), xr

def newton(f, df, x0, tol, max_iter):
    data = []
    xi = x0
    for i in range(max_iter):
        f_xi = f(xi)
        df_xi = df(xi)
        if df_xi == 0: return None, "Derivada 0"
        xi_next = xi - (f_xi / df_xi)
        ea = abs((xi_next - xi) / xi_next) * 100 if xi_next != 0 else 100
        data.append([i+1, xi, f_xi, df_xi, xi_next, ea])
        if abs(f(xi_next)) < tol or ea < tol: 
            xi = xi_next
            break
        xi = xi_next
    cols = ["Iter", "xi", "f(xi)", "f'(xi)", "xi+1", "Error %"]
    return pd.DataFrame(data, columns=cols), xi

def secante(f, x0, x1, tol, max_iter):
    data = []
    for i in range(max_iter):
        f_x0, f_x1 = f(x0), f(x1)
        if (f_x1 - f_x0) == 0: return None, "División por 0"
        x2 = x1 - (f_x1 * (x0 - x1)) / (f_x0 - f_x1)
        ea = abs((x2 - x1) / x2) * 100 if x2 != 0 else 100
        data.append([i+1, x0, x1, f_x0, f_x1, x2, ea])
        if abs(f(x2)) < tol or ea < tol: 
            x1 = x2
            break
        x0, x1 = x1, x2
    cols = ["Iter", "xi-1", "xi", "f(xi-1)", "f(xi)", "xi+1", "Error %"]
    return pd.DataFrame(data, columns=cols), x1

# --- PESTAÑAS PRINCIPALES ---
tab1, tab2 = st.tabs(["📝 Generar Individual (Excel)", "🏆 Comparativa de Métodos"])

# --- PESTAÑA 1: LO QUE YA TENÍAS ---
with tab1:
    st.markdown("#### Ejecución paso a paso para reporte")
    metodo = st.selectbox("Seleccione el Método:", ["Bisección", "Newton-Raphson", "Secante"])

    if st.button("🚀 Calcular Individual"):
        df, raiz = None, None
        if metodo == "Bisección":
            df, raiz = biseccion(funcion_lamb, a_val, b_val, tol, max_iter)
        elif metodo == "Newton-Raphson":
            df, raiz = newton(funcion_lamb, derivada_lamb, x0_val, tol, max_iter)
        else:
            df, raiz = secante(funcion_lamb, x0_val, x1_val, tol, max_iter)
            
        if df is not None:
            st.success(f"✅ Raíz: **{raiz:.6f}**")
            st.dataframe(df, use_container_width=True)
            
            # Descarga CSV
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Descargar CSV", data=csv, file_name=f"{metodo}.csv", mime="text/csv")
            
            # Gráfico
            st.markdown("---")
            rango = 10
            x_vals = np.linspace(raiz - rango/2, raiz + rango/2, 400)
            y_vals = funcion_lamb(x_vals)
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(x_vals, y_vals, label="f(x)", color="blue")
            ax.axhline(0, color='black', linewidth=1)
            ax.axvline(0, color='black', linewidth=1, linestyle="--")
            ax.scatter([raiz], [0], color='red', s=100, label=f"Raíz: {raiz:.4f}", zorder=5)
            ax.grid(True, linestyle=':', alpha=0.6)
            ax.legend()
            st.pyplot(fig)
        else:
            st.error(f"Error: {raiz}")

# --- PESTAÑA 2: LA QUE FALTABA ---
with tab2:
    st.markdown("#### 🏁 Carrera de Algoritmos")
    st.write("Ejecuta los tres métodos simultáneamente para ver cuál es más rápido y eficiente.")
    
    if st.button("📊 INICIAR COMPARACIÓN"):
        # Corremos los 3
        res_bi, r_bi = biseccion(funcion_lamb, a_val, b_val, tol, max_iter)
        res_nw, r_nw = newton(funcion_lamb, derivada_lamb, x0_val, tol, max_iter)
        res_sc, r_sc = secante(funcion_lamb, x0_val, x1_val, tol, max_iter)
        
        # Armamos tabla resumen
        summary = []
        
        # Bisección
        if res_bi is not None:
            summary.append(["Bisección", len(res_bi), r_bi, res_bi.iloc[-1]["Error %"]])
        else:
            summary.append(["Bisección", "-", "Falló (Intervalo)", "-"])
            
        # Newton
        if res_nw is not None:
            summary.append(["Newton-Raphson", len(res_nw), r_nw, res_nw.iloc[-1]["Error %"]])
        else:
            summary.append(["Newton-Raphson", "-", "Falló (Derivada 0)", "-"])

        # Secante
        if res_sc is not None:
            summary.append(["Secante", len(res_sc), r_sc, res_sc.iloc[-1]["Error %"]])
        else:
            summary.append(["Secante", "-", "Falló (División 0)", "-"])
            
        df_summary = pd.DataFrame(summary, columns=["Método", "Iteraciones", "Raíz Aprox", "Error Final (%)"])
        
        # Mostramos la tabla bonita
        st.table(df_summary)
        
        # Gráfica de barras de iteraciones
        try:
            # Filtramos solo los que funcionaron
            df_valid = df_summary[df_summary["Iteraciones"] != "-"]
            if not df_valid.empty:
                winner = df_valid.sort_values(by="Iteraciones").iloc[0]
                st.success(f"🏆 El ganador es **{winner['Método']}** con solo **{winner['Iteraciones']}** iteraciones.")
                
                # Gráfico de barras comparativo
                fig2, ax2 = plt.subplots(figsize=(8, 3))
                ax2.barh(df_valid["Método"], df_valid["Iteraciones"].astype(int), color=['#ff9999','#66b3ff','#99ff99'])
                ax2.set_xlabel("Número de Iteraciones")
                ax2.set_title("Eficiencia Computacional")
                st.pyplot(fig2)
        except:
            st.warning("No se pudo determinar un ganador.")