import csv
from datetime import datetime
from pathlib import Path
import gradio as gr
import mlflow
import numpy as np
import pandas as pd

COLUMNAS_ENTRADA = [
    "potencia_hp",
    "cilindrada_l",
    "cilindros",
    "consumo_l_100km",
    "emisiones_co2_g_km",
    "dias_stock",
    "descuento_pct",
    "precio_lista_soles",
    "stock_disponible",
]

REGLAS_SEGMENTO = {
    0: {
        "nombre": "Portafolio de Alto Valor y Potencia",
        "descripcion": (
            "Versiones típicamente asociadas a mayor ticket de lista y potencia, "
            "evaluadas según su cobertura en stock, nivel de descuento y disponibilidad."
        ),
        "accion": (
            "Producto/Supply Chain: ajusta pedidos a fábrica según rotación y evita sobre-stock. "
            "Marketing: prioriza propuesta de valor y atributos técnicos antes que rebajas generales."
        ),
    },
    1: {
        "nombre": "Portafolio de Entrada / Compacto",
        "descripcion": (
            "Versiones de ticket más accesible, con necesidad de vigilar cobertura de inventario "
            "y sensibilidad comercial frente al umbral de referencia de ~90 días de stock."
        ),
        "accion": (
            "Producto/Supply Chain: controla reposición cerca del umbral de ~90 días de stock. "
            "Marketing: impulsa financiamiento/cuota accesible y rotación ordenada."
        ),
    },
    2: {
        "nombre": "Portafolio Intermedio con Vigilancia de Stock",
        "descripcion": (
            "Versiones de posicionamiento intermedio donde conviene vigilar la permanencia por encima "
            "de ~90 días para evitar inmovilización de capital."
        ),
        "accion": (
            "Producto/Supply Chain: modera pedidos de reposición en versiones lentas. "
            "Marketing: usa incentivos focalizados sin erosionar margen."
        ),
    },
    3: {
        "nombre": "Portafolio de Alta Rotación / Volumen Operativo",
        "descripcion": (
            "Versiones orientadas a ritmo comercial y disponibilidad operativa, "
            "requiriendo seguimiento continuo de cobertura y salida de inventario."
        ),
        "accion": (
            "Producto/Supply Chain: asegura disponibilidad sin quiebres. "
            "Marketing: sostiene campañas de demanda y conversión."
        ),
    },
}

MODELO_CARGADO = None
ERROR_CARGA_MODELO = None

try:
    MODELO_CARGADO = mlflow.pyfunc.load_model("modelo")
except Exception as exc:
    ERROR_CARGA_MODELO = f"Error al cargar el modelo desde 'modelo': {exc}"


def _registrar_inferencia(
    valores_float: dict,
    resultado_texto: str,
    recomendacion_texto: str,
) -> None:
    ruta_csv = Path("inferencias.csv")
    existe = ruta_csv.exists()
    encabezados = ["timestamp"] + COLUMNAS_ENTRADA + ["resultado", "recomendacion"]
    fila = (
        [datetime.now().isoformat(timespec="seconds")]
        + [valores_float[col] for col in COLUMNAS_ENTRADA]
        + [resultado_texto, recomendacion_texto]
    )
    with open(ruta_csv, mode="a", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        if not existe:
            escritor.writerow(encabezados)
        escritor.writerow(fila)


def predecir(
    potencia_hp,
    cilindrada_l,
    cilindros,
    consumo_l_100km,
    emisiones_co2_g_km,
    dias_stock,
    descuento_pct,
    precio_lista_soles,
    stock_disponible,
):
    entradas_raw = [
        potencia_hp,
        cilindrada_l,
        cilindros,
        consumo_l_100km,
        emisiones_co2_g_km,
        dias_stock,
        descuento_pct,
        precio_lista_soles,
        stock_disponible,
    ]

    try:
        valores_float = {
            col: float(val) for col, val in zip(COLUMNAS_ENTRADA, entradas_raw)
        }
    except (TypeError, ValueError) as exc:
        msg_error = f"Error de entrada: verifique que todos los campos numéricos sean válidos ({exc})."
        return msg_error, "No disponible por error en entradas.", msg_error

    if MODELO_CARGADO is None or ERROR_CARGA_MODELO is not None:
        msg_modelo = ERROR_CARGA_MODELO or "El modelo no está disponible."
        return (
            "No disponible",
            "No se pudo evaluar el perfil porque el modelo no cargó correctamente.",
            msg_modelo,
        )

    try:
        df_entrada = pd.DataFrame(
            [[valores_float[col] for col in COLUMNAS_ENTRADA]],
            columns=COLUMNAS_ENTRADA,
        )
        pred_raw = MODELO_CARGADO.predict(df_entrada)
        segmento_id = int(np.asarray(pred_raw).reshape(-1)[0])
    except Exception as exc:
        msg_pred = f"No fue posible generar la predicción del modelo: {exc}"
        return "Error en predicción", "Revise los valores ingresados y el modelo.", msg_pred

    regla = REGLAS_SEGMENTO.get(
        segmento_id,
        {
            "nombre": f"Segmento {segmento_id}",
            "descripcion": "Segmento asignado por el modelo de clustering.",
            "accion": "Revisar indicadores de inventario, descuento y rotación para definir acción.",
        },
    )

    resultado_texto = f"Segmento {segmento_id} — {regla['nombre']}"
    descripcion_texto = regla["descripcion"]
    recomendacion_texto = regla["accion"]

    if valores_float["descuento_pct"] >= 0.15 or valores_float["dias_stock"] >= 120:
        recomendacion_texto = (
            f"{recomendacion_texto} | ALERTA: Revisar presión de margen / sobre-permanencia de inventario."
        )

    try:
        _registrar_inferencia(valores_float, resultado_texto, recomendacion_texto)
    except Exception as exc:
        recomendacion_texto = (
            f"{recomendacion_texto} | Aviso al registrar en inferencias.csv: {exc}"
        )

    return resultado_texto, descripcion_texto, recomendacion_texto


with gr.Blocks(title="Inchcape Perú — Segmentación Inteligente de Portafolio Automotor") as demo:
    gr.Markdown("# Inchcape Perú — Segmentación Inteligente de Portafolio Automotor")
    gr.Markdown(
        "Asigna el segmento de portafolio (0 a 3) y sugiere acciones operativas para "
        "Producto/Supply Chain y Marketing a partir de variables técnicas y comerciales de la versión."
    )

    with gr.Row():
        with gr.Column():
            inp_potencia_hp = gr.Number(label="Potencia (HP)", value=114.86)
            inp_cilindrada_l = gr.Number(label="Cilindrada (L)", value=1.5)
            inp_cilindros = gr.Number(label="Cilindros", value=4.0)
            inp_consumo_l_100km = gr.Number(label="Consumo (L/100 km)", value=7.84)
            inp_emisiones_co2_g_km = gr.Number(label="Emisiones CO2 (g/km)", value=168.23)

        with gr.Column():
            inp_dias_stock = gr.Number(label="Días en stock promedio", value=89.39)
            inp_descuento_pct = gr.Number(
                label="Descuento promedio (proporción, ej. 0.06)", value=0.06
            )
            inp_precio_lista_soles = gr.Number(label="Precio de lista (S/)", value=91647.21)
            inp_stock_disponible = gr.Number(label="Stock disponible (unidades)", value=22.29)
            btn_predecir = gr.Button("Evaluar versión", variant="primary")

    with gr.Column():
        out_segmento = gr.Textbox(label="Segmento asignado (número y nombre de negocio)")
        out_descripcion = gr.Textbox(label="Descripción del perfil", lines=2)
        out_recomendacion = gr.Textbox(
            label="Recomendación de acción (Producto/Supply Chain y Marketing)", lines=3
        )

    btn_predecir.click(
        fn=predecir,
        inputs=[
            inp_potencia_hp,
            inp_cilindrada_l,
            inp_cilindros,
            inp_consumo_l_100km,
            inp_emisiones_co2_g_km,
            inp_dias_stock,
            inp_descuento_pct,
            inp_precio_lista_soles,
            inp_stock_disponible,
        ],
        outputs=[out_segmento, out_descripcion, out_recomendacion],
        api_name="predecir",
    )

app = demo

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860)