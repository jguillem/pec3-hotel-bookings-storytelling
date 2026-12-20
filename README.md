# PEC 3 — Data Storytelling: La Paradoja de las Cancelaciones Hoteleras

**Asignatura:** M2.859 — Visualización de datos (Universitat Oberta de Catalunya, UOC)  
**Autor:** Jordi Guillem Fragoso  
**Repositorio:** https://github.com/jguillem/pec3-hotel-bookings-storytelling  
**Visualización interactiva (GitHub Pages):** https://jguillem.github.io/pec3-hotel-bookings-storytelling/

---

## Resumen del proyecto

Este repositorio contiene el análisis visual reproducible, el storytelling interactivo, la memoria en PDF y el guion de presentación de la PEC 3 a partir del conjunto de datos `hotel_bookings.csv` (Antonio, de Almeida & Nunes, 2019; 119.390 reservas originales → 117.395 reservas válidas tras limpieza en dos hoteles de Portugal, 2015–2017).

### Hallazgo principal (*Big Idea*)
El aparente «problema del cliente portugués» (58,1% de cancelaciones en `PRT` frente al 23,8% internacional) está fuertemente distorsionado por un artefacto operativo: **14.586 reservas `Non Refund` con una tasa de cancelación del 99,4%**, de las cuales el **97,2%** están etiquetadas como `PRT` y el **92,9%** son filas exactamente duplicadas (bloques de `Groups` y `Offline TA/TO`). Al aislar este artefacto y analizar las **102.647 reservas reales sin depósito (`No Deposit`)**, emerge la verdadera fuga de ingresos: **`Online TA` concentra el 77,9% (10,20 M€)** de los ingresos brutos cancelados, vendiendo al mismo precio medio que `Direct` (~118 €/noche) pero cancelando **2,4 veces más** (36,9% vs. 15,3%), con picos del **74,9%** en reservas de >180 días sin peticiones especiales y del **56%** de la pérdida anual del Resort concentrada solo en julio y agosto.

---

## Estructura del repositorio

```text
.
├── index.html                                   # Visualización web interactiva (storytelling en 6 actos + simulador)
├── Jordi_Guillem_Fragoso_PEC3_Memoria_Storytelling_Hotel_Bookings.pdf # Memoria completa de entrega (incluye URL, tabla de insights y declaración de IA)
├── README.md                                    # Documentación del repositorio
└── codigo/
    ├── analisis_hotel_bookings.py               # Script Python reproducible (replica hotel_bookings.R + análisis forense)
    ├── analisis_hotel_bookings.ipynb            # Notebook Jupyter documentado con preguntas iniciales y tabla de insights
    ├── story_data.json                          # Agregados verificados que alimentan el storytelling
    └── figuras/                                 # Gráficos en alta resolución (300 DPI)
        ├── fig0_exploracion_base_r.png
        ├── fig1_espejismo_non_refund.png
        ├── fig2_fuga_online_ta.png
        ├── fig3_heatmap_riesgo_ota.png
        └── fig4_estacionalidad_asimetrica.png
```

## Cómo reproducir el análisis y abrir la visualización

1. **Ver el storytelling interactivo:** abre `index.html` directamente en cualquier navegador moderno (o accede mediante GitHub Pages una vez activado en *Settings → Pages → main / root*).
2. **Reproducir el análisis en Python:**
   ```bash
   pip install pandas numpy scipy matplotlib
   python codigo/analisis_hotel_bookings.py
   ```
   *(El script busca automáticamente `hotel_bookings.csv` en `../apuntes/` o en `codigo/`).*
