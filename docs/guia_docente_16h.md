# Guía Docente (16 h) — Materiales, Fugas Químicas e Incertidumbre Conformal

**Autor:** Alejandro Montejo de Luna  
**Nivel:** FP Superior en IA y Big Data (Módulos 5072/5074/5075), Máster en Ciencia de Datos / Scientific ML y formación ejecutiva en I+D basada en datos.  
**Dataset real:** UCI #464 *Superconductivty Data* (NIMS SuperCon, Hamidieh 2018, `CC BY 4.0`, `0` filas sintéticas).

## Objetivos de aprendizaje
1. Auditar duplicados exactos, **colisiones estequiométricas proporcionales** (`C`/`C60`) y dispersión por polimorfismo/presión antes de entrenar modelos.
2. Cuantificar la **escalera de fugas**: split aleatorio en bruto vs deduplicado por fórmula vs partición agrupada por sistema químico (`chem_system`).
3. Diagnosticar el colapso **Leave-One-Family-Out (`R² < 0`)** y el punto ciego de detectores OOD basados solo en composición.
4. Diseñar intervalos de incertidumbre **conformal** (*Split*, *Locally-Scaled OOF*, *Mondrian por familia*) y reglas de cribado binario `Tc ≥ 77 K` con presupuestos ilustrativos de I+D.

## Estructura (4 sesiones × 4 h)

### Sesión 1 (4 h) — Auditoría Medallion y Límites Físicos del Dato
- **Práctica:** Ejecutar `supercon-ops verify-saved` e inspeccionar las `8` aserciones SQL.
- **Trampa clave:** ¿Por qué `train.csv` tiene `81` columnas mientras `unique_m.csv` tiene `86` elementos? Localizar los `9` elementos inertes siempre cero y las colisiones `C`, `C1`, `C60`, `C70`.
- **Debate:** Si `H2S1` oscila entre `60 K` y `185 K` según la presión, ¿puede cualquier modelo de solo composición lograr `MAE = 0`?

### Sesión 2 (4 h) — Escalera de Fugas y Extrapolación LOFO
- **Práctica:** Comparar Nivel 1 (aleatorio crudo), Nivel 2 (fórmulas únicas) y Nivel 3 (`chem_system` agrupado) en el Studio offline (pestaña 2) y en `results/metrics.json`.
- **Ejercicio:** Justificar por qué un `R²` inflado por solapamiento de sistemas químicos no valida la capacidad de descubrir *nuevos* materiales.
- **Evaluación OOD:** Comparar `AUROC` de `Cuprate` frente a `Iron_Based` y proponer qué descriptor físico (estructura cristalina, energía de formación DFT) faltaría.

### Sesión 3 (4 h) — Predicción Conformal de Regresión (`Tc`, `90%`)
- **Práctica:** Contrastar en la pestaña 3 del Studio `Split`, `Locally-Scaled OOF` y `Mondrian por familia`.
- **Pregunta técnica:** ¿Por qué el estimador `σ_hat(x)` debe entrenarse con residuos **out-of-fold** agrupados dentro de `train` y nunca con residuos *in-sample* del GBT?

### Sesión 4 (4 h) — Cribado de Nitrógeno Líquido (`≥ 77 K`) y Gobernanza
- **Práctica:** Simular presupuestos ilustrativos en la pestaña 4 (`p* = c_fp / c_fn = 600 / 12000 = 0.05`) y analizar el caso real retenido en la pestaña 6.
- **Defensa oral (5 min):** Explicar una decisión de síntesis/pre-cribado DFT usando `results/superconductor_materials_dossier.md`, citando el `head_hash` del ledger SHA-256 y las limitaciones honestas.
