# Rúbrica de Evaluación — Materiales e IA Científica (4 Niveles)

**Autor:** Alejandro Montejo de Luna

| Criterio (Peso) | Insuficiente (1) | En progreso (2) | Competente (3) | Excelente (4) |
| --- | --- | --- | --- | --- |
| **Integridad de datos y SQL (25%)** | Entrena sobre `train.csv` sin auditar duplicados ni colisiones. | Detecta duplicados exactos, pero ignora polimorfos y `C/C60`. | Implementa Medallion y valida las `8` aserciones SQL. | Cuantifica además el suelo irreducible por polimorfismo y documenta las limitaciones de composición. |
| **Validación sin fuga y LOFO (25%)** | Solo reporta split aleatorio. | Deduplica fórmulas pero mantiene solapamiento de `chem_system`. | Aplica split agrupado por `chem_system` y CV 5-fold. | Contrasta la escalera L1–L3, interpreta `R² < 0` en LOFO y diagnostica el punto ciego OOD en `Iron_Based`. |
| **Incertidumbre conformal (25%)** | Entrega solo predicciones puntuales. | Usa intervalos constantes globales sin desglose por familia. | Compara Split vs Mondrian `90%` y cribado `LN2 95%`. | Implementa escala local **OOF sin sesgo in-sample**, equilibra cobertura/anchura y documenta compromisos. |
| **Honestidad, API y defensa oral (25%)** | Presenta costes ilustrativos como reales o sin trazabilidad. | Documenta métricas, pero sin verificar ledger ni artefactos. | Ejecuta `verify-saved`, FastAPI y tests offline `PASS`. | Defiende hallazgos contraintuitivos, explicita supuestos DFT/tarifas y traza todo al `head_hash` SHA-256. |
