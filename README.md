# Del Núcleo a la Brecha de Masa: Auditoría Criptográfica en Lattice SU(2)

**Autor:** Agustín Martínez (C.I. 55785263)  
**Afiliación:** Investigador Independiente, Montevideo, Uruguay.

## 📌 Resumen del Proyecto
Este repositorio contiene el ecosistema computacional completo para el estudio de la teoría de gauge **SU(2) en 4 dimensiones** y la búsqueda de la **Brecha de Masa (Mass Gap)**, uno de los requisitos del Problema del Milenio de Yang-Mills. 

El proyecto aborda el problema desde dos frentes:
1. **Física de Lattice:** Simulación Monte Carlo de la fuerza fuerte, midiendo la tensión de cuerda (confinamiento) y el espectro de glueballs. Se obtiene numéricamente una brecha de masa estrictamente positiva (\(m \approx 3.8 \sqrt{\sigma}\)).
2. **Auditoría Axiomática (QUIPU):** Uso de un libro contable criptográfico (SHA-256) para sellar predicciones *antes* de ver los datos, eliminando el sesgo humano. Se verifica la Positividad de la Reflexión (Axiomas de Osterwalder-Schrader) en el límite continuo (\(a \to 0\)).# QUIPU: Auditoría Criptográfica de Yang-Mills SU(2)

**Un paso riguroso rumbo al Problema del Milenio.**

## 📚 Documentación Teórica
Antes de ejecutar el código, te recomiendo leer los documentos base del proyecto:
*   `Del núcleo a la brecha de m...` (Contexto general)
*   `plan_preregistrado.md` (Metodología y reglas de la auditoría)
*   `plan_torelon.md` (Detalles del análisis del toroide)

## ⚙️ Requisitos e Instalación
1. Clona el repositorio:
   `git clone https://github.com/agusstinnmartine/QUIPU-YangMills-Auditor-a.git`
2. Instala las dependencias de Python:
   `pip install -r requirements.txt`

## 🚀 ¿Cómo probar el código?
El proyecto cuenta con varios scripts de análisis. Para ver el núcleo del método, te sugiero ejecutar:
*   `python quipu_nucleo.py` (El motor principal)
*   `python su2_confinement.py` (Análisis de confinamiento)
*   `python glueball2.py` (Cálculo de estados/glueballs)

*Nota: Los scripts `run_...py` son los que orquestan las ejecuciones a mayor escala.*

## 👨‍🔬 Autor
**Agustín Martínez**
Montevideo, Uruguay.

## 📄 Licencia
Este proyecto está bajo la Licencia MIT.
3. 

## 📂 Estructura del Repositorio
* `01_preregistro/`: Planes de investigación (ventanas de ajuste, criterios de éxito) sellados antes de la toma de datos.
* `02_simulacion/`: Código fuente de la red SU(2) (Heat-bath Kennedy-Pendleton, Overrelaxación, suavizado APE).
* `03_analisis_milenio/`: Extracción de masas efectivas, ajustes GLS correlacionados, extrapolación al continuo y test de curvatura.
* `04_quipu_criptografia/`: Implementación del ledger criptográfico, calibración de Brier y modelos nulos.

## ⚙️ Dependencias
Para ejecutar este código necesitas Python 3 y las librerías matemáticas:
```bash
pkg install python
pip install numpy scipy
