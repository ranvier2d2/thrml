# Script de Demostración: Diagnóstico Médico con Computación Termodinámica

## Introducción (2 minutos)

### Apertura

"Hoy les presento cómo la computación termodinámica puede transformar el diagnóstico médico secuencial. Pero antes de entrar en detalles, quiero ser muy claro sobre qué hace y qué no hace esta tecnología."

---

> **CORRECCIÓN CRÍTICA: TSU NO realiza descenso por gradiente. TSU MUESTREA desde distribuciones de Boltzmann mediante muestreo de Gibbs. El output no es "la mejor secuencia" sino una distribución sobre estrategias diagnósticas.**

---

### El Problema

"Cuando un médico enfrenta un caso complejo, debe decidir qué tests ordenar y en qué secuencia. Cada test tiene un costo, un riesgo, y proporciona información que puede cambiar las probabilidades de diferentes diagnósticos. La pregunta es: ¿cuál es la secuencia óptima de tests?"

"Este es un problema de optimización secuencial bajo incertidumbre, y es computacionalmente muy difícil."

## Sección 1: La Correspondencia P-E (3 minutos)

### Fundamento Teórico

"La computación termodinámica se basa en una correspondencia matemática exacta entre probabilidad y energía:"

```
P(secuencia) ∝ exp(-Energía[secuencia]/Temperatura)
```

"Esta no es una aproximación. Es una identidad matemática que nos permite reformular problemas de muestreo probabilístico como problemas físicos."

### Qué Hace TSU

"El hardware TSU (Thermodynamic Sampling Unit) de Extropic implementa esta correspondencia físicamente. Pero es crucial entender qué hace exactamente:"

**TSU muestrea desde distribuciones de Boltzmann mediante muestreo de Gibbs.**

"Esto significa que:"
- "Obtenemos una **distribución** sobre estrategias diagnósticas"
- "NO obtenemos 'la mejor' estrategia como un único resultado"
- "Podemos cuantificar incertidumbre sobre qué secuencia es óptima"

### Arquitectura de Muestreo de Gibbs

"El hardware implementa muestreo de Gibbs mediante:"

1. **Pbits**: Bits probabilísticos que fluctúan según distribuciones locales de Boltzmann
2. **Conexiones locales**: Red de interacciones que codifica la estructura del problema
3. **Actualizaciones por bloques**: Muestreo paralelo de variables condicionalmente independientes

## Sección 2: El Problema No Resuelto (3 minutos)

### Anisotropía vs Multi-modalidad

"Antes de afirmar que TSU resuelve nuestro problema, debemos entender dos tipos de dificultades:"

**Anisotropía (barreras infinitas)**:
- "Transiciones completamente prohibidas"
- "El muestreo puede quedar atrapado indefinidamente"

**Multi-modalidad (barreras finitas)**:
- "Múltiples mínimos locales separados por barreras de energía"
- "El tiempo de cruce entre modos escala exponencialmente"

> "Este problema de anisotropía es distinto de la multi-modalidad severa descrita por Extropic. La multi-modalidad atrapa el muestreo de Gibbs con tiempo de cruce exponencial entre modos."

### Implicaciones para Diagnóstico

"En diagnóstico médico, el espacio de secuencias puede tener múltiples 'valles' correspondientes a diferentes estrategias válidas. Si estos valles están separados por barreras altas, el muestreo de Gibbs puede no explorar todas las alternativas."

"Por eso necesitamos validación empírica antes de comprometer recursos."

## Sección 3: La Solución Variacional (2 minutos)

### Enfoque Estándar

"Para paisajes energéticos bien comportados, TSU puede muestrear eficientemente usando muestreo de Gibbs por bloques con annealing de temperatura."

### DTM para Paisajes Multi-modales

"Si el espacio diagnóstico resulta ser severamente multi-modal, tenemos un plan B: **DTM (Diffusion Thermodynamic Model)**."

"En lugar de un único TSU sobre el paisaje completo, usamos una cadena de modelos basados en energía más simples. Cada paso refina gradualmente la distribución, permitiendo saltar entre modos sin cruzar barreras directamente."

## Sección 4: Demostración con THRML (5 minutos)

### Introducción a THRML

"THRML es nuestra librería de prototipado. Nos permite simular en GPU lo que eventualmente correrá en hardware termodinámico."

### Código en Vivo

```python
from thrml import SpinNode, Block, SamplingSchedule, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram

# Definir el problema: 5 tests disponibles
nodes = [SpinNode() for _ in range(5)]

# Estructura de interacciones (simplificada para demo)
edges = [(nodes[i], nodes[j]) for i in range(5) for j in range(i+1, 5)]

# Biases: preferencia por tests de alto valor informativo
biases = compute_information_gain_biases(prior, observations)

# Crear modelo
model = IsingEBM(nodes, edges, biases, weights, beta=1.0)

# Muestrear
program = IsingSamplingProgram(model, free_blocks, clamped_blocks=[])
samples = sample_states(key, program, schedule, init_state, [], output_blocks)
```

### Interpretación de Resultados

"Lo que obtenemos no es 'la mejor secuencia', sino una distribución sobre secuencias. Podemos analizar:"

- "Cuáles secuencias tienen mayor probabilidad"
- "Cuánta incertidumbre hay sobre la estrategia óptima"
- "Si hay múltiples estrategias igualmente buenas"

## Sección 5: Plan de Validación (2 minutos)

### 30 Días de Validación

"Antes de afirmar que TSU es la solución, proponemos un plan de validación de 30 días:"

**Semana 1**: Simulación THRML del espacio de secuencias diagnósticas
- Implementar codificación como modelo de Ising
- Verificar correctitud para casos pequeños

**Semana 2**: Análisis de multi-modalidad del paisaje energético
- Visualizar topología del paisaje
- Identificar modos principales y barreras

**Semana 3**: Cálculo de índice de anisotropía para configuración clínica
- Cuantificar dificultad del problema
- Determinar si TSU estándar es viable o necesitamos DTM

**Semana 4**: Comparación y visualización
- Greedy vs óptimo vs muestreo THRML
- Visualización de trayectorias en modelo 3D

## Sección 6: Posicionamiento Honesto (3 minutos)

### Lo Que Afirmamos

"Quiero ser completamente transparente sobre qué afirmamos y qué no:"

**Afirmamos:**
1. "La correspondencia P-E es matemáticamente exacta"
2. "El diagnóstico puede formularse como muestreo de secuencias"
3. "THRML permite validación empírica antes de hardware"

### Lo Que NO Afirmamos

**NO afirmamos:**
1. "Que el diagnóstico es ideal para TSU - depende de la topología del paisaje"
2. "Que evitamos multi-modalidad - debe verificarse empíricamente"
3. "Que TSU hace descenso por gradiente - TSU muestrea, no optimiza"

### Lo Que Proponemos

**Proponemos:**
1. "Validación empírica con THRML antes de comprometer recursos"
2. "Plan de contingencia con DTM si el paisaje es multi-modal"
3. "Métricas claras de éxito que justifiquen inversión en hardware"

## Cierre (1 minuto)

### Resumen

"La computación termodinámica ofrece una nueva forma de abordar el diagnóstico médico secuencial. No prometemos una solución mágica, sino un enfoque riguroso con validación empírica."

"TSU muestrea desde distribuciones de Boltzmann. Esto nos da distribuciones sobre estrategias, no respuestas únicas. Y eso es exactamente lo que necesitamos para cuantificar incertidumbre en decisiones médicas."

### Llamado a la Acción

"Les invitamos a revisar nuestro plan de validación de 30 días y a colaborar en la caracterización del paisaje energético del diagnóstico médico."

---

## Notas para el Presentador

### Puntos Clave a Enfatizar

1. **TSU muestrea, no optimiza**: Repetir esto varias veces durante la presentación
2. **Distribución, no punto único**: El output es una distribución sobre estrategias
3. **Validación empírica primero**: No prometemos que funciona, proponemos verificar

### Preguntas Anticipadas

**P: "¿Por qué no usar simplemente deep learning?"**
R: "Deep learning requiere datos de entrenamiento masivos. Nuestro enfoque es basado en modelo, no requiere datos históricos de secuencias óptimas."

**P: "¿Qué pasa si el paisaje es multi-modal?"**
R: "Tenemos DTM como plan B. La cadena de EBMs simples puede manejar multi-modalidad severa."

**P: "¿Cuándo estará disponible el hardware?"**
R: "Extropic está desarrollando el hardware. THRML nos permite validar y prototipar hoy en GPU."

### Materiales de Apoyo

- Documentación THRML: https://docs.thrml.ai
- Código de demostración: disponible en el repositorio
- Paper de referencia: Extropic Thermodynamic Computing Architecture

---

## Apéndice: Glosario Técnico

**TSU (Thermodynamic Sampling Unit)**: Hardware de Extropic que implementa muestreo de Boltzmann físicamente.

**Muestreo de Gibbs**: Algoritmo MCMC que actualiza variables una a una (o por bloques) condicionalmente en las demás.

**Distribución de Boltzmann**: P(x) ∝ exp(-E(x)/T), donde E es energía y T es temperatura.

**Multi-modalidad**: Paisaje energético con múltiples mínimos locales separados por barreras.

**Anisotropía**: Paisaje energético con barreras infinitas que impiden ciertas transiciones.

**DTM (Diffusion Thermodynamic Model)**: Cadena de EBMs simples para manejar paisajes multi-modales.

**THRML**: Librería JAX para prototipado de modelos termodinámicos en GPU.
