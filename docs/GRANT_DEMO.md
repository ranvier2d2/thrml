# Demostración para Grant: Diagnóstico Médico con Computación Termodinámica

## 1. Resumen Ejecutivo

Este documento presenta una propuesta para aplicar computación termodinámica al diagnóstico médico secuencial, utilizando la librería THRML como plataforma de prototipado y validación antes de implementación en hardware Extropic (TSU - Thermodynamic Sampling Unit).

---

> **CORRECCIÓN CRÍTICA: TSU NO realiza descenso por gradiente. TSU MUESTREA desde distribuciones de Boltzmann mediante muestreo de Gibbs. El output no es "la mejor secuencia" sino una distribución sobre estrategias diagnósticas.**

---

## 2. Contexto: Por Qué TSU?

### 2.1 La Correspondencia P-E

La computación termodinámica se fundamenta en una correspondencia exacta entre probabilidad y energía:

```
P(O) ∝ exp(-S[O]/T)
```

Donde:
- `O` representa una secuencia de observaciones diagnósticas
- `S[O]` es la función de "acción" o energía de la secuencia
- `T` es la temperatura del sistema

**Importante**: TSU físicamente **muestrea desde** esta distribución de Boltzmann, no la minimiza. El hardware implementa muestreo de Gibbs mediante:

1. **Pbits (bits probabilísticos)**: Unidades que fluctúan estocásticamente según distribuciones locales de Boltzmann
2. **Conexiones locales**: Red de interacciones que codifica la estructura del problema
3. **Actualizaciones por bloques**: Muestreo paralelo de variables condicionalmente independientes

### 2.2 Qué Obtenemos de TSU

TSU proporciona `P(O) ∝ exp(-S[O]/T)`, **no** `argmin S[O]`.

Esto significa que:
- Obtenemos una **distribución** sobre estrategias diagnósticas, no "la mejor" estrategia
- Podemos cuantificar incertidumbre sobre qué secuencia de tests es óptima
- A temperatura baja, la distribución se concentra en secuencias de baja energía (alta utilidad)
- A temperatura alta, exploramos más diversidad de estrategias

## 3. El Problema No Resuelto

### 3.1 Anisotropía vs Multi-modalidad

Es crucial distinguir dos tipos de dificultades en el paisaje energético:

**Anisotropía (barreras infinitas)**:
- Ocurre cuando ciertas transiciones están completamente prohibidas
- Ejemplo: restricciones duras que hacen ciertas configuraciones imposibles
- El muestreo de Gibbs puede quedar atrapado indefinidamente

**Multi-modalidad (barreras finitas)**:
- Múltiples mínimos locales separados por barreras de energía finita
- El tiempo de cruce entre modos escala exponencialmente con la altura de la barrera
- Este problema de multi-modalidad severa es el que describe Extropic como limitación del muestreo de Gibbs

> **Este problema de anisotropía es distinto de la multi-modalidad severa descrita por Extropic. La multi-modalidad atrapa el muestreo de Gibbs con tiempo de cruce exponencial entre modos.**

### 3.2 Implicaciones para Diagnóstico

En el contexto de diagnóstico médico:
- El espacio de secuencias diagnósticas puede tener múltiples "valles" correspondientes a diferentes estrategias válidas
- Si estos valles están separados por barreras altas, el muestreo de Gibbs puede no explorar todas las alternativas
- Necesitamos caracterizar empíricamente la topología del paisaje energético

## 4. La Solución Variacional

### 4.1 Enfoque Estándar con TSU

Para paisajes energéticos bien comportados (unimodales o con barreras bajas), TSU puede muestrear eficientemente usando:
- Muestreo de Gibbs por bloques
- Annealing de temperatura para mejorar convergencia
- Múltiples cadenas independientes para verificar mixing

### 4.2 DTM para Paisajes Multi-modales

Si el espacio diagnóstico resulta ser severamente multi-modal, necesitamos el enfoque **DTM (Diffusion Thermodynamic Model)**:

- **Cadena de EBMs simples**: En lugar de un único TSU sobre el paisaje completo, usamos una cadena de modelos basados en energía más simples
- **Difusión progresiva**: Cada paso de la cadena refina gradualmente la distribución
- **Evita barreras**: La estructura de difusión permite saltar entre modos sin cruzar barreras directamente

Este enfoque es análogo a los modelos de difusión en aprendizaje profundo, pero implementado con hardware termodinámico.

## 5. Formulación del Problema Diagnóstico

### 5.1 Variables del Sistema

```python
# Espacio de estados
H = {h_1, h_2, ..., h_K}  # Hipótesis diagnósticas
O = {o_1, o_2, ..., o_N}  # Observaciones disponibles

# Secuencia de observaciones
sigma = (o_{i_1}, o_{i_2}, ..., o_{i_n})  # Orden de tests a realizar

# Función de utilidad
U(sigma, h) = beneficio_diagnóstico - costo_tests - riesgo_paciente
```

### 5.2 Energía de una Secuencia

```python
S[sigma] = -E_h[U(sigma, h) | prior]
         = -sum_h P(h) * U(sigma, h)
```

La energía captura el valor esperado negativo de la utilidad, considerando incertidumbre sobre la hipótesis verdadera.

### 5.3 Distribución Objetivo

```python
P(sigma) ∝ exp(-S[sigma]/T)
```

TSU muestrea desde esta distribución, proporcionando secuencias diagnósticas con probabilidad proporcional a su utilidad esperada.

## 6. Implementación con THRML

### 6.1 Representación como Modelo de Ising

```python
from thrml import SpinNode, Block, SamplingSchedule, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram

# Cada spin representa inclusión/exclusión de un test en posición k
# s_ik = +1: test i está en posición k
# s_ik = -1: test i no está en posición k

nodes = [[SpinNode() for _ in range(N)] for _ in range(max_seq_len)]
```

### 6.2 Estructura de Energía

```python
# Términos de bias: preferencia por tests de alto valor informativo
biases = compute_information_gain_biases(prior, observations)

# Términos de interacción: restricciones de secuencia válida
weights = compute_sequence_constraints(N, max_seq_len)

# Modelo completo
model = IsingEBM(nodes, edges, biases, weights, beta=1/T)
```

### 6.3 Muestreo

```python
# Configurar programa de muestreo
free_blocks = create_blocks_by_position(nodes)
program = IsingSamplingProgram(model, free_blocks, clamped_blocks=[])

# Ejecutar muestreo
schedule = SamplingSchedule(n_warmup=1000, n_samples=5000, steps_per_sample=10)
samples = sample_states(key, program, schedule, init_state, [], output_blocks)

# Analizar distribución de secuencias
sequence_distribution = analyze_samples(samples)
```

## 7. Métricas de Evaluación

### 7.1 Calidad de Muestreo

- **Tiempo de autocorrelación**: Mide independencia entre muestras consecutivas
- **Effective Sample Size (ESS)**: Número efectivo de muestras independientes
- **Gelman-Rubin R-hat**: Convergencia entre múltiples cadenas

### 7.2 Calidad Diagnóstica

- **Utilidad esperada**: Valor promedio de las secuencias muestreadas
- **Diversidad de estrategias**: Entropía de la distribución de secuencias
- **Cobertura de modos**: Fracción de estrategias óptimas locales descubiertas

### 7.3 Comparación con Baselines

- **Greedy**: Selección secuencial del test de mayor ganancia informativa
- **Exhaustivo**: Enumeración completa (solo factible para N pequeño)
- **MCTS**: Monte Carlo Tree Search para planificación secuencial

## 8. Análisis de Viabilidad

### 8.1 Ventajas del Enfoque TSU

1. **Cuantificación de incertidumbre**: Obtenemos distribución, no punto único
2. **Paralelismo natural**: Hardware termodinámico es inherentemente paralelo
3. **Eficiencia energética**: Potencial de órdenes de magnitud menos energía que GPUs

### 8.2 Desafíos Identificados

1. **Topología del paisaje**: Necesitamos verificar que no sea severamente multi-modal
2. **Codificación eficiente**: Mapear el problema a estructura de Ising puede introducir overhead
3. **Escalabilidad**: Número de spins crece con N * max_seq_len

### 8.3 Mitigaciones

1. **Validación empírica con THRML**: Caracterizar paisaje antes de hardware
2. **DTM si es necesario**: Tener plan B para multi-modalidad severa
3. **Aproximaciones jerárquicas**: Descomponer problema en subproblemas manejables

## 9. Plan de Validación (30 días)

### Semana 1: Simulación THRML del Espacio de Secuencias Diagnósticas

**Objetivo**: Implementar el modelo de secuencias diagnósticas en THRML y verificar que el muestreo funciona correctamente para casos pequeños.

**Entregables**:
- Código de codificación de secuencias como modelo de Ising
- Tests unitarios verificando correctitud de la energía
- Muestreo funcional para N=5 observaciones

### Semana 2: Análisis de Multi-modalidad del Paisaje Energético

**Objetivo**: Caracterizar la topología del paisaje energético para determinar si TSU estándar es viable o si necesitamos DTM.

**Entregables**:
- Visualización del paisaje energético (proyecciones 2D/3D)
- Identificación de modos principales
- Estimación de alturas de barreras entre modos

### Semana 3: Cálculo de Índice de Anisotropía para Configuración Clínica

**Objetivo**: Cuantificar el grado de anisotropía del problema usando métricas específicas.

**Entregables**:
- Implementación de métricas de anisotropía
- Análisis para diferentes configuraciones clínicas (número de tests, priors, costos)
- Recomendación sobre viabilidad de TSU vs DTM

### Semana 4: Comparación y Visualización

**Objetivo**: Comparar rendimiento de muestreo termodinámico contra baselines y crear visualizaciones para comunicación.

**Entregables**:
- Comparación greedy vs óptimo vs muestreo THRML
- Visualización de trayectorias en el modelo 3D
- Informe final con recomendaciones

## 10. Conclusión: Posicionamiento Honesto

### Lo Que Afirmamos

1. **La correspondencia P-E es exacta**: La relación `P(O) ∝ exp(-S[O]/T)` es matemáticamente rigurosa
2. **El diagnóstico puede formularse como muestreo de secuencias**: El problema de selección óptima de tests tiene una formulación natural como muestreo desde una distribución de Boltzmann
3. **THRML permite validación empírica**: Podemos caracterizar el problema antes de comprometer recursos de hardware

### Lo Que NO Afirmamos

1. **NO afirmamos que el diagnóstico es ideal para TSU**: La viabilidad depende de la topología del paisaje energético, que debe verificarse empíricamente
2. **NO afirmamos que evitamos multi-modalidad**: El espacio de secuencias diagnósticas puede ser severamente multi-modal
3. **NO afirmamos que TSU hace descenso por gradiente**: TSU muestrea desde distribuciones de Boltzmann mediante Gibbs sampling, no optimiza directamente

### Lo Que Proponemos

1. **Validación empírica con THRML**: Usar la librería para caracterizar el problema antes de hardware
2. **Plan de contingencia con DTM**: Si el paisaje es multi-modal, usar cadena de EBMs
3. **Métricas claras de éxito**: Definir umbrales de rendimiento que justifiquen inversión en hardware

---

## Referencias

- Extropic AI: Thermodynamic Computing Architecture
- THRML Documentation: https://docs.thrml.ai
- Block Gibbs Sampling: Gonzalez et al., AISTATS 2011
- Diffusion Models: Ho et al., NeurIPS 2020
