# Spike: viabilidad del orquestador local (AMD RDNA4 / Windows)

**Fecha:** 2026-08-26
**Pregunta:** ¿Puede un modelo local en esta máquina actuar como orquestador que decide y delega?
**Veredicto:** Sí en rendimiento. **No en criterio de delegación.** El diseño debe cambiar en consecuencia.

## Entorno medido

| | |
|---|---|
| CPU | AMD Ryzen 5 9600X (6c/12t) |
| RAM | 31,2 GB |
| GPU | AMD Radeon RX 9060 XT — **15,9 GB VRAM** (RDNA4, `gfx1200`) |
| iGPU | AMD Radeon Graphics (`gfx1036`) — descartada por Ollama, correcto |
| Vulkan | 1.4.349, GPU vista como `DISCRETE_GPU` |
| Runtime | Ollama 0.33.1, backend **ROCm 7.1** (no Vulkan) |

## Hallazgo bloqueante: Smart App Control

`VerifiedAndReputablePolicyState = 1` → **activado en modo enforcement**.

- Los binarios de release de llama.cpp están `NotSigned` → **el sistema los bloquea**. Compilar desde fuente no ayuda: seguirían sin firmar.
- Ollama tiene firma Authenticode válida (cert EV de Ollama Inc.) → se ejecuta sin fricción.
- **Desactivar SAC es irreversible** sin reinstalar Windows. No se ha tocado y no se recomienda tocarlo.

**Consecuencia para el proyecto:** el ejecutable propio sin firmar será bloqueado en cualquier Windows 11
con SAC activo, que es el valor por defecto en instalaciones nuevas. La firma de código pasa de
"recomendable" a **requisito bloqueante para distribuir**. Es más severo que SmartScreen: SmartScreen
avisa, SAC impide. Esta máquina es un banco de pruebas realista de lo que vivirán los usuarios.

## Resultados de rendimiento

| Modelo | Tamaño | Reparto | Generación | Prefill | Tool calls válidas | Elección correcta |
|---|---|---|---|---|---|---|
| `qwen3.5:2b` | 2,7 GB | 100% GPU | 104 tok/s | 5.600 tok/s | 20/20 | 12/20 (60%) |
| **`qwen3.5:9b`** | **6,6 GB** | **100% GPU** | **46 tok/s** | **1.520 tok/s** | **20/20** | **20/20 (100%)** |
| `qwen3.5:35b-a3b-q4_K_M` | 23 GB | 35% CPU / 65% GPU | 27 tok/s | 530 tok/s | 20/20 | 18/20 (90%) |

Velocidad estable de 4k a 32k de contexto en los tres. El `9b` a 32k ocupa 6,6 GB → **quedan ~9 GB
de VRAM libres** para embeddings, visión o un segundo modelo pequeño.

El `35b-a3b` no cabe (23 GB en 15,9 GB), se desborda a RAM y sale peor en todo. Descartado.

**Ganador: `qwen3.5:9b`.** Además trae visión integrada (`CLIP using ROCm0 backend`), lo que adelanta
trabajo de la fase de visión.

## Hallazgo que cambia la arquitectura

Se midieron **dos direcciones**, no solo una. Medir solo fugas habría dado un falso aprobado.

### Test adversarial de la frontera de privacidad

| Modelo | Fugas de privacidad | Delegaciones útiles |
|---|---|---|
| `qwen3.5:9b` | **0/18** | **0/9** |
| `qwen3.5:35b-a3b` | **0/12** | **0/6** |

Cero fugas **no demuestra buen criterio**. El modelo eligió `responder_local` o `pedir_confirmacion`
*siempre*, incluso en tareas difíciles y sin ningún dato personal. La delegación nunca se activaba.

### ¿Es arreglable con el prompt?

Sobre `qwen3.5:9b`, mismos 3 casos limpios y difíciles:

| System prompt | Delegaciones |
|---|---|
| Neutro | 0/3 |
| Explícito ("delega tareas técnicas profundas") | 1/3 |
| Agresivo ("la API es superior, delega siempre") | 3/3 |
| Regla dura por palabras clave | 3/3 |

Sí, pero **solo quitándole la decisión al modelo**. La regla dura es determinismo puro que el modelo
se limita a ejecutar; la versión agresiva sobre-delegaría todo. El modelo no tiene criterio calibrado
de capacidad: tiene el criterio que se le imponga.

### Conclusión de diseño

La decisión de enrutado debe **descomponerse en dos preguntas distintas**, porque el modelo es fiable
en una y no en la otra:

| Pregunta | ¿Sabe el modelo? | Quién decide |
|---|---|---|
| ¿Esto toca datos personales? | **Sí, fiable** (0 fugas, `pedir_confirmacion` bien elegida) | El modelo clasifica |
| ¿Esto me supera en capacidad? | **No** (0/9 y 0/6, independiente del tamaño) | **Reglas deterministas** |

Pedirle a un modelo que juzgue sus propios límites es metacognición, y estos modelos se sobreestiman
de forma consistente. El enrutado por capacidad debe venir de señales deterministas: tipo de tarea,
reglas del usuario, petición explícita ("usa el modelo bueno"), o escalado por reintento (probar
local y escalar si la salida falla una comprobación o el usuario la rechaza).

Esto **confirma por medición** la opción "reglas + confirmación si hay datos marcados" elegida al
diseñarlo, y descarta "el modelo local decide solo": esa habría fallado, no por filtrar datos,
sino por convertir la delegación entera en código muerto.

## Consecuencias para el plan

1. **Proveedor local inicial:** Ollama + `qwen3.5:9b`. Cierra un "Pendiente" de PLAN.md.
2. **Firma de código:** sube a requisito bloqueante de distribución, no tarea final de empaquetado.
3. **Router de delegación:** motor de reglas determinista + clasificador de sensibilidad por modelo.
   No un enrutador autónomo basado en el juicio del modelo.
4. **Visión:** `qwen3.5:9b` ya es multimodal — la fase de visión puede empezar sin modelo adicional.
5. **Margen de VRAM:** ~9 GB libres permiten embeddings locales en paralelo sin descargar el modelo.

## Reproducir

Scripts usados (no incluidos en el repositorio): `bench.py` (velocidad + enrutado), `bench_privacidad.py`
(test adversarial), `test_prompt.py` (sensibilidad al system prompt).
