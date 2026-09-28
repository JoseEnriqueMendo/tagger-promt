# Captioner Local (wd-llm-caption-cli) — Plan de Implementación

> **INSTRUCCIONES PARA LA IA**
>
> Este documento es la fuente de verdad del proyecto Captioner Local.
> - Lee este archivo **antes de comenzar cualquier tarea** para entender el contexto y el avance actual.
> - Al completar una fase o sub-tarea, **actualiza este archivo**: marca el checkbox (`[x]`), actualiza el estado de la fase y añade notas de implementación si algo fue diferente a lo planeado.
> - Si una decisión técnica cambia (librería, arquitectura, enfoque), documéntala en la sección **Notas de Decisiones Técnicas** de la fase correspondiente.
> - El estado general del proyecto se refleja en la sección **Estado Actual** al inicio.
> - No inicies una fase nueva sin marcar la anterior como completada o documentar por qué se saltó.

---

## Estado Actual

| Fase | Nombre | Estado |
|------|--------|--------|
| 0 | Verificación de prerrequisitos | ✅ Completado |
| 1 | Clonado y entorno virtual | ✅ Completado |
| 2 | Instalación de dependencias (GPU Blackwell) | ✅ Completado |
| 3 | Prueba WD Tagger (etiquetas) | ✅ Completado |
| 4 | Prueba LLM ligero (Florence-2) | ✅ Completado |
| 5 | LLM grande cuantizado (Qwen2-VL 7B 4bit) | ⏭️ Descartada (solo se quieren etiquetas) |
| 6 | Lanzadores de uso diario | ✅ Completado (reemplazada por `tagger\`) |

**Leyenda:** ⬜ Pendiente · 🔄 En Progreso · ✅ Completado · ⚠️ Bloqueado · ⏭️ Descartada

> **Cambio de rumbo (2026-09-27):** el usuario solo quiere **prompts de etiquetas para Stable Diffusion** a partir de una imagen suelta. Se descarta la Fase 5, porque los LLM generan frases y no etiquetas, y la Fase 6 se sustituye por `captioner\tagger\`: una app Gradio mínima e independiente (WD eva02-large v3 en ONNX, sin PyTorch). Detalles en `tagger\README.md`.

---

## Contexto del Proyecto

- **Nombre:** Captioner Local
- **Objetivo:** Ejecutar en local, para uso doméstico, la herramienta [wd-llm-caption-cli](https://github.com/fireicewolf/wd-llm-caption-cli), que genera descripciones de imágenes en lote (etiquetas estilo danbooru y/o texto natural) y guarda un `.txt` junto a cada imagen.
- **Directorio raíz:** `C:\Users\Pc\Desktop\captioner`
- **Repositorio upstream:** `https://github.com/fireicewolf/wd-llm-caption-cli.git`, clonado en `captioner\wd-llm-caption-cli`
- **Hardware objetivo:** NVIDIA RTX 5070 (12 GB VRAM, Blackwell sm_120, driver 596.49), 32 GB RAM, 126 GB libres en C:

### Restricciones críticas (nunca violar)

1. **No usar Python 3.9 ni el Python global.** Todo se ejecuta dentro de `wd-llm-caption-cli\venv`, creado con `py -3.10`.
2. **No instalar `torch==2.5.0`,** aunque el README lo recomiende: no soporta Blackwell. Hay que usar PyTorch ≥ 2.7 desde el índice `cu128`.
3. **No modificar el código fuente del repo upstream.** Todo lo propio va fuera de `wd-llm-caption-cli\` (en la raíz `captioner\`), para poder hacer `git pull` sin conflictos. Si un parche resulta inevitable, se documenta en las notas de la fase.
4. **La VRAM tope es de 12 GB.** Cualquier LLM de 7B o más se ejecuta con `4bit` (u `8bit` si hay margen). Los modelos 72B/90B quedan fuera de alcance.
5. **Nunca procesar carpetas de fotos originales sin respaldo.** La herramienta escribe `.txt` junto a cada imagen y puede sobrescribir los existentes. Las pruebas se hacen en `captioner\fotos_prueba`.
6. **No guardar tokens de HuggingFace en archivos del proyecto.** Se usa `huggingface-cli login`, que los guarda en el perfil del usuario.

### Stack tecnológico

| Capa | Tecnología |
|------|-----------|
| OS | Windows 11 Pro, PowerShell 7 |
| Runtime | Python 3.10 (venv) |
| Inferencia LLM | PyTorch ≥ 2.7 (CUDA 12.8), transformers, accelerate, bitsandbytes (cuantización) |
| Inferencia WD | onnxruntime-gpu (fallback a CPU con `--wd_force_use_cpu`) |
| Interfaz | CLI (`caption.py`) y GUI Gradio (`gui.py`) en el navegador |
| Modelos | HuggingFace Hub, descargados en `wd-llm-caption-cli\models\` (no en la caché global) |
| Control de versiones | Git 2.49 (solo para clonar y actualizar upstream) |

---

## Estructura de Directorios Target

```
C:\Users\Pc\Desktop\captioner\
├── PLAN.md                      ← [NUEVO] este documento
├── README.md                    ← [NUEVO] instalación, uso y observaciones
├── tagger\                      ← [NUEVO] app mínima imagen → prompt (uso diario)
│   ├── iniciar.bat / app.py / requirements.txt / README.md
│   ├── model\                   ← model.onnx + selected_tags.csv (copiados)
│   └── venv\                    ← Python 3.10, onnxruntime-gpu + gradio, sin torch
├── caption.bat                  ← [NUEVO] Fase 6: lanzador CLI (arrastrar carpeta)
├── gui.bat                      ← [NUEVO] Fase 6: lanzador GUI
├── fotos_prueba\                ← [NUEVO] 3–5 imágenes de prueba (copias)
│   ├── foto1.jpg
│   └── foto1.txt                ← generado por la herramienta
└── wd-llm-caption-cli\          ← [CLON] upstream, no se modifica
    ├── venv\                    ← [NUEVO] entorno virtual Python 3.10
    ├── caption.py               ← punto de entrada CLI
    ├── gui.py                   ← punto de entrada GUI
    ├── requirements_onnx_cu12x.txt
    ├── requirements_llm.txt
    └── wd_llm_caption\          ← código de la herramienta
```

---

## Fase 0 — Verificación de prerrequisitos

- **Estado:** ✅ Completado
- **Dependencia:** Ninguna
- **Objetivo:** Confirmar que el equipo tiene lo necesario antes de instalar nada.

### 0.1 Herramientas del sistema
- [x] Git instalado (`git --version` → 2.49.0)
- [x] Python 3.10 disponible vía launcher (`py -0` → 3.10 y 3.9)
- [x] GPU NVIDIA detectada (`nvidia-smi` → RTX 5070, 12 GB, driver 596.49)
- [x] Espacio en disco suficiente (126 GB libres)

### Notas de Decisiones Técnicas — Fase 0
- El `python` por defecto es el 3.9.13, que el proyecto no soporta. Por eso se invoca siempre `py -3.10` para crear el venv.
- El driver 596.x soporta CUDA 12.8+, que es el requisito para ejecutar PyTorch en Blackwell.

---

## Fase 1 — Clonado y entorno virtual

- **Estado:** ✅ Completado
- **Dependencia:** Fase 0
- **Objetivo:** Tener el código upstream y un entorno Python aislado.

### 1.1 Clonado
- [x] `cd C:\Users\Pc\Desktop\captioner`
- [x] `git clone https://github.com/fireicewolf/wd-llm-caption-cli.git`
- [x] Registrar el commit clonado (`git -C wd-llm-caption-cli rev-parse --short HEAD`) en las notas

### 1.2 Entorno virtual
- [x] `cd wd-llm-caption-cli; py -3.10 -m venv venv`
- [x] Activar con `.\venv\Scripts\activate` y verificar que `python --version` devuelve 3.10.x
- [x] `python -m pip install -U pip`

### Notas de Decisiones Técnicas — Fase 1
- Commit clonado: `10c6ae0`.
- venv con Python 3.10.6; pip actualizado a 26.2.1.
- El `.gitignore` upstream no ignora `venv/`. Para no modificar el repo se añadió `venv/` a `.git/info/exclude` (local, no versionado): `git status` queda limpio y `git pull` no genera conflictos.

---

## Fase 2 — Instalación de dependencias (GPU Blackwell)

- **Estado:** ✅ Completado
- **Dependencia:** Fase 1
- **Objetivo:** Instalar PyTorch compatible con la RTX 5070 y el resto de dependencias sin que se sobrescriba esa versión de torch.

### 2.1 PyTorch
- [x] `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`
- [x] Verificar: `python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"` debe devolver una versión ≥ 2.7, `True` y `RTX 5070`

### 2.2 Dependencias del proyecto
- [x] `pip install -U -r requirements_onnx_cu12x.txt`
- [x] `pip install -U -r requirements_llm.txt`
- [x] Revisar que los requirements **no** hayan bajado torch a 2.5 (repetir el comando de 2.1.Verificar). Si lo bajaron, reinstalar desde `cu128` y anotarlo
- [x] Verificar ONNX con GPU: `python -c "import onnxruntime as o; print(o.get_available_providers())"` debe incluir `CUDAExecutionProvider`
- [x] Verificar bitsandbytes: `python -c "import bitsandbytes"` sin errores

### Notas de Decisiones Técnicas — Fase 2
- Se instala torch **antes** que los requirements para que pip no resuelva una versión sin soporte para sm_120.
- Si `onnxruntime-gpu` no detecta CUDA, no es bloqueante: el WD tagger va rápido en CPU usando `--wd_force_use_cpu`.
- Si `bitsandbytes` falla en Blackwell, actualizarlo a la última versión (`pip install -U bitsandbytes`) antes de marcar la fase como ⚠️.
- **Resultado:** torch `2.11.0+cu128` / torchvision `0.26.0+cu128`; los requirements no lo tocaron. `requirements.txt` bajó numpy de 2.2.6 a 1.26.4 (`<2.0`), y torch funciona igual.
- onnxruntime-gpu `1.19.2` lista `['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']`. Si CUDA carga de verdad o cae a CPU se comprobará en la Fase 3.
- `bitsandbytes==0.44.1` (el del requirements) **falla** en Blackwell con `function 'cquantize_blockwise_fp16_fp4' not found`. Se actualizó a `0.50.2`: el round-trip 4bit en GPU funciona y `pip check` no reporta conflictos. **Ojo:** reinstalar `requirements_llm.txt` vuelve a bajarlo a 0.44.1, así que después hay que repetir `pip install -U bitsandbytes`.
- Aviso inofensivo: `triton not found` (triton no tiene build oficial para Windows y no se usa).

---

## Fase 3 — Prueba WD Tagger (etiquetas)

- **Estado:** ✅ Completado
- **Dependencia:** Fase 2
- **Objetivo:** Validar el flujo completo con el modelo más ligero.

### 3.1 Datos de prueba
- [x] Crear `captioner\fotos_prueba\` y copiar ahí de 3 a 5 imágenes variadas (personas, mascota, paisaje)

### 3.2 Ejecución
- [x] `python caption.py --data_path "..\fotos_prueba" --caption_method wd`
- [x] Confirmar que se ha creado un `.txt` por imagen con etiquetas separadas por comas
- [x] Si falla por ONNX/GPU, repetir con `--wd_force_use_cpu` y anotarlo (no fue necesario)

### Notas de Decisiones Técnicas — Fase 3
- En `fotos_prueba` se usaron solo 2 imágenes (1 PNG y 1 JPG), ambas ilustraciones estilo anime. Basta para validar el flujo; faltan fotos reales variadas para juzgar la calidad.
- **Primer intento fallido:** `ImportError: No module named 'onnx'`. El paquete `onnx` está en `requirements_wd.txt`, que el plan no incluía. Se instaló **solo** `onnx==1.17.0`, sin el resto de ese archivo, porque también trae `onnxruntime` (CPU), que entra en conflicto con `onnxruntime-gpu`.
- Si se instala `onnx` sin fijar la versión (1.23), numpy sube a 2.x y se cuela `ml_dtypes`, que rompe el pin `numpy<2`. Se corrigió fijando `onnx==1.17.0` y `numpy<2` y desinstalando `ml_dtypes`. `pip check` quedó limpio.
- Modelo por defecto: `SmilingWolf/wd-eva02-large-tagger-v3`. El log confirma `Use CUDA device for inference`.
- Tiempo: ~12 s para 2 imágenes, con el modelo ya descargado (incluye la carga del modelo).

---

## Fase 4 — Prueba LLM ligero (Florence-2)

- **Estado:** ✅ Completado
- **Dependencia:** Fase 3
- **Objetivo:** Obtener descripciones en lenguaje natural con un modelo que cabe holgadamente en la VRAM.

### 4.1 Ejecución CLI
- [x] `python caption.py --data_path "..\fotos_prueba" --caption_method llm --llm_choice florence`
- [x] Confirmar que los `.txt` contienen frases descriptivas (en inglés)
- [x] Anotar el tiempo por imagen y el uso de VRAM (`nvidia-smi` durante la ejecución)

### 4.2 GUI
- [x] `python gui.py` → abrir la URL local que indique y procesar una imagen desde el navegador

### Notas de Decisiones Técnicas — Fase 4
- Riesgo conocido: el código remoto de Florence-2 intenta importar `flash_attn`, que no se instala fácilmente en Windows. Si se produce ese error, documentar el workaround que se aplique, preferiblemente sin tocar el código upstream.
- **`flash_attn` no dio problemas**: no hizo falta ningún workaround.
- **Primer intento fallido:** `ImportError: ... requires the following packages ...: einops`. Lo pide el código remoto de Florence-2 y no está en ningún requirements. Se instaló `einops` (0.8.2).
- Modelo: `Florence-2-large` en fp16. Rendimiento: 1.2–2.5 s/imagen, 3.75 s para 2 imágenes y ~11 s en total con la carga del modelo. **Pico de VRAM: 2.6 GB** (0.5 GB en reposo), así que sobra mucho margen.
- Calidad: frases descriptivas en inglés, correctas en lo general, con alguna alucinación menor (inventó la traducción de un texto japonés).
- Florence ignora el system/user prompt, la temperatura y los max tokens (lo avisa en el log).
- **Sobrescritura confirmada:** los `.txt` de etiquetas WD de la Fase 3 se reemplazaron por las descripciones LLM. Para conservar ambos se usa `--caption_method wd+llm` (que escribe `.wdcaption` / `.llmcaption` y un `.txt` conjunto) o `--not_overwrite` / `--skip_exists`.
- Los modelos **no** van a la caché de HuggingFace. Se guardan en `wd-llm-caption-cli\models\` (ignorado por el `.gitignore` upstream), ~2.6 GB hasta ahora. La ruta es relativa al directorio actual, así que hay que ejecutar siempre desde `wd-llm-caption-cli\` (importante para los `.bat` de la Fase 6).
- **GUI:** `requirements_gui.txt` (`gradio>=5.1.0`) instala gradio 6.28 y arrastra `huggingface_hub 1.33`, que rompe `transformers 4.45.2`/`tokenizers` (exigen `<1.0`). Se fijó `gradio>=5.1.0,<6` + `huggingface_hub<1.0` → gradio 5.50.0, hub 0.36.2. Se desinstaló `hf-gradio`, un resto de gradio 6. `pip check` quedó limpio.
- La GUI escucha en `http://127.0.0.1:8282`. Se probó de punta a punta con `gradio_client`: `/caption_models_load` (Florence, 4.5 s) → `/caption_single_inference` (3.1 s), con el mismo resultado que el CLI.
- Aviso inofensivo: `hf_xet not installed` (solo afecta a la velocidad de descarga; hub 0.36 ya lo incluye si se instala gradio 5).

---

## Fase 5 — LLM grande cuantizado (Qwen2-VL 7B 4bit)

- **Estado:** ⏭️ Descartada (ver "Cambio de rumbo" arriba)
- **Dependencia:** Fase 4
- **Objetivo:** Conseguir descripciones de mayor calidad sin superar los 12 GB de VRAM.

### 5.1 Qwen2-VL
- [ ] Confirmar el nombre exacto del flag de cuantización con `python caption.py -h` (el README muestra `--llm_llm_qnt`, que podría ser una errata de `--llm_qnt`)
- [ ] `python caption.py --data_path "..\fotos_prueba" --caption_method wd+llm --llm_choice qwen --llm_qnt 4bit` (sustituir el flag si difiere)
- [ ] Verificar que el pico de VRAM se mantiene por debajo de 12 GB y comparar la calidad con Florence-2

### 5.2 (Opcional) Llama 3.2 11B Vision
- [ ] Aceptar la licencia del modelo en HuggingFace (es un modelo *gated*)
- [ ] `huggingface-cli login` con un token de lectura
- [ ] Ejecutar con `--llm_choice llama` y `4bit`

### Notas de Decisiones Técnicas — Fase 5
- Se elige Qwen2-VL 7B como LLM grande por defecto porque no requiere aceptar licencia ni token, a diferencia de Llama.

---

## Fase 6 — Lanzadores de uso diario

- **Estado:** ✅ Completado: sustituida por `tagger\iniciar.bat` (ver "Cambio de rumbo" arriba)
- **Dependencia:** Fase 4 (Fase 5 si se usará el modelo grande)
- **Objetivo:** Poder usar la herramienta sin abrir la terminal ni activar el venv a mano.

### 6.1 Lanzadores
- [ ] `captioner\gui.bat`: activa el venv y ejecuta `gui.py`
- [ ] `captioner\caption.bat`: recibe como `%1` una carpeta (arrastrada sobre el `.bat`) y ejecuta `caption.py` con el modelo elegido en Fases 4/5
- [ ] Probar ambos con doble clic y arrastrando la carpeta, respectivamente

### 6.2 Mantenimiento
- [ ] Documentar aquí cómo actualizar: `git -C wd-llm-caption-cli pull` y después reinstalar los requirements repitiendo la verificación de torch de la Fase 2

### Notas de Decisiones Técnicas — Fase 6
- Se usan `.bat` en lugar de accesos directos o de un instalador: son dos archivos de texto y no añaden dependencias.

---

## Registro de Cambios

| Fecha | Fase | Cambio |
|-------|------|--------|
| 2026-09-27 | 0 | Plan creado; prerrequisitos verificados (Git 2.49, Python 3.10, RTX 5070 12 GB, 126 GB libres) |
| 2026-09-27 | 1 | Clonado upstream @ `10c6ae0`; venv Python 3.10.6 creado; `venv/` excluido vía `.git/info/exclude` |
| 2026-09-27 | 2 | torch 2.11.0+cu128 OK en RTX 5070; bitsandbytes subido de 0.44.1 a 0.50.2 (0.44.1 no soporta sm_120) |
| 2026-09-27 | 3 | WD tagger OK en CUDA; añadido `onnx==1.17.0` (faltaba); creado `README.md` con observaciones |
| 2026-09-27 | 4 | Florence-2 OK (2.6 GB VRAM, ~2 s/img); añadido `einops`; GUI OK con gradio 5.50 + hub <1.0 (gradio 6 rompía transformers) |
| 2026-09-27 | 5/6 | Fase 5 descartada. Creado `tagger\` (app.py + iniciar.bat + modelo copiado + venv propio sin torch): imagen → prompt de etiquetas, ~0.1 s/img en GPU. Fix: añadir `nvidia\*\bin` al PATH para las sublibrerías de cuDNN |

---

## Decisiones de Diseño Globales

| Decisión | Alternativas consideradas | Razón |
|----------|--------------------------|-------|
| Instalar desde el clon con venv | `pip install wd-llm-caption` global | El clon permite leer el código, actualizar con `git pull` y aislar las dependencias sin tocar el Python 3.9 del sistema |
| PyTorch ≥ 2.7 con cu128 | torch 2.5.0 con cu124 (el que indica el README) | La 2.5 no incluye kernels para Blackwell (sm_120), así que la RTX 5070 no funcionaría |
| Python 3.10 | 3.11 / 3.12 | Ya está instalado y es la versión que declara el proyecto; minimiza problemas con las ruedas de dependencias |
| Florence-2 como primer LLM | Llama 3.2 11B (el que usa el proyecto por defecto) | Ocupa ~1–2 GB, sin licencia gated; valida el pipeline con el menor riesgo |
| Cuantización 4bit para ≥7B | Precisión completa (bf16) | En bf16 un modelo de 7–11B necesita 16–22 GB, más que los 12 GB disponibles |
| No modificar upstream | Hacer un fork con parches | Uso doméstico: seguir el upstream sin mantener un fork cuesta menos |
