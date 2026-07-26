# Clasificador de Hongos: Comestible vs Venenoso 🍄

Red neuronal convolucional (CNN) con **Transfer Learning** (MobileNetV2 preentrenado en ImageNet) para clasificar imágenes de hongos como **comestibles** o **venenosos**.

> ⚠️ **Advertencia importante:** este proyecto es un ejercicio de aprendizaje de Machine Learning y **no debe usarse como herramienta real para decidir si un hongo es seguro para consumir**. La identificación de hongos silvestres requiere el criterio de un micólogo o experto certificado; un error de clasificación puede tener consecuencias graves para la salud. El propio script de inferencia (`app_mb.py`) muestra este aviso al usuario.

## 🧠 Cómo funciona

1. Se parte de **MobileNetV2** preentrenado en ImageNet, congelando sus pesos (Transfer Learning) para aprovechar su conocimiento previo de bordes, texturas y formas.
2. Se agregan capas densas propias (`GlobalAveragePooling2D` → `Dense(256)` → `Dropout` → `Dense(128)` → `Dropout` → `Dense(1, sigmoid)`) para adaptar el modelo a la clasificación binaria específica de este dataset.
3. Se entrena solo esa "cabeza" nueva del modelo, mientras el resto de MobileNetV2 permanece congelado.
4. La salida es un valor entre 0 y 1: cercano a 0 → comestible, cercano a 1 → venenoso. Se usa un umbral de **0.6** (en vez de 0.5) para ser más conservador, ya que es preferible dudar de un hongo comestible que confiar erróneamente en uno venenoso.

## 🗂️ Estructura del proyecto

```
Hongos/
├── cnn_hongos_mb.py           # Script de entrenamiento del modelo
├── app_mb.py                  # Script de inferencia (clasifica una imagen dada)
├── modelo_hongosmobile.keras  # Modelo ya entrenado, listo para usar
└── dataset/                   # (no incluido en el repo, ver sección de abajo)
    └── train/
        ├── edible/             # Imágenes de hongos comestibles
        └── poisonous/          # Imágenes de hongos venenosos
```

## 🧩 Tecnologías utilizadas

- **Python**
- **TensorFlow / Keras**
- **MobileNetV2** (Transfer Learning)
- **Matplotlib** (visualización del resultado)
- **NumPy**

## 📁 Sobre el dataset

El dataset **no está incluido en este repositorio** por su peso. Para entrenar el modelo tú mismo, necesitas organizar tus imágenes así:

```
dataset/train/
├── edible/       # todas las imágenes de hongos comestibles
└── poisonous/    # todas las imágenes de hongos venenosos
```

`ImageDataGenerator` se encarga de dividir automáticamente ese conjunto en entrenamiento (80%) y validación (20%) mediante `validation_split=0.2`.

> Existen datasets públicos de hongos comestibles/venenosos en plataformas como Kaggle; cualquiera que respete esta misma estructura de carpetas (`edible/` y `poisonous/`) funcionará con este script sin modificaciones.

## ▶️ Cómo usarlo

### Requisitos
```bash
pip install tensorflow numpy matplotlib
```

### Opción 1: Usar el modelo ya entrenado
El repo incluye `modelo_hongosmobile.keras` ya entrenado. Solo necesitas correr el script de inferencia:

```bash
python app_mb.py
```

El programa te pedirá la ruta de una imagen, la analizará y mostrará:
- La imagen con el resultado superpuesto (comestible/venenoso y el nivel de confianza).
- El detalle en consola.

> ⚠️ Antes de ejecutarlo, ajusta la ruta del modelo en `app_mb.py` (actualmente apunta a una ruta local de ejemplo: `C:\Users\hecto\...`) para que coincida con la ubicación de `modelo_hongosmobile.keras` en tu equipo.

### Opción 2: Entrenar el modelo desde cero
1. Organiza tu dataset como se describe arriba.
2. Ajusta la ruta del dataset dentro de `cnn_hongos_mb.py` (también apunta actualmente a una ruta local de ejemplo).
3. Ejecuta:
   ```bash
   python cnn_hongos_mb.py
   ```
4. Al finalizar, se generará un nuevo archivo `modelo_hongosmobile.keras`.

## ⚙️ Detalles de entrenamiento

- **Aumento de datos (data augmentation):** rotación, zoom, shear, desplazamiento, flip horizontal y variación de brillo — para simular hongos fotografiados en distintos ángulos y condiciones de luz.
- **Balanceo de clases:** se penaliza el doble el error al clasificar un hongo venenoso como comestible (`class_weight`), dado que ese tipo de error es más grave.
- **Callbacks:**
  - `EarlyStopping`: detiene el entrenamiento si el modelo deja de mejorar (paciencia de 5 épocas).
  - `ReduceLROnPlateau`: reduce la tasa de aprendizaje si el entrenamiento se estanca.
- **Métricas:** accuracy, precision y recall (relevantes para no subestimar los falsos negativos en hongos venenosos).

## 👥 Autores

- Hector Ramirez 

## 📄 Licencia

Proyecto de uso educativo, enfocado en la práctica de Transfer Learning con CNNs. 
