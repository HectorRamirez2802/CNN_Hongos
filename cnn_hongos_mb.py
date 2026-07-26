# CNN con Transfer Learning para clasificación de hongos
# Detecta si un hongo es: COMESTIBLE o VENENOSO
# Utiliza MobileNetV2 preentrenado con ImageNet (Transfer Learning)

# ----------------------------------------------------------------------->>
# Importacion de librerias

# Tensorflow: Framework para deep learning
import tensorflow as tf

# Modelo funcional de Keras
from tensorflow.keras.models import Model

# Capas utilizadas para construir la red neuronal
from tensorflow.keras.layers import (
    # Capa totalmente conectada
    Dense,
    # Capa para reducir overfitting
    Dropout,
    # Convierte mapas de características en vectores
    GlobalAveragePooling2D,
    # Define la entrada del modelo
    Input
)

# Herramienta para cargar y transformar imágenes
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Modelo pre entrenado MobileNetV2
from tensorflow.keras.applications import MobileNetV2

# Callbacks para controlar el entrenamiento
from tensorflow.keras.callbacks import (
    # Detiene entrenamiento automáticamente
    EarlyStopping,
    # Reduce automáticamente la tasa de aprendizaje
    ReduceLROnPlateau
)

# ----------------------------------------------------------------------->>
# Preprocesamiento de imágenes

train_datagen = ImageDataGenerator(
    # Normalizar valores de píxeles de 0-255 a 0-1
    rescale=1./255,
    # Rotación aleatoria (hongos fotografiados desde distintos ángulos)
    rotation_range=40,
    # Zoom aleatorio
    zoom_range=0.3,
    # Distorsión geométrica
    shear_range=0.2,
    # Desplazamiento horizontal
    width_shift_range=0.2,
    # Desplazamiento vertical
    height_shift_range=0.2,
    # Voltear imágenes horizontalmente
    horizontal_flip=True,
    # Cambios de brillo (hongos en distintas condiciones de luz)
    brightness_range=[0.7, 1.3],
    # Reservar 20% para validación
    validation_split=0.2
)

# ----------------------------------------------------------------------->>
# Dataset de entrenamiento

# Cargar imágenes desde:
# dataset/train/
#       - edible/      ← hongos comestibles
#       - poisonous/   ← hongos venenosos
train_dataset = train_datagen.flow_from_directory(
    # Ruta del dataset
    r'C:\Users\hecto\OneDrive\Documents\machine learning\Proyectos\Hongos\dataset\train',
    # MobileNetV2 fue entrenado con imágenes de 224x224
    target_size=(224, 224),
    # Número de imágenes por lote
    batch_size=16,
    # Clasificación binaria
    class_mode='binary',
    # Imágenes RGB (el color es importante para identificar hongos)
    color_mode='rgb',
    # Usar conjunto de entrenamiento
    subset='training'
)

# ----------------------------------------------------------------------->>
# Dataset de validación

val_dataset = train_datagen.flow_from_directory(
    r'C:\Users\hecto\OneDrive\Documents\machine learning\Proyectos\Hongos\dataset\train',
    target_size=(224, 224),
    batch_size=16,
    class_mode='binary',
    color_mode='rgb',
    subset='validation'
)

# ----------------------------------------------------------------------->>
# Verificar clases detectadas
# Debe mostrar:
# - edible    = 0
# - poisonous = 1
print("\nCLASES DETECTADAS:")
print(train_dataset.class_indices)

# ----------------------------------------------------------------------->>
# Balanceo de clases

# Se penaliza más el error en hongos venenosos
# Es más grave clasificar un venenoso como comestible que al revés
class_weight = {
    # Clase comestible
    0: 1.0,
    # Clase venenosa (error más grave)
    1: 2.0
}

# ----------------------------------------------------------------------->>
# Cargar modelo base

# MobileNetV2 ya conoce bordes, texturas, formas y objetos
# Transfer Learning reutiliza ese conocimiento para identificar hongos
base_model = MobileNetV2(
    # Pesos pre entrenados con 1.2 millones de imágenes de ImageNet
    weights='imagenet',
    # Eliminar capas finales originales (eran para 1000 clases)
    include_top=False,
    # MobileNetV2 requiere entrada de 224x224
    input_shape=(224, 224, 3)
)

# ----------------------------------------------------------------------->>
# Congelar pesos del modelo base

# Evita modificar el conocimiento previo de MobileNetV2
# Solo entrenaremos las capas nuevas que agregamos
base_model.trainable = False

# ----------------------------------------------------------------------->>
# Crear modelo funcional

# Definir entrada
inputs = Input(shape=(224, 224, 3))

# Pasar imagen al modelo base (training=False porque está congelado)
x = base_model(inputs, training=False)

# Convertir mapas de características en un vector
x = GlobalAveragePooling2D()(x)

# Primera capa densa
x = Dense(256, activation='relu')(x)

# Dropout para reducir overfitting
x = Dropout(0.5)(x)

# Segunda capa densa
x = Dense(128, activation='relu')(x)

# Segundo Dropout
x = Dropout(0.3)(x)

# Capa de salida binaria
# Sigmoid devuelve:
# - Cercano a 0 = COMESTIBLE
# - Cercano a 1 = VENENOSO
outputs = Dense(1, activation='sigmoid')(x)

# Crear modelo completo
modelo = Model(inputs, outputs)

# ----------------------------------------------------------------------->>
# Compilar modelo

modelo.compile(
    # Algoritmo de optimización
    optimizer='adam',
    # Función de pérdida para clasificación binaria
    loss='binary_crossentropy',
    # Métricas de evaluación
    metrics=[
        # Precisión general
        'accuracy',
        # De los que predijo venenoso ¿cuántos realmente lo eran?
        tf.keras.metrics.Precision(name='precision'),
        # De todos los venenosos reales ¿cuántos detectó?
        tf.keras.metrics.Recall(name='recall')
    ]
)

# ----------------------------------------------------------------------->>
# Callbacks

# EarlyStopping detiene el entrenamiento si el modelo deja de mejorar
early_stop = EarlyStopping(
    monitor='val_loss',
    # Con Transfer Learning converge rápido, patience de 5 es suficiente
    patience=5,
    # Restaurar los mejores pesos encontrados
    restore_best_weights=True
)

# ReduceLROnPlateau reduce el learning rate cuando el entrenamiento se estanca
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    # Reducir learning rate al 20%
    factor=0.2,
    # Esperar 2 épocas
    patience=2,
    # Valor mínimo permitido
    min_lr=0.00001
)

# ----------------------------------------------------------------------->>
# Entrenamiento del modelo

# Con Transfer Learning 15 épocas son suficientes
# MobileNetV2 ya sabe ver, solo aprende a distinguir hongos
modelo.fit(
    # Dataset de entrenamiento
    train_dataset,
    # Dataset de validación
    validation_data=val_dataset,
    # Épocas máximas (EarlyStopping detiene antes si converge)
    epochs=15,
    # Callbacks automáticos
    callbacks=[early_stop, reduce_lr],
    # Balanceo de clases
    class_weight=class_weight
)

# ----------------------------------------------------------------------->>
# Guardar modelo entrenado

modelo.save(r"C:\Users\hecto\OneDrive\Documents\machine learning\Proyectos\Hongos\modelo_hongosmobile.keras")

print("\n===================================")
print("   MODELO ENTRENADO CORRECTAMENTE  ")
print(" Hongos: Comestible vs Venenoso    ")
print("  (Transfer Learning MobileNetV2)  ")
print("===================================")