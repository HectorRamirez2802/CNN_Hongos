# -----------------------------------------------------------------------------------------------------------------------------
# Importacion de librerias
# Tensorflow y keras se utilizan para cargar y ejecutar el modelo de IA
import tensorflow as tf

# Funcion para cargar el modelo entrenado
from tensorflow.keras.models import load_model

# Herramientas para procesamiento de imagenes
from tensorflow.keras.preprocessing import image

# Libreria para operaciones matematicas y arreglos
import numpy as np

# Libreria para mostrar imagenes y resultados
import matplotlib.pyplot as plt

# Libreria para verificar rutas y archivos
import os

# --------------------------------------------------------------------------------------------------------------
# Carga el modelo entrenado
# CAMBIO: Se carga el nuevo modelo de hongos
modelo = load_model(r"C:\Users\hecto\OneDrive\Documents\machine learning\Proyectos\Hongos\modelo_hongosmobile.keras")

# Mensaje de confirmacion
print("\n===================================")
print("   MODELO CARGADO CORRECTAMENTE   ")
print("===================================")

# -------------------------------------------------------------------------------------------------------------------
# Funcion para analizar hongos
# CAMBIO: Se renombró la función y se actualizaron los mensajes
def predecir_hongo(ruta_imagen):
    """
    Esta función recibe la ruta de una imagen de un hongo
    y utiliza la CNN para determinar si es comestible o venenoso.
    """
    # ---------------------------------------------------------------------------------------------------------------
    # Verificar si el archivo realmente existe
    if not os.path.exists(ruta_imagen):
        print("\nERROR: Imagen no encontrada")
        return

    print("\n===================================")
    print("      ANALIZANDO HONGO            ")
    print("===================================")

    # ----------------------------------------------------------------------------------------------------------------
    # Cargar imagen y redimensionar
    img = image.load_img(
        ruta_imagen,
        target_size=(224, 224)
    )

    # ----------------------------------------------------------------------------------------------------------------
    # Convertir la imagen a arreglo numerico
    img_array = image.img_to_array(img)

    # ----------------------------------------------------------------------------------------------------------------
    # Normalizar imagen
    # Los valores de pixeles se convierten de rango 0-255 a rango 0-1
    img_array = img_array / 255.0

    # ----------------------------------------------------------------------------------------------------------------
    # Agregar dimension extra
    # La CNN espera multiples imagenes a la vez, se agrega dimension batch
    img_array = np.expand_dims(img_array, axis=0)

    # ----------------------------------------------------------------------------------------------------------------
    # Realizar la prediccion
    prediccion = modelo.predict(img_array)

    # Se obtiene el valor numerico de salida
    probabilidad = float(prediccion[0][0])

    # Muestra valor generado por la IA
    print(f"\nValor generado por la CNN: {probabilidad:.4f}")

    # ----------------------------------------------------------------------------------------------------------------
    # Mostrar imagen del hongo
    plt.figure(figsize=(8, 8))
    plt.imshow(img)
    plt.axis("off")

    # ----------------------------------------------------------------------------------------------------------------
    # Interpretacion del resultado

    # CAMBIO: Umbral subido a 0.6 (más conservador)
    # Es preferible dudar de un hongo comestible que confiar en uno venenoso
    # - COMESTIBLE = 0
    # - VENENOSO   = 1
    if probabilidad >= 0.6:

        resultado = "⚠️ HONGO VENENOSO"

        plt.title(
            f"{resultado}\nProbabilidad de ser venenoso: {probabilidad:.2%}",
            fontsize=15,
            color="red",
            fontweight='bold'
        )

        print("\n===================================")
        print("      RESULTADO DEL ANÁLISIS      ")
        print("===================================")
        print("⚠️  HONGO VENENOSO")
        print(f"Probabilidad de ser venenoso: {probabilidad:.2%}")
        print("\n¡NO CONSUMIR ESTE HONGO!")

    else:

        resultado = "✅ HONGO COMESTIBLE"

        # Confianza de que es comestible
        confianza = 1 - probabilidad

        plt.title(
            f"{resultado}\nConfianza: {confianza:.2%}",
            fontsize=15,
            color="green",
            fontweight='bold'
        )

        print("\n===================================")
        print("      RESULTADO DEL ANÁLISIS      ")
        print("===================================")
        print("✅  HONGO COMESTIBLE")
        print(f"Confianza: {confianza:.2%}")
        # CAMBIO: Se agrega advertencia aunque sea comestible
        print("\nNota: Siempre confirma con un experto antes de consumir.")

    # Mostrar imagen con resultado
    plt.show()


# ----------------------------------------------------------------------->>
# Bucle principal del programa
while True:
    print("\n===================================")
    print("   SISTEMA DETECTOR DE HONGOS     ")
    print("  Comestible  vs  Venenoso        ")
    print("===================================")

    # CAMBIO: Mensaje actualizado para hongos
    ruta = input(
        "\nIngrese la ruta de la imagen del hongo\n(Ejemplo: hongo.jpg): "
    )

    predecir_hongo(ruta)

    opcion = input("\n¿Desea analizar otro hongo? (s/n): ")
    if opcion.lower() != "s":
        print("\n===================================")
        print("       PROGRAMA FINALIZADO        ")
        print("===================================")
        break