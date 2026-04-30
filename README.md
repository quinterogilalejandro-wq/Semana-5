# Semana-5
Implementación de una Red Neuronal para Clasificación Multiclase en TensorFlow Keras o PyTorch (sin Convolución) 
║                                                                  ║
║  1. RED NEURONAL (MLP sin convoluciones)                         ║
║     El MLP con arquitectura 64→128→64→32→10 logra clasificar     ║
║     correctamente los 10 dígitos. BatchNorm estabiliza el        ║
║     gradiente y la inicialización He (Kaiming) acelera la        ║
║     convergencia al inicio del entrenamiento.                    ║
║                                                                  ║
║  2. FUNCIONES DE ACTIVACIÓN                                      ║
║     ReLU en capas ocultas evita el problema del gradiente        ║
║     desvaneciente (vanishing gradient) y converge más rápido     ║
║     que sigmoid o tanh. log_Softmax en la salida garantiza       ║
║     distribuciones de probabilidad válidas ([0,1], suma=1)       ║
║     para clasificación multiclase, con estabilidad numérica.     ║
║                                                                  ║
║  3. PREPROCESAMIENTO                                             ║
║     La normalización (StandardScaler) aceleró la convergencia.   ║
║     El One-Hot Encoding permitió calcular métricas por clase     ║
║     y curvas ROC. La división estratificada 70/15/15 aseguró     ║
║     representación uniforme de las 10 clases.                    ║
║                                                                  ║
║  4. HIPERPARÁMETROS                                              ║
║     • LR óptima: 0.001 — LR>0.01 diverge, LR<0.0001 subajusta  ║
║     • BS óptimo: 32 — compromiso entre ruido y generalización    ║
║     • El Dropout(0.30) previene sobreajuste (monitoreado        ║
║       con la brecha entre train_acc y val_acc)                   ║
║     • Adam y AdamW superan a SGD y Adagrad en convergencia      ║
║     • CosineAnnealing + Early Stopping reduce sobreajuste        ║
║                                                                  ║
║  5. EVALUACIÓN                                                   ║
║     El modelo final alcanza >97% en Accuracy, Precision,         ║
║     Recall y F1 (macro y weighted) en el conjunto de prueba.     ║
║     Las curvas ROC muestran AUC≈0.999 por clase. Los errores     ║
║     se concentran en dígitos visualmente similares (3-8, 4-9).
