# MSV para Profedex

import comentarios_por_categoria as datos

import re
import unicodedata
import numpy as np
from collections import Counter
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.metrics import classification_report, accuracy_score, multilabel_confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.multiclass import OneVsRestClassifier

import json

# 1. Cargar palabras vacías y normalizarlas
def normalizar_texto(texto):
    texto = texto.lower()
    texto_descompuesto = unicodedata.normalize("NFD", texto)
    texto_noacentos = "".join(c for c in texto_descompuesto if unicodedata.category(c) != "Mn")
    texto_normalizado = re.sub(r"[^a-zA-Z0-9\s]", "", texto_noacentos)
    return texto_normalizado

with open("stopwords-es.txt", "r", encoding="utf-8") as f:
  stopwords_es = f.read()

PALABRAS_VACIAS = set(normalizar_texto(stopwords_es).split())

# 2. Normalización de comentarios
def normalizar_comentario(comentario):
  return [palabra for palabra in normalizar_texto(comentario).split() if palabra not in PALABRAS_VACIAS]


#2.1 Definición de grupos de comentarios por categoría
unificados = defaultdict(set)
for texto, etiquetas in datos.comentarios_etiquetados:
    unificados[texto.strip()].update(etiquetas)

grupos = {
  "Dominio de la materia":datos.comentarios_dominio_de_la_materia,
  "Evaluación y actividades":datos.comentarios_evaluacion_actividades,
  "Explicación y claridad":datos.comentarios_explicacion_claridad,
  "Organización y cumplimiento":datos.comentarios_organizacion_cumplimiento,
  "Trato y atención al estudiante":datos.comentarios_trato_atencion_al_estudiante,
  "Comentarios groseros":datos.comentarios_groserias,
}

#2.2 Construcción del dataset de comentarios y categorías
def construir_dataset(lista_etiquetada):
    vistos = {}
    duplicados = 0
    vacios = 0

    for comentario, lista_categorias in lista_etiquetada:
        clave = " ".join(normalizar_comentario(comentario))
        if not clave:
            vacios += 1
            continue
        if clave in vistos:
            duplicados += 1
            vistos[clave][1].update(lista_categorias)
        else:
            vistos[clave] = [comentario, set(lista_categorias)]

    textos = [v[0] for v in vistos.values()]
    categorias = [sorted(v[1]) for v in vistos.values()]

    print(f"Comentarios sin duplicados: {len(textos)}")
    print(f"  Duplicados eliminados: {duplicados}")
    print(f"  Vacíos tras normalizar (eliminados): {vacios}")
    print("Comentarios por categoría:")
    for cat, n in sorted(Counter(cat for cats in categorias for cat in cats).items()):
        print(f"  - {cat}: {n}")
    print()
    return textos, categorias


comentarios, categorias = construir_dataset(datos.comentarios_etiquetados)
mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(categorias)
clases=list(mlb.classes_)

# 2.3 División de datos en entrenamiento y prueba
idx_groserias = clases.index("Comentarios groseros")
X_train, X_test, y_train, y_test = train_test_split(
    comentarios, Y, test_size=0.2, random_state=42, stratify=Y[:, idx_groserias]
)

# 3. Vectorización de comentarios y entrenamiento del modelo SVM con validación cruzada
ensamble = Pipeline([
   ("vec",TfidfVectorizer(preprocessor=normalizar_texto, stop_words=list(PALABRAS_VACIAS), norm="l2",ngram_range=(1,2),min_df=2,binary=True,token_pattern=r"\S+",use_idf=False)),
   ("svm",OneVsRestClassifier(LinearSVC(class_weight="balanced",random_state=42))),
])

parametros = {
  "vec__ngram_range": [(1, 1), (1, 2)],
  "vec__min_df": [1],
  "svm__estimator__C": [0.01, 0.1, 1, 10],
}


validacion = KFold(n_splits=5, shuffle=True, random_state=42)

busqueda = GridSearchCV(ensamble, parametros, cv=validacion, scoring="f1_macro")
busqueda.fit(X_train, y_train)

print(f"Mejores parámetros: {busqueda.best_params_}")
print("Validación cruzada: 5 folds, métrica f1_macro")
print(f"F1 macro (validación cruzada): {busqueda.best_score_:.4f}\n")

#3.1 Evaluación del modelo en el conjunto de prueba
mejor_modelo = busqueda.best_estimator_
predicciones_test=mejor_modelo.predict(X_test)

print(f"Exactitud por etiqueta: {(y_test == predicciones_test).mean():.2%}\n")
print(f"Exactitud general: {accuracy_score(y_test, predicciones_test):.2%}\n")
print(classification_report(y_test, predicciones_test, zero_division=0, target_names=clases))

clases=list(mlb.classes_)
matriz=multilabel_confusion_matrix(y_test, predicciones_test)
print("Matrices de confusión:")
for clase, submatriz in zip(clases, matriz):
    tn, fp, fn, tp = submatriz.ravel()
    print(f"{clase:<32} | TN:{tn:>3}  FP:{fp:>3}  FN:{fn:>3}  TP:{tp:>3}")

#3.2 Predicción de categoría para un nuevo comentario
nuevo_comentario = "El profesor explica los conceptos de manera clara y responde a todas las preguntas de los estudiantes."

categoria_predicha = mlb.inverse_transform(mejor_modelo.predict([nuevo_comentario]))[0]
puntajes = mejor_modelo.decision_function([nuevo_comentario])[0]

print(f"Comentario: '{nuevo_comentario}'")
print(f"Categorías asignadas: {categoria_predicha}")
for cate, pts in zip(clases, puntajes):
    print(f"  - {cate}: {pts:+.4f}")
if puntajes.max() < 0:
   print("  Ningún puntaje es positivo: el comentario probablemente no encaja en ninguna categoria.")
print()

#4. Guardar pesos de palabras y sesgos por clase en un archivo JSON
vectorizador = mejor_modelo.named_steps["vec"]
svm=mejor_modelo.named_steps["svm"]

vocabulario = vectorizador.get_feature_names_out()
pesos_palabras = np.vstack([est.coef_[0] for est in svm.estimators_]).T
sesgos = [round(float(est.intercept_[0]), 6) for est in svm.estimators_]

libro_pesos ={}
for palabra, peso in zip(vocabulario, pesos_palabras):
    lista_p = [round(float(p), 6) for p in peso]
    if any(p != 0 for p in lista_p):
        libro_pesos[palabra] = lista_p

datos_pesos = {
   "Categorias": clases,
   "Sesgos": sesgos,
   "Rango_ngramas":list(vectorizador.ngram_range),
   "Palabras_vacias": sorted(PALABRAS_VACIAS),
   "Pesos": libro_pesos
}
with open("pesos_palabras.json", "w", encoding="utf-8") as f:
    json.dump(datos_pesos, f, ensure_ascii=False, indent=2)

print("Forma de coef_ (palabras x clases):", pesos_palabras.shape)
print("Sesgos por clase:", sesgos)