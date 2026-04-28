# Proyecto_NLP
Proyecto de Procesamiento del Lenguaje Natural donde se analizan varios aspectos de un corpus creado a partir de varios subreddits:

- r/Anime
- r/Books
- r/MentalHealth
- r/Relationships
- r/TechSupport
- r/Politics

Las tareas realizadas fueron:
- Extracción de submissions de los subreddits elegidos, preprocesado del texto extraído y métricas de interés.
- Clasificación de comentarios para determinar subreddit de origen.
- Similitud entre hilos.
- Análisis de subjetividad.
- Generación de resumen con SLMs.
- Detección de lenguaje inapropiado con distintos enfoques (ZSL, FSL, Chain-of-Thought) con SLMs.

La mayoría de documentos **.ipynb** que cubren cada apartado son autoexplicativos, es decir, se desarrolla los procedimientos realizados y se analizan los resultados obtenidos en cada uno.

```shell
├── apartados
│   ├── 1.1. extraccion_filtrado.ipynb
│   ├── 1.2. metricas.ipynb
│   ├── 1.3. preprocess.ipynb
│   ├── 2. subreddit_classifier.ipynb
│   ├── 3.1. similar_threads.ipynb
│   ├── 3.2. hilos_similares_sentence_embeddings.ipynb
│   ├── 4. subjetivity_analyzer.ipynb
│   ├── 5.1. summaries_subreddit.ipynb
│   ├── 5.2. post_procesado_resumenes.ipynb
│   ├── 6_Detección_de_contenido_inapropiado.ipynb
│   └── BM25.py
├── data
│   ├── CREA_80000.txt
│   ├── datos_filtrados.zip
│   └── datos_normalizados_regex.zip
├── docs
│   ├── 1.1. extraccion_filtrado.html
│   ├── 1.2. metricas.html
│   ├── 1.3. preprocess.html
│   ├── 2. subreddit_classifier.html
│   ├── 3.1. similar_threads.html
│   ├── 4. subjetivity_analyzer.html
│   └── 5.2. post_procesado_resumenes.html
├── outputs
│   ├── datos_con_resumenes.zip
│   ├── datos_postprocesados-20260426T155634Z-3-001.zip
│   ├── datos_prompt.zip
│   └── datos_subjetivity.zip
└── README.md                                                                                                                         
```
