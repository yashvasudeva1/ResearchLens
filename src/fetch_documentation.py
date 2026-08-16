import hashlib
import json
import re
import time
from collections import deque
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ---------------------------------------------------------------------------
# ResearchLens documentation registry
#
# Add new sources here as:
#   add_doc("id", "Name", "https://official-docs/", "category")
#
# The crawler below remains generic: it stays inside the configured
# documentation prefix and writes JSONL files under data/raw/<library>/.
# ---------------------------------------------------------------------------

DOCUMENTATIONS = {}


def add_doc(library_id, name, start_url, category):
    start_url = start_url.rstrip("/") + "/"
    DOCUMENTATIONS[library_id] = {
        "name": name,
        "start_url": start_url,
        "allowed_prefix": start_url,
        "category": category,
    }


# =============================== PYTHON =====================================
for item in [
    ("python", "Python", "https://docs.python.org/3/"),
    ("pip", "pip", "https://pip.pypa.io/en/stable/"),
    ("uv", "uv", "https://docs.astral.sh/uv/"),
    ("poetry", "Poetry", "https://python-poetry.org/docs/"),
    ("pdm", "PDM", "https://pdm-project.org/latest/"),
    ("conda", "Conda", "https://docs.conda.io/projects/conda/en/latest/"),
    ("virtualenv", "virtualenv", "https://virtualenv.pypa.io/en/latest/"),
    ("ruff", "Ruff", "https://docs.astral.sh/ruff/"),
    ("black", "Black", "https://black.readthedocs.io/en/stable/"),
    ("mypy", "mypy", "https://mypy.readthedocs.io/en/stable/"),
    ("pyright", "Pyright", "https://microsoft.github.io/pyright/"),
    ("pytest", "pytest", "https://docs.pytest.org/en/stable/"),
    ("hypothesis", "Hypothesis", "https://hypothesis.readthedocs.io/en/latest/"),
    ("pydantic", "Pydantic", "https://docs.pydantic.dev/latest/"),
    ("loguru", "Loguru", "https://loguru.readthedocs.io/en/stable/"),
]:
    add_doc(*item, "python")


# ============================ DATA ANALYSIS =================================
for item in [
    ("numpy", "NumPy", "https://numpy.org/doc/stable/"),
    ("pandas", "pandas", "https://pandas.pydata.org/docs/"),
    ("polars", "Polars", "https://docs.pola.rs/"),
    ("scipy", "SciPy", "https://docs.scipy.org/doc/scipy/"),
    ("statsmodels", "statsmodels", "https://www.statsmodels.org/stable/"),
    ("dask", "Dask", "https://docs.dask.org/en/stable/"),
    ("vaex", "Vaex", "https://vaex.io/docs/"),
    ("xarray", "xarray", "https://docs.xarray.dev/en/stable/"),
    ("modin", "Modin", "https://modin.readthedocs.io/en/stable/"),
    ("pingouin", "Pingouin", "https://pingouin-stats.org/build/html/"),
    ("pymc", "PyMC", "https://www.pymc.io/projects/docs/en/stable/"),
    ("arviz", "ArviZ", "https://python.arviz.org/en/stable/"),
    ("lifelines", "lifelines", "https://lifelines.readthedocs.io/en/latest/"),
    ("missingno", "missingno", "https://github.com/ResidentMario/missingno"),
    ("ydata-profiling", "ydata-profiling", "https://docs.profiling.ydata.ai/"),
    ("pandera", "Pandera", "https://pandera.readthedocs.io/en/stable/"),
    ("great-expectations", "Great Expectations", "https://docs.greatexpectations.io/"),
]:
    add_doc(*item, "data_analysis")


# =========================== VISUALIZATION ==================================
for item in [
    ("matplotlib", "Matplotlib", "https://matplotlib.org/stable/"),
    ("seaborn", "Seaborn", "https://seaborn.pydata.org/"),
    ("plotly", "Plotly", "https://plotly.com/python/"),
    ("bokeh", "Bokeh", "https://docs.bokeh.org/en/latest/"),
    ("altair", "Altair", "https://altair-viz.github.io/"),
    ("holoviews", "HoloViews", "https://holoviews.org/"),
    ("panel", "Panel", "https://panel.holoviz.org/"),
    ("streamlit", "Streamlit", "https://docs.streamlit.io/"),
    ("dash", "Dash", "https://dash.plotly.com/"),
    ("gradio", "Gradio", "https://www.gradio.app/main/docs"),
    ("geopandas", "GeoPandas", "https://geopandas.org/en/stable/"),
    ("shapely", "Shapely", "https://shapely.readthedocs.io/en/stable/"),
    ("rasterio", "Rasterio", "https://rasterio.readthedocs.io/en/stable/"),
    ("folium", "Folium", "https://python-visualization.github.io/folium/latest/"),
    ("cartopy", "Cartopy", "https://cartopy.readthedocs.io/stable/"),
    ("osmnx", "OSMnx", "https://osmnx.readthedocs.io/en/stable/"),
]:
    add_doc(*item, "visualization")


# ============================ CLASSICAL ML ==================================
for item in [
    ("scikit-learn", "scikit-learn", "https://scikit-learn.org/stable/"),
    ("xgboost", "XGBoost", "https://xgboost.readthedocs.io/en/stable/"),
    ("lightgbm", "LightGBM", "https://lightgbm.readthedocs.io/en/stable/"),
    ("catboost", "CatBoost", "https://catboost.ai/docs/"),
    ("imbalanced-learn", "imbalanced-learn", "https://imbalanced-learn.org/stable/"),
    ("feature-engine", "Feature-engine", "https://feature-engine.trainindata.com/en/latest/"),
    ("category-encoders", "category_encoders", "https://contrib.scikit-learn.org/category_encoders/"),
    ("tsfresh", "tsfresh", "https://tsfresh.readthedocs.io/en/latest/"),
    ("featuretools", "Featuretools", "https://featuretools.alteryx.com/en/stable/"),
    ("shap", "SHAP", "https://shap.readthedocs.io/en/latest/"),
    ("lime", "LIME", "https://lime-ml.readthedocs.io/en/latest/"),
    ("interpret", "InterpretML", "https://interpret.ml/docs/"),
    ("eli5", "ELI5", "https://eli5.readthedocs.io/en/latest/"),
    ("alibi", "Alibi", "https://docs.seldon.io/projects/alibi/en/latest/"),
    ("autogluon", "AutoGluon", "https://auto.gluon.ai/stable/"),
    ("flaml", "FLAML", "https://microsoft.github.io/FLAML/"),
    ("h2o", "H2O", "https://docs.h2o.ai/"),
]:
    add_doc(*item, "machine_learning")


# ============================ DEEP LEARNING =================================
for item in [
    ("pytorch", "PyTorch", "https://docs.pytorch.org/docs/stable/"),
    ("tensorflow", "TensorFlow", "https://www.tensorflow.org/"),
    ("keras", "Keras", "https://keras.io/"),
    ("jax", "JAX", "https://docs.jax.dev/en/latest/"),
    ("flax", "Flax", "https://flax.readthedocs.io/en/latest/"),
    ("optax", "Optax", "https://optax.readthedocs.io/en/latest/"),
    ("equinox", "Equinox", "https://docs.kidger.site/equinox/"),
    ("haiku", "Haiku", "https://dm-haiku.readthedocs.io/en/latest/"),
    ("pytorch-lightning", "PyTorch Lightning", "https://lightning.ai/docs/pytorch/stable/"),
    ("torchmetrics", "TorchMetrics", "https://lightning.ai/docs/torchmetrics/stable/"),
    ("tensorflow-probability", "TensorFlow Probability", "https://www.tensorflow.org/probability"),
    ("tensorboard", "TensorBoard", "https://www.tensorflow.org/tensorboard"),
    ("deepspeed", "DeepSpeed", "https://www.deepspeed.ai/docs/"),
    ("accelerate", "Hugging Face Accelerate", "https://huggingface.co/docs/accelerate/en/"),
    ("bitsandbytes", "bitsandbytes", "https://huggingface.co/docs/bitsandbytes/en/"),
]:
    add_doc(*item, "deep_learning")


# ============================== NLP =========================================
for item in [
    ("nltk", "NLTK", "https://www.nltk.org/"),
    ("spacy", "spaCy", "https://spacy.io/usage"),
    ("gensim", "Gensim", "https://radimrehurek.com/gensim/"),
    ("stanza", "Stanza", "https://stanfordnlp.github.io/stanza/"),
    ("flair", "Flair", "https://flairnlp.github.io/"),
    ("textblob", "TextBlob", "https://textblob.readthedocs.io/en/dev/"),
    ("sentence-transformers", "Sentence Transformers", "https://sbert.net/"),
    ("bertopic", "BERTopic", "https://maartengr.github.io/BERTopic/"),
    ("keybert", "KeyBERT", "https://maartengr.github.io/KeyBERT/"),
    ("fasttext", "fastText", "https://fasttext.cc/docs/en/"),
    ("textattack", "TextAttack", "https://textattack.readthedocs.io/en/latest/"),
]:
    add_doc(*item, "nlp")


# =========================== TRANSFORMERS ===================================
for item in [
    ("transformers", "Hugging Face Transformers", "https://huggingface.co/docs/transformers/en/"),
    ("datasets", "Hugging Face Datasets", "https://huggingface.co/docs/datasets/en/"),
    ("tokenizers", "Hugging Face Tokenizers", "https://huggingface.co/docs/tokenizers/en/"),
    ("evaluate", "Hugging Face Evaluate", "https://huggingface.co/docs/evaluate/en/"),
    ("peft", "Hugging Face PEFT", "https://huggingface.co/docs/peft/en/"),
    ("trl", "Hugging Face TRL", "https://huggingface.co/docs/trl/en/"),
    ("diffusers", "Hugging Face Diffusers", "https://huggingface.co/docs/diffusers/en/"),
    ("unsloth", "Unsloth", "https://docs.unsloth.ai/"),
    ("axolotl", "Axolotl", "https://docs.axolotl.ai/"),
]:
    add_doc(*item, "generative_ai")


# ============================ TIME SERIES ===================================
for item in [
    ("prophet", "Prophet", "https://facebook.github.io/prophet/docs/quick_start.html"),
    ("darts", "Darts", "https://unit8co.github.io/darts/"),
    ("sktime", "sktime", "https://www.sktime.net/en/stable/"),
    ("pytorch-forecasting", "PyTorch Forecasting", "https://pytorch-forecasting.readthedocs.io/en/stable/"),
    ("gluonts", "GluonTS", "https://ts.gluon.ai/stable/"),
    ("statsforecast", "StatsForecast", "https://nixtlaverse.nixtla.io/statsforecast/"),
    ("neuralforecast", "NeuralForecast", "https://nixtlaverse.nixtla.io/neuralforecast/"),
    ("mlforecast", "MLForecast", "https://nixtlaverse.nixtla.io/mlforecast/"),
    ("pmdarima", "pmdarima", "https://alkaline-ml.com/pmdarima/"),
]:
    add_doc(*item, "time_series")


# ============================== DATABASES ===================================
for item in [
    ("postgresql", "PostgreSQL", "https://www.postgresql.org/docs/"),
    ("mysql", "MySQL", "https://dev.mysql.com/doc/"),
    ("sqlite", "SQLite", "https://www.sqlite.org/docs.html"),
    ("mongodb", "MongoDB", "https://www.mongodb.com/docs/"),
    ("redis", "Redis", "https://redis.io/docs/latest/"),
    ("cassandra", "Apache Cassandra", "https://cassandra.apache.org/doc/latest/"),
    ("neo4j", "Neo4j", "https://neo4j.com/docs/"),
    ("elasticsearch", "Elasticsearch", "https://www.elastic.co/docs"),
    ("opensearch", "OpenSearch", "https://docs.opensearch.org/latest/"),
    ("duckdb", "DuckDB", "https://duckdb.org/docs/stable/"),
    ("clickhouse", "ClickHouse", "https://clickhouse.com/docs/"),
    ("trino", "Trino", "https://trino.io/docs/current/"),
    ("apache-druid", "Apache Druid", "https://druid.apache.org/docs/latest/"),
    ("apache-pinot", "Apache Pinot", "https://docs.pinot.apache.org/"),
]:
    add_doc(*item, "databases")


# ========================= PYTHON DB / API =================================
for item in [
    ("sqlalchemy", "SQLAlchemy", "https://docs.sqlalchemy.org/en/20/"),
    ("sqlmodel", "SQLModel", "https://sqlmodel.tiangolo.com/"),
    ("psycopg", "Psycopg", "https://www.psycopg.org/psycopg3/docs/"),
    ("asyncpg", "asyncpg", "https://magicstack.github.io/asyncpg/current/"),
    ("pymongo", "PyMongo", "https://www.mongodb.com/docs/languages/python/pymongo-driver/current/"),
    ("redis-py", "redis-py", "https://redis.readthedocs.io/en/stable/"),
    ("neo4j-python", "Neo4j Python Driver", "https://neo4j.com/docs/python-manual/current/"),
    ("alembic", "Alembic", "https://alembic.sqlalchemy.org/en/latest/"),
    ("httpx", "HTTPX", "https://www.python-httpx.org/"),
    ("requests", "Requests", "https://requests.readthedocs.io/en/latest/"),
    ("beautifulsoup", "Beautiful Soup", "https://www.crummy.com/software/BeautifulSoup/bs4/doc/"),
    ("scrapy", "Scrapy", "https://docs.scrapy.org/en/latest/"),
    ("playwright-python", "Playwright Python", "https://playwright.dev/python/docs/intro"),
]:
    add_doc(*item, "python_development")


# =========================== DATA ENGINEERING ===============================
for item in [
    ("spark", "Apache Spark", "https://spark.apache.org/docs/latest/"),
    ("beam", "Apache Beam", "https://beam.apache.org/documentation/"),
    ("flink", "Apache Flink", "https://nightlies.apache.org/flink/flink-docs-stable/"),
    ("ray", "Ray", "https://docs.ray.io/en/latest/"),
    ("airflow", "Apache Airflow", "https://airflow.apache.org/docs/apache-airflow/stable/"),
    ("prefect", "Prefect", "https://docs.prefect.io/"),
    ("dagster", "Dagster", "https://docs.dagster.io/"),
    ("luigi", "Luigi", "https://luigi.readthedocs.io/en/stable/"),
    ("mage", "Mage", "https://docs.mage.ai/"),
    ("dbt", "dbt", "https://docs.getdbt.com/"),
    ("airbyte", "Airbyte", "https://docs.airbyte.com/"),
    ("meltano", "Meltano", "https://docs.meltano.com/"),
    ("apache-nifi", "Apache NiFi", "https://nifi.apache.org/documentation/"),
    ("delta-lake", "Delta Lake", "https://docs.delta.io/latest/"),
    ("iceberg", "Apache Iceberg", "https://iceberg.apache.org/docs/latest/"),
    ("hudi", "Apache Hudi", "https://hudi.apache.org/docs/overview/"),
    ("pyarrow", "Apache Arrow / PyArrow", "https://arrow.apache.org/docs/"),
]:
    add_doc(*item, "data_engineering")


# ============================= STREAMING ====================================
for item in [
    ("kafka", "Apache Kafka", "https://kafka.apache.org/documentation/"),
    ("pulsar", "Apache Pulsar", "https://pulsar.apache.org/docs/"),
    ("rabbitmq", "RabbitMQ", "https://www.rabbitmq.com/docs"),
    ("nats", "NATS", "https://docs.nats.io/"),
    ("redpanda", "Redpanda", "https://docs.redpanda.com/"),
]:
    add_doc(*item, "streaming")


# ================================ MLOPS =====================================
for item in [
    ("mlflow", "MLflow", "https://mlflow.org/docs/latest/"),
    ("wandb", "Weights & Biases", "https://docs.wandb.ai/"),
    ("clearml", "ClearML", "https://clear.ml/docs/latest/"),
    ("comet", "Comet", "https://www.comet.com/docs/v2/"),
    ("kubeflow", "Kubeflow", "https://www.kubeflow.org/docs/"),
    ("metaflow", "Metaflow", "https://docs.metaflow.org/"),
    ("zenml", "ZenML", "https://docs.zenml.io/"),
    ("dvc", "DVC", "https://dvc.org/doc"),
    ("lakefs", "lakeFS", "https://docs.lakefs.io/"),
    ("bentoml", "BentoML", "https://docs.bentoml.com/"),
    ("kserve", "KServe", "https://kserve.github.io/website/"),
    ("seldon", "Seldon", "https://docs.seldon.ai/"),
    ("triton", "NVIDIA Triton Inference Server", "https://docs.nvidia.com/deeplearning/triton-inference-server/"),
    ("torchserve", "TorchServe", "https://pytorch.org/serve/"),
]:
    add_doc(*item, "mlops")


# ================================ RAG =======================================
for item in [
    ("langchain", "LangChain", "https://python.langchain.com/docs/"),
    ("langgraph", "LangGraph", "https://langchain-ai.github.io/langgraph/"),
    ("llamaindex", "LlamaIndex", "https://docs.llamaindex.ai/en/stable/"),
    ("haystack", "Haystack", "https://docs.haystack.deepset.ai/docs/"),
    ("dspy", "DSPy", "https://dspy.ai/"),
    ("semantic-kernel", "Semantic Kernel", "https://learn.microsoft.com/en-us/semantic-kernel/"),
    ("qdrant", "Qdrant", "https://qdrant.tech/documentation/"),
    ("pinecone", "Pinecone", "https://docs.pinecone.io/"),
    ("weaviate", "Weaviate", "https://docs.weaviate.io/"),
    ("milvus", "Milvus", "https://milvus.io/docs"),
    ("chroma", "Chroma", "https://docs.trychroma.com/"),
    ("faiss", "FAISS", "https://faiss.ai/"),
    ("pgvector", "pgvector", "https://github.com/pgvector/pgvector"),
    ("lancedb", "LanceDB", "https://lancedb.github.io/lancedb/"),
    ("vespa", "Vespa", "https://docs.vespa.ai/"),
    ("cohere", "Cohere", "https://docs.cohere.com/"),
    ("ragas", "Ragas", "https://docs.ragas.io/"),
    ("deepeval", "DeepEval", "https://deepeval.com/docs/"),
    ("trulens", "TruLens", "https://www.trulens.org/"),
    ("arize-phoenix", "Arize Phoenix", "https://arize.com/docs/phoenix/"),
    ("promptfoo", "Promptfoo", "https://www.promptfoo.dev/docs/"),
]:
    add_doc(*item, "rag_llm")


# =============================== LLM APIs ===================================
for item in [
    ("openai", "OpenAI", "https://platform.openai.com/docs/"),
    ("anthropic", "Anthropic", "https://docs.anthropic.com/"),
    ("gemini", "Google Gemini", "https://ai.google.dev/gemini-api/docs"),
    ("mistral", "Mistral AI", "https://docs.mistral.ai/"),
    ("groq", "Groq", "https://console.groq.com/docs/"),
    ("together", "Together AI", "https://docs.together.ai/"),
    ("fireworks", "Fireworks AI", "https://docs.fireworks.ai/"),
    ("ollama", "Ollama", "https://docs.ollama.com/"),
    ("llama-cpp", "llama.cpp", "https://github.com/ggml-org/llama.cpp"),
    ("vllm", "vLLM", "https://docs.vllm.ai/en/latest/"),
    ("sglang", "SGLang", "https://docs.sglang.ai/"),
    ("tgi", "Hugging Face Text Generation Inference", "https://huggingface.co/docs/text-generation-inference/en/"),
]:
    add_doc(*item, "llm_infrastructure")


# ============================== AI AGENTS ===================================
for item in [
    ("crewai", "CrewAI", "https://docs.crewai.com/"),
    ("autogen", "AutoGen", "https://microsoft.github.io/autogen/"),
    ("pydantic-ai", "PydanticAI", "https://ai.pydantic.dev/"),
    ("openai-agents", "OpenAI Agents SDK", "https://openai.github.io/openai-agents-python/"),
    ("smolagents", "smolagents", "https://huggingface.co/docs/smolagents/en/"),
    ("letta", "Letta", "https://docs.letta.com/"),
    ("ag2", "AG2", "https://docs.ag2.ai/"),
]:
    add_doc(*item, "agents")


# ============================ BACKEND =======================================
for item in [
    ("fastapi", "FastAPI", "https://fastapi.tiangolo.com/"),
    ("django", "Django", "https://docs.djangoproject.com/en/stable/"),
    ("flask", "Flask", "https://flask.palletsprojects.com/en/stable/"),
    ("starlette", "Starlette", "https://www.starlette.io/"),
    ("sanic", "Sanic", "https://sanic.dev/en/"),
    ("tornado", "Tornado", "https://www.tornadoweb.org/en/stable/"),
    ("django-rest-framework", "Django REST Framework", "https://www.django-rest-framework.org/"),
    ("nestjs", "NestJS", "https://docs.nestjs.com/"),
    ("express", "Express", "https://expressjs.com/"),
    ("fastify", "Fastify", "https://fastify.dev/docs/latest/"),
    ("hono", "Hono", "https://hono.dev/docs/"),
    ("spring", "Spring Framework", "https://docs.spring.io/spring-framework/reference/"),
    ("spring-boot", "Spring Boot", "https://docs.spring.io/spring-boot/index.html"),
    ("quarkus", "Quarkus", "https://quarkus.io/guides/"),
    ("gin", "Gin", "https://gin-gonic.com/docs/"),
    ("echo", "Echo", "https://echo.labstack.com/docs"),
    ("axum", "Axum", "https://docs.rs/axum/latest/axum/"),
    ("actix-web", "Actix Web", "https://actix.rs/"),
]:
    add_doc(*item, "backend")


# ============================== FRONTEND ====================================
for item in [
    ("react", "React", "https://react.dev/"),
    ("nextjs", "Next.js", "https://nextjs.org/docs"),
    ("vue", "Vue", "https://vuejs.org/guide/"),
    ("nuxt", "Nuxt", "https://nuxt.com/docs"),
    ("angular", "Angular", "https://angular.dev/"),
    ("svelte", "Svelte", "https://svelte.dev/docs/"),
    ("sveltekit", "SvelteKit", "https://svelte.dev/docs/kit/"),
    ("astro", "Astro", "https://docs.astro.build/"),
    ("typescript", "TypeScript", "https://www.typescriptlang.org/docs/"),
    ("tailwind", "Tailwind CSS", "https://tailwindcss.com/docs"),
    ("mui", "Material UI", "https://mui.com/material-ui/getting-started/"),
    ("radix", "Radix UI", "https://www.radix-ui.com/primitives/docs/overview/introduction"),
    ("shadcn", "shadcn/ui", "https://ui.shadcn.com/docs"),
    ("zustand", "Zustand", "https://zustand.docs.pmnd.rs/"),
    ("redux", "Redux", "https://redux.js.org/"),
    ("tanstack-query", "TanStack Query", "https://tanstack.com/query/latest/docs/framework/react/overview"),
    ("playwright", "Playwright", "https://playwright.dev/docs/intro"),
    ("cypress", "Cypress", "https://docs.cypress.io/"),
]:
    add_doc(*item, "frontend")


# ================================ DEVOPS ====================================
for item in [
    ("git", "Git", "https://git-scm.com/doc"),
    ("github", "GitHub", "https://docs.github.com/"),
    ("docker", "Docker", "https://docs.docker.com/"),
    ("kubernetes", "Kubernetes", "https://kubernetes.io/docs/"),
    ("helm", "Helm", "https://helm.sh/docs/"),
    ("argo-cd", "Argo CD", "https://argo-cd.readthedocs.io/en/stable/"),
    ("terraform", "Terraform", "https://developer.hashicorp.com/terraform/docs"),
    ("opentofu", "OpenTofu", "https://opentofu.org/docs/"),
    ("pulumi", "Pulumi", "https://www.pulumi.com/docs/"),
    ("ansible", "Ansible", "https://docs.ansible.com/"),
    ("jenkins", "Jenkins", "https://www.jenkins.io/doc/"),
    ("github-actions", "GitHub Actions", "https://docs.github.com/en/actions"),
    ("prometheus", "Prometheus", "https://prometheus.io/docs/"),
    ("grafana", "Grafana", "https://grafana.com/docs/grafana/latest/"),
    ("opentelemetry", "OpenTelemetry", "https://opentelemetry.io/docs/"),
    ("sentry", "Sentry", "https://docs.sentry.io/"),
]:
    add_doc(*item, "devops")


# ============================== DOCUMENT AI =================================
for item in [
    ("pymupdf", "PyMuPDF", "https://pymupdf.readthedocs.io/en/latest/"),
    ("pypdf", "pypdf", "https://pypdf.readthedocs.io/en/stable/"),
    ("pdfplumber", "pdfplumber", "https://github.com/jsvine/pdfplumber"),
    ("camelot", "Camelot", "https://camelot-py.readthedocs.io/en/master/"),
    ("pillow", "Pillow", "https://pillow.readthedocs.io/en/stable/"),
    ("opencv", "OpenCV", "https://docs.opencv.org/"),
    ("scikit-image", "scikit-image", "https://scikit-image.org/docs/stable/"),
    ("unstructured", "Unstructured", "https://docs.unstructured.io/"),
    ("docling", "Docling", "https://docling-project.github.io/docling/"),
    ("marker", "Marker", "https://github.com/datalab-to/marker"),
    ("tesseract", "Tesseract OCR", "https://tesseract-ocr.github.io/"),
    ("easyocr", "EasyOCR", "https://www.jaided.ai/easyocr/"),
    ("paddleocr", "PaddleOCR", "https://www.paddleocr.ai/latest/en/index.html"),
]:
    add_doc(*item, "document_ai")


# ============================== GPU / CUDA ==================================
for item in [
    ("cuda", "NVIDIA CUDA", "https://docs.nvidia.com/cuda/"),
    ("cudnn", "NVIDIA cuDNN", "https://docs.nvidia.com/deeplearning/cudnn/"),
    ("tensorrt", "NVIDIA TensorRT", "https://docs.nvidia.com/deeplearning/tensorrt/"),
    ("cupy", "CuPy", "https://docs.cupy.dev/en/stable/"),
    ("numba", "Numba", "https://numba.readthedocs.io/en/stable/"),
    ("rapids", "RAPIDS", "https://docs.rapids.ai/"),
    ("cudf", "cuDF", "https://docs.rapids.ai/api/cudf/stable/"),
    ("cuml", "cuML", "https://docs.rapids.ai/api/cuml/stable/"),
]:
    add_doc(*item, "gpu")


# ============================== R / ANALYTICS ===============================
for item in [
    ("r", "R", "https://cran.r-project.org/manuals.html"),
    ("tidyverse", "tidyverse", "https://tidyverse.org/"),
    ("dplyr", "dplyr", "https://dplyr.tidyverse.org/"),
    ("ggplot2", "ggplot2", "https://ggplot2.tidyverse.org/"),
    ("tidyr", "tidyr", "https://tidyr.tidyverse.org/"),
    ("data-table-r", "data.table", "https://rdatatable.gitlab.io/data.table/"),
    ("tidymodels", "tidymodels", "https://www.tidymodels.org/"),
    ("shiny", "Shiny", "https://shiny.posit.co/r/getstarted/"),
    ("quarto", "Quarto", "https://quarto.org/docs/"),
]:
    add_doc(*item, "r_analytics")


# ============================== BI / ANALYTICS ===============================
for item in [
    ("power-bi", "Microsoft Power BI", "https://learn.microsoft.com/en-us/power-bi/"),
    ("tableau", "Tableau", "https://help.tableau.com/current/pro/desktop/en-us/"),
    ("looker", "Looker", "https://cloud.google.com/looker/docs"),
    ("superset", "Apache Superset", "https://superset.apache.org/docs/"),
    ("metabase", "Metabase", "https://www.metabase.com/docs/latest/"),
    ("qlik", "Qlik", "https://help.qlik.com/"),
    ("knime", "KNIME", "https://docs.knime.com/"),
]:
    add_doc(*item, "bi_analytics")


# =========================== DATA GOVERNANCE =================================
for item in [
    ("datahub", "DataHub", "https://docs.datahub.com/"),
    ("openmetadata", "OpenMetadata", "https://docs.open-metadata.org/"),
    ("apache-atlas", "Apache Atlas", "https://atlas.apache.org/"),
    ("amundsen", "Amundsen", "https://www.amundsen.io/amundsen/"),
    ("soda", "Soda", "https://docs.soda.io/"),
    ("evidently", "Evidently", "https://docs.evidentlyai.com/"),
]:
    add_doc(*item, "data_quality_governance")


# ========================== DOCUMENTATION TOOLS =============================
for item in [
    ("sphinx", "Sphinx", "https://www.sphinx-doc.org/en/master/"),
    ("mkdocs", "MkDocs", "https://www.mkdocs.org/"),
    ("docusaurus", "Docusaurus", "https://docusaurus.io/docs"),
    ("vitepress", "VitePress", "https://vitepress.dev/guide/"),
    ("gitbook", "GitBook", "https://gitbook.com/docs"),
    ("readthedocs", "Read the Docs", "https://docs.readthedocs.io/en/stable/"),
    ("starlight", "Astro Starlight", "https://starlight.astro.build/getting-started/"),
]:
    add_doc(*item, "documentation")


# ============================ SEARCH ENGINES ================================
for item in [
    ("solr", "Apache Solr", "https://solr.apache.org/guide/solr/latest/"),
    ("typesense", "Typesense", "https://typesense.org/docs/"),
    ("meilisearch", "Meilisearch", "https://www.meilisearch.com/docs"),
    ("algolia", "Algolia", "https://www.algolia.com/doc/"),
]:
    add_doc(*item, "search")


# Full crawl. Individual sources can be overridden with a per-library
# "max_pages" field if a site is exceptionally large.
MAX_PAGES_PER_LIBRARY = None


# Keep this low while testing. Set to None for a full crawl.
MAX_PAGES_PER_LIBRARY = 20

REQUEST_DELAY = 0.25

OUTPUT_DIR = Path("data/raw")

HEADERS = {
    "User-Agent": "ResearchLens/0.1"
}


# Be a good citizen when crawling third-party documentation.
RESPECT_ROBOTS_TXT = True
ROBOTS_CACHE = {}


def can_fetch_robots(url):
    """Return True when robots.txt permits ResearchLens to fetch the URL."""
    if not RESPECT_ROBOTS_TXT:
        return True

    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"

    if robots_url not in ROBOTS_CACHE:
        parser = RobotFileParser()
        parser.set_url(robots_url)
        try:
            parser.read()
        except Exception:
            # If robots.txt is unavailable, don't turn a transient
            # robots fetch failure into a complete crawl failure.
            ROBOTS_CACHE[robots_url] = None
        else:
            ROBOTS_CACHE[robots_url] = parser

    parser = ROBOTS_CACHE[robots_url]

    if parser is None:
        return True

    return parser.can_fetch(HEADERS["User-Agent"], url)


# These are resources, not documentation pages.
BLOCKED_EXTENSIONS = {
    ".zip",
    ".pdf",
    ".tar",
    ".gz",
    ".tgz",
    ".whl",
    ".exe",
    ".dmg",
    ".msi",

    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".svg",
    ".ico",

    ".css",
    ".js",
    ".map",

    ".json",
    ".xml",

    ".mp4",
    ".webm",
    ".mp3",
}


def create_session():
    """
    Reuse connections and retry temporary server failures.
    """

    session = requests.Session()

    retry = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )

    adapter = HTTPAdapter(
        max_retries=retry
    )

    session.mount(
        "http://",
        adapter
    )

    session.mount(
        "https://",
        adapter
    )

    session.headers.update(
        HEADERS
    )

    return session


def normalize_url(url):
    """
    Strip fragments AND query strings so that anchor links and
    tracking/highlight query params (e.g. Sphinx's `?highlight=`)
    don't get treated as distinct pages.

    Also coerce http -> https. Some doc sites (pandas, notably) bake
    absolute http:// links into their generated HTML even though the
    site is served over https. Without this, a strict scheme-sensitive
    prefix check silently rejects every one of those links.
    """

    parsed = urlparse(url)

    path = parsed.path

    # Keep the root "/" intact, but remove unnecessary
    # trailing slashes from other URLs.
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    scheme = parsed.scheme

    if scheme == "http":
        scheme = "https"

    return parsed._replace(
        scheme=scheme,
        path=path,
        query="",
        fragment=""
    ).geturl()


def get_join_base(url):
    """
    Ensure directory-style URLs end with a slash before being used as
    the base for urljoin().

    Without this, urljoin() treats the last path segment as a filename
    and resolves relative links against the *parent* directory instead
    of the current one. For example:

        urljoin("https://x.org/doc/stable", "user/foo.html")
        -> "https://x.org/doc/user/foo.html"   (WRONG: "stable" is lost)

    vs.

        urljoin("https://x.org/doc/stable/", "user/foo.html")
        -> "https://x.org/doc/stable/user/foo.html"   (correct)

    We treat a path as "directory-like" when its last segment has no
    "." in it (Sphinx/doc pages are almost always either a directory,
    e.g. ".../stable/", or a file with an extension, e.g. "foo.html").
    """

    parsed = urlparse(url)

    path = parsed.path

    last_segment = path.rsplit("/", 1)[-1]

    if path and not path.endswith("/") and "." not in last_segment:
        path = path + "/"

    return parsed._replace(
        path=path
    ).geturl()


def get_directory_prefix(url):
    """
    Return the directory containing this URL, ending in "/".

    E.g. ".../docs/2.13/index.html" -> ".../docs/2.13/"
         ".../docs/2.13/"           -> ".../docs/2.13/" (unchanged)

    Used when an entry point like ".../docs/stable/" redirects to a
    version-pinned URL like ".../docs/2.13/index.html": we adopt
    ".../docs/2.13/" as the new crawl boundary so sub-pages under the
    resolved version aren't rejected as "outside the allowed prefix".
    """

    parsed = urlparse(url)

    path = parsed.path

    if not path.endswith("/"):
        path = path.rsplit("/", 1)[0] + "/"

    return parsed._replace(
        path=path
    ).geturl()


def is_valid_url(url, allowed_prefix):

    url = normalize_url(url)
    allowed_prefix = normalize_url(allowed_prefix)

    if not url.startswith(allowed_prefix):
        return False

    parsed = urlparse(url)

    path = parsed.path.lower()

    if any(
        path.endswith(extension)
        for extension in BLOCKED_EXTENSIONS
    ):
        return False

    return True


META_REFRESH_PATTERN = re.compile(
    r'<meta[^>]+http-equiv=["\']?refresh["\']?[^>]*content=["\']?'
    r'[^"\'>]*?url=([^"\'>\s]+)',
    re.IGNORECASE
)


def find_meta_refresh_target(html, base_url):
    """
    Some doc sites (PyTorch's "/docs/stable/" is the clearest example)
    serve a nearly-empty stub page that redirects via
    <meta http-equiv="refresh" content="0; url=...">
    instead of a real HTTP 3xx. `requests` has no idea this happened,
    so without this we'd silently "successfully" fetch zero usable
    content. Returns the resolved absolute target URL, or None.
    """

    match = META_REFRESH_PATTERN.search(html)

    if not match:
        return None

    target = match.group(1).strip().strip("'\"")

    if not target:
        return None

    return urljoin(base_url, target)


def fetch_page(session, url, max_meta_redirects=3):

    current_url = url

    for _ in range(max_meta_redirects + 1):

        if not can_fetch_robots(current_url):
            print(f"  Blocked by robots.txt: {current_url}")
            return None

        try:

            response = session.get(
                current_url,
                timeout=30,
                allow_redirects=True
            )

            response.raise_for_status()

            content_type = response.headers.get(
                "Content-Type",
                ""
            ).lower()

            # Don't try to parse PDFs, ZIPs, images, etc.
            if "text/html" not in content_type:

                print(
                    f"  Skipping non-HTML resource: "
                    f"{content_type}"
                )

                return None

        except requests.RequestException as error:

            print(
                f"  Request failed: {error}"
            )

            return None

        html = response.text

        # response.url is the post-HTTP-redirect URL. Use it (rather
        # than get_join_base's own directory-fixup on the original
        # target) as the base for resolving a meta-refresh target too.
        fetched_url = response.url

        meta_target = find_meta_refresh_target(
            html,
            get_join_base(fetched_url)
        )

        if (
            meta_target
            and normalize_url(meta_target) != normalize_url(fetched_url)
        ):

            print(
                f"  Following meta-refresh -> {meta_target}"
            )

            current_url = meta_target

            continue

        # Return the fully-resolved URL too. Some servers 301 a
        # directory request like "/doc/stable" to "/doc/stable/",
        # and we want to resolve relative links against whichever
        # URL the page was actually served at.
        return html, fetched_url

    print(
        "  Too many meta-refresh redirects, giving up"
    )

    return None


def extract_links(
    html,
    current_url,
    allowed_prefix
):

    soup = BeautifulSoup(
        html,
        "html.parser"
    )

    links = set()

    for tag in soup.find_all(
        "a",
        href=True
    ):

        href = tag["href"].strip()

        if not href:
            continue

        url = urljoin(
            current_url,
            href
        )

        url = normalize_url(url)

        if is_valid_url(
            url,
            allowed_prefix
        ):
            links.add(url)

    return links


def find_main_content(soup):
    """
    Documentation frameworks don't all use the same HTML structure,
    so we try a series of increasingly generic selectors.
    """

    # Most modern documentation sites.
    selectors = [
        "main",
        "article",
        '[role="main"]',
        ".document",
        ".documentwrapper",
        ".bd-content",
        ".bd-main",
        ".rst-content",
        ".contents",
    ]

    for selector in selectors:

        element = soup.select_one(
            selector
        )

        if element:
            return element

    return soup.body


def clean_content(main):

    if main is None:
        return ""

    # Remove navigation and page chrome.
    for element in main([
        "script",
        "style",
        "noscript",
        "nav",
        "footer",
        "form",
    ]):
        element.decompose()

    lines = []

    for line in main.get_text(
        separator="\n",
        strip=True
    ).splitlines():

        line = " ".join(
            line.split()
        )

        if line:
            lines.append(line)

    return "\n".join(lines)


def extract_title(soup):

    # Prefer the actual page heading.
    for selector in [
        "main h1",
        "article h1",
        "h1",
    ]:

        heading = soup.select_one(
            selector
        )

        if heading:

            title = heading.get_text(
                " ",
                strip=True
            )

            if title:
                return title

    if soup.title:

        return soup.title.get_text(
            " ",
            strip=True
        )

    return ""


def extract_sections(main):
    """
    Keep a lightweight section structure.

    This is useful later when we create chunks and citations.

    Any content that appears before the first heading is kept
    under an explicit "Introduction" section instead of being
    silently dropped.
    """

    if main is None:
        return []

    sections = []

    current_heading = "Introduction"
    current_content = []

    for element in main.find_all(
        [
            "h1",
            "h2",
            "h3",
            "h4",
            "p",
            "pre",
            "ul",
            "ol",
            "table",
        ]
    ):

        if element.name in {
            "h1",
            "h2",
            "h3",
            "h4",
        }:

            if current_content:

                sections.append({
                    "heading": current_heading,
                    "content": "\n".join(
                        current_content
                    ),
                })

            current_heading = element.get_text(
                " ",
                strip=True
            )

            current_content = []

            continue

        text = element.get_text(
            "\n",
            strip=True
        )

        text = text.strip()

        if text:
            current_content.append(
                text
            )

    if current_content:

        sections.append({
            "heading": current_heading,
            "content": "\n".join(
                current_content
            ),
        })

    return sections


def create_document(
    html,
    url,
    library_id,
    library_name
):

    soup = BeautifulSoup(
        html,
        "html.parser"
    )

    main = find_main_content(
        soup
    )

    if main is None:
        return None

    title = extract_title(
        soup
    )

    content = clean_content(
        main
    )

    if not content:
        return None

    sections = extract_sections(
        main
    )

    document_id = hashlib.sha256(
        url.encode("utf-8")
    ).hexdigest()[:16]

    return {
        "document_id": document_id,
        "library": library_name,
        "library_id": library_id,
        "source_type": "official_documentation",
        "title": title,
        "url": url,
        "category": DOCUMENTATIONS[library_id].get("category", "uncategorized"),
        "crawl_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "content": content,
        "sections": sections,
        "character_count": len(content),
        "word_count": len(content.split()),
    }


def save_document(
    file,
    document
):

    file.write(
        json.dumps(
            document,
            ensure_ascii=False
        )
        + "\n"
    )

    file.flush()


def crawl_library(
    session,
    library_id,
    config
):

    print()
    print("=" * 70)
    print(
        f"Crawling {config['name']}"
    )
    print("=" * 70)

    start_url = normalize_url(
        config["start_url"]
    )

    queue = deque([
        start_url
    ])

    # Track everything ever added to the queue (not just popped/visited)
    # so we don't keep re-enqueueing duplicates while the crawl is running.
    queued = {start_url}

    visited = set()

    documents = []

    failed_urls = []

    # Some "stable"-style entry points (e.g. PyTorch's
    # ".../docs/stable/") resolve -- via a real HTTP redirect or a
    # <meta refresh> stub -- to a version-pinned URL that lives
    # outside the configured prefix (".../docs/2.13/..."). If that
    # happens on the very first page, adopt the resolved directory as
    # the crawl boundary instead of getting stuck after one page.
    effective_prefix = config["allowed_prefix"]

    output_dir = (
        OUTPUT_DIR / library_id
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir /
        "documents.jsonl"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        while queue:

            if (
                MAX_PAGES_PER_LIBRARY
                is not None
                and len(visited)
                >= MAX_PAGES_PER_LIBRARY
            ):
                break

            url = queue.popleft()

            url = normalize_url(
                url
            )

            if url in visited:
                continue

            is_start_url = (
                url == start_url
            )

            if not is_valid_url(
                url,
                effective_prefix
            ):
                # The only URL allowed to bypass the prefix check is
                # the configured start_url itself -- it may resolve
                # to a different (but legitimate) location once we
                # actually fetch it. See the prefix-adoption logic
                # below.
                if not is_start_url:
                    continue

            visited.add(url)

            page_number = len(
                visited
            )

            print(
                f"[{page_number}] {url}"
            )

            fetch_result = fetch_page(
                session,
                url
            )

            if fetch_result is None:

                failed_urls.append(
                    url
                )

                time.sleep(
                    REQUEST_DELAY
                )

                continue

            html, fetched_url = fetch_result

            resolved_url = normalize_url(
                fetched_url
            )

            if is_start_url and not is_valid_url(
                resolved_url,
                effective_prefix
            ):

                effective_prefix = get_directory_prefix(
                    resolved_url
                )

                print(
                    f"  Entry point redirected outside the "
                    f"configured prefix -- adopting new crawl "
                    f"boundary: {effective_prefix}"
                )

            # If the fetch resolved to a different URL than the one
            # we queued (real redirect or meta-refresh), mark that
            # resolved URL visited too, so it's never re-queued and
            # re-fetched as if it were a new page.
            if resolved_url != url:
                visited.add(resolved_url)

            document = create_document(
                html=html,
                url=resolved_url,
                library_id=library_id,
                library_name=config["name"],
            )

            if document:

                documents.append(
                    document
                )

                save_document(
                    file,
                    document
                )

            else:

                print(
                    "  No usable content found"
                )

                failed_urls.append(
                    url
                )

            # Find the next batch of documentation pages. Use the
            # (possibly redirected) fetched URL, adjusted so
            # directory-style paths end in "/", as the base for
            # resolving relative links correctly. See get_join_base().
            link_base_url = get_join_base(
                fetched_url
            )

            links = extract_links(
                html,
                link_base_url,
                effective_prefix
            )

            for link in links:

                if link not in visited and link not in queued:

                    queue.append(
                        link
                    )

                    queued.add(
                        link
                    )

            time.sleep(
                REQUEST_DELAY
            )

    # Keep a list of pages that need attention.
    if failed_urls:

        failed_file = (
            output_dir /
            "failed_urls.json"
        )

        with open(
            failed_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                failed_urls,
                file,
                indent=2,
                ensure_ascii=False
            )

    return (
        documents,
        visited,
        failed_urls
    )


def print_statistics(
    library_name,
    documents,
    visited,
    failed
):

    characters = sum(
        document["character_count"]
        for document in documents
    )

    words = sum(
        document["word_count"]
        for document in documents
    )

    print()
    print(
        f"{library_name} statistics"
    )
    print("-" * 40)

    print(
        f"Pages visited: {len(visited)}"
    )

    print(
        f"Documents collected: "
        f"{len(documents)}"
    )

    print(
        f"Failed/skipped: {len(failed)}"
    )

    print(
        f"Characters: {characters:,}"
    )

    print(
        f"Words: {words:,}"
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    session = create_session()

    summary = []

    for index, (library_id, config) in enumerate(DOCUMENTATIONS.items(), start=1):

        print(f"\nSOURCE {index}/{len(DOCUMENTATIONS)}: {config['name']}")

        documents, visited, failed = crawl_library(
            session=session,
            library_id=library_id,
            config=config
        )

        print_statistics(
            config["name"],
            documents,
            visited,
            failed
        )

        summary.append({
            "library_id": library_id,
            "name": config["name"],
            "category": config.get("category", "uncategorized"),
            "start_url": config["start_url"],
            "pages_visited": len(visited),
            "documents_collected": len(documents),
            "failed": len(failed),
        })

    with open(
        OUTPUT_DIR / "documentation_index.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print(f"ResearchLens documentation sources configured: {len(DOCUMENTATIONS)}")
    print(f"Index written to: {OUTPUT_DIR / 'documentation_index.json'}")
    print("=" * 70)


if __name__ == "__main__":
    main()