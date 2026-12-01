# Awesome Machine Learning 2027: Frameworks, Libraries and Tools by Language and Task

> A curated, status-checked list of machine learning frameworks, libraries and tools for Python, R, Julia, JavaScript, Java, C++, Rust, Go, Swift and .NET, organized by task, with a "best pick" for each category.

**Last reviewed: December 2026**

This awesome machine learning list helps you choose the right machine learning framework or library for your language and task in 2027. Every GitHub project below was checked for activity in December 2026: archived or long-inactive projects are moved to a [legacy section](#legacy-and-archived-projects) instead of being silently recommended. Where a category has a clear default, you will find a **best pick** with the reason.

## Table of Contents

- [How This List Is Maintained](#how-this-list-is-maintained)
- [Quick Decision Guide](#quick-decision-guide)
- [Python](#python)
  - [Core Scientific Stack](#core-scientific-stack)
  - [Classical Machine Learning](#classical-machine-learning)
  - [Gradient Boosting](#gradient-boosting)
  - [Deep Learning Frameworks](#deep-learning-frameworks)
  - [Training Utilities](#training-utilities)
  - [Computer Vision](#computer-vision)
  - [Natural Language Processing and LLMs](#natural-language-processing-and-llms)
  - [LLM Fine-Tuning](#llm-fine-tuning)
  - [LLM Inference and Serving](#llm-inference-and-serving)
  - [LLM Applications, RAG and Agents](#llm-applications-rag-and-agents)
  - [Vector Search](#vector-search)
  - [Speech and Audio](#speech-and-audio)
  - [Generative Images and Video](#generative-images-and-video)
  - [Time Series and Forecasting](#time-series-and-forecasting)
  - [Graph Machine Learning](#graph-machine-learning)
  - [Reinforcement Learning and Robotics](#reinforcement-learning-and-robotics)
  - [Probabilistic Programming and Bayesian ML](#probabilistic-programming-and-bayesian-ml)
  - [AutoML and Hyperparameter Optimization](#automl-and-hyperparameter-optimization)
  - [Explainability, Fairness and Data Quality](#explainability-fairness-and-data-quality)
  - [Evaluation](#evaluation)
  - [MLOps: Tracking, Versioning, Pipelines](#mlops-tracking-versioning-pipelines)
  - [Model Serving and Deployment](#model-serving-and-deployment)
  - [Distributed Training and Scale](#distributed-training-and-scale)
  - [GPU Kernels and Performance](#gpu-kernels-and-performance)
  - [Notebooks and Demos](#notebooks-and-demos)
- [R](#r)
- [Julia](#julia)
- [JavaScript and TypeScript](#javascript-and-typescript)
- [Java and the JVM](#java-and-the-jvm)
- [C and C++](#c-and-c)
- [Rust](#rust)
- [Go](#go)
- [Swift and Apple Platforms](#swift-and-apple-platforms)
- [C# and .NET](#c-and-net)
- [Educational Implementations](#educational-implementations)
- [Legacy and Archived Projects](#legacy-and-archived-projects)
- [Learning Resources](#learning-resources)
- [FAQ](#faq)
- [Where to Go Next](#where-to-go-next)
- [Contributing](#contributing)

---

## How This List Is Maintained

- **Inclusion:** widely used, actively maintained, documented, open source (unless marked otherwise).
- **Status check:** every GitHub repository was queried in December 2026 for archived status and last activity.
- **Legacy:** archived or inactive projects go to [Legacy](#legacy-and-archived-projects) with a suggested replacement.
- **No star counts:** they change daily and say little about fit. Pick tools by task, language and maintenance.

## Quick Decision Guide

| You want to... | Best pick | Why |
|---|---|---|
| Classical ML on tabular data | [scikit-learn](https://github.com/scikit-learn/scikit-learn) | The reference API; everything else integrates with it |
| Win on tabular data | [XGBoost](https://github.com/dmlc/xgboost), [LightGBM](https://github.com/lightgbm-org/LightGBM) or [CatBoost](https://github.com/catboost/catboost) | Gradient boosting still dominates most tabular benchmarks |
| Deep learning research or production | [PyTorch](https://github.com/pytorch/pytorch) | Default framework for most papers and open models |
| Large-scale numerical research on accelerators | [JAX](https://github.com/jax-ml/jax) | Composable transforms (`jit`, `grad`, `vmap`), strong on TPUs |
| Use pretrained transformer models | [Hugging Face Transformers](https://github.com/huggingface/transformers) | Largest catalog of open models with one API |
| Serve an LLM at high throughput | [vLLM](https://github.com/vllm-project/vllm) or [SGLang](https://github.com/sgl-project/sglang) | Paged attention, continuous batching, wide model support |
| Run an LLM on a laptop | [llama.cpp](https://github.com/ggml-org/llama.cpp) or [Ollama](https://github.com/ollama/ollama) | CPU/GPU/Apple Silicon, quantized GGUF models |
| Train on Apple Silicon | [MLX](https://github.com/ml-explore/mlx) | Built for unified memory on Apple chips |
| Fine-tune an LLM cheaply | [Unsloth](https://github.com/unslothai/unsloth) or [TRL](https://github.com/huggingface/trl) + [PEFT](https://github.com/huggingface/peft) | LoRA/QLoRA with low memory |
| Track experiments | [MLflow](https://github.com/mlflow/mlflow) | Open source, self-hostable, broad integrations |
| Fast dataframes | [Polars](https://github.com/pola-rs/polars) | Multi-threaded, lazy queries, Arrow-based |
| Object detection quickly | [Ultralytics](https://github.com/ultralytics/ultralytics) | Simple API for YOLO models (note AGPL license) |
| ML in the browser | [Transformers.js](https://github.com/huggingface/transformers.js) or [ONNX Runtime Web](https://onnxruntime.ai/) | Runs models client-side with WebGPU/WASM |

---

## Python

Python remains the default language for machine learning. Most libraries below support Python 3.10+.

### Core Scientific Stack

| Library | What it does | Notes |
|---|---|---|
| [NumPy](https://github.com/numpy/numpy) | N-dimensional arrays | Foundation of the ecosystem |
| [SciPy](https://github.com/scipy/scipy) | Optimization, stats, signal processing, sparse matrices | |
| [pandas](https://github.com/pandas-dev/pandas) | DataFrames | Ubiquitous; huge ecosystem |
| [Polars](https://github.com/pola-rs/polars) | Fast DataFrames (Rust core) | **Best pick** for new data-prep code where speed matters |
| [Dask](https://github.com/dask/dask) | Parallel pandas/NumPy across cores or clusters | |
| [CuPy](https://github.com/cupy/cupy) | NumPy-compatible arrays on GPUs | |
| [SymPy](https://github.com/sympy/sympy) | Symbolic math | Handy for deriving gradients by hand |
| [Matplotlib](https://github.com/matplotlib/matplotlib) | Plotting | |
| [seaborn](https://github.com/mwaskom/seaborn) | Statistical plots on Matplotlib | |
| [Plotly](https://github.com/plotly/plotly.py) | Interactive charts | |
| [statsmodels](https://github.com/statsmodels/statsmodels) | Statistical models and tests | Regression with p-values, time-series models |

### Classical Machine Learning

| Library | What it does | Notes |
|---|---|---|
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) | Classification, regression, clustering, pipelines, model selection | **Best pick**: the standard API |
| [imbalanced-learn](https://github.com/scikit-learn-contrib/imbalanced-learn) | Resampling for imbalanced datasets | scikit-learn compatible |
| [mlxtend](https://github.com/rasbt/mlxtend) | Extensions: stacking, feature selection, association rules | |
| [cuML](https://github.com/NVIDIA/cuml) | GPU-accelerated scikit-learn-style algorithms | Part of NVIDIA RAPIDS |
| [skorch](https://github.com/skorch-dev/skorch) | scikit-learn wrapper for PyTorch models | Use PyTorch nets in sklearn pipelines |
| [H2O-3](https://github.com/h2oai/h2o-3) | Distributed ML platform with AutoML | Java engine with Python/R clients |
| [Apache Spark MLlib](https://github.com/apache/spark) | ML on Spark clusters | For data already in Spark |

### Gradient Boosting

| Library | Strength | Notes |
|---|---|---|
| [XGBoost](https://github.com/dmlc/xgboost) | Mature, fast, GPU support, many languages | Safe default |
| [LightGBM](https://github.com/lightgbm-org/LightGBM) | Very fast on large datasets, leaf-wise growth | Now under the `lightgbm-org` GitHub org |
| [CatBoost](https://github.com/catboost/catboost) | Excellent with categorical features, good defaults | **Best pick** when you have many categorical columns |

**Tip:** for most tabular problems, try all three with default settings plus early stopping before investing in deep learning.

### Deep Learning Frameworks

| Framework | Strengths | Best for |
|---|---|---|
| [PyTorch](https://github.com/pytorch/pytorch) | Eager by default, `torch.compile`, largest ecosystem | **Best pick** for most people |
| [JAX](https://github.com/jax-ml/jax) | Functional transforms, XLA compilation, TPU-native | Research at scale, scientific ML |
| [Flax](https://github.com/google/flax) | Neural network library for JAX | JAX users |
| [Equinox](https://github.com/patrick-kidger/equinox) | PyTorch-like modules as JAX pytrees | JAX users who prefer simple classes |
| [Optax](https://github.com/google-deepmind/optax) | Optimizers for JAX | |
| [Keras 3](https://github.com/keras-team/keras) | High-level API that runs on JAX, PyTorch or TensorFlow backends | Beginners, quick prototypes, multi-backend code |
| [TensorFlow](https://github.com/tensorflow/tensorflow) | Mature production stack, TF Lite heritage | Existing TF codebases |
| [MLX](https://github.com/ml-explore/mlx) | Array framework for Apple Silicon with NumPy-like API | Mac users training or fine-tuning locally |
| [tinygrad](https://github.com/tinygrad/tinygrad) | Minimal framework with its own compiler | Learning, hacking on new accelerators |

### Training Utilities

| Library | What it does |
|---|---|
| [PyTorch Lightning](https://github.com/Lightning-AI/pytorch-lightning) | Organizes PyTorch training loops; multi-GPU with little code |
| [Hugging Face Accelerate](https://github.com/huggingface/accelerate) | Run the same PyTorch loop on CPU, GPU, multi-GPU or TPU |
| [fastai](https://github.com/fastai/fastai) | High-level layered API on PyTorch with strong defaults |
| [timm](https://github.com/huggingface/pytorch-image-models) | Hundreds of image models and training scripts |
| [Hugging Face Datasets](https://github.com/huggingface/datasets) | Load and stream datasets efficiently |
| [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers) | Fast tokenizers (Rust core) |

### Computer Vision

| Library | What it does | Notes |
|---|---|---|
| [OpenCV](https://github.com/opencv/opencv) | Classical image processing and vision | The workhorse |
| [torchvision](https://github.com/pytorch/vision) | Datasets, transforms and models for PyTorch | |
| [Ultralytics](https://github.com/ultralytics/ultralytics) | YOLO detection, segmentation, pose, tracking | AGPL-3.0; commercial license available |
| [Detectron2](https://github.com/facebookresearch/detectron2) | Detection and segmentation research platform | Still usable, slower development |
| [SAM 2](https://github.com/facebookresearch/sam2) | Promptable segmentation for images and video | Successor to Segment Anything |
| [OpenCLIP](https://github.com/mlfoundations/open_clip) | Open CLIP models for image-text embeddings | |
| [Kornia](https://github.com/kornia/kornia) | Differentiable computer vision ops in PyTorch | |

### Natural Language Processing and LLMs

| Library | What it does | Notes |
|---|---|---|
| [Transformers](https://github.com/huggingface/transformers) | Pretrained models for text, vision, audio, multimodal | **Best pick** for using open models |
| [Sentence Transformers](https://github.com/huggingface/sentence-transformers) | Text embeddings and rerankers | Now maintained under Hugging Face |
| [spaCy](https://github.com/explosion/spaCy) | Industrial NLP pipelines: tokenization, NER, parsing | Fast, production-oriented |
| [NLTK](https://github.com/nltk/nltk) | Classic NLP toolkit | Teaching and quick text processing |
| [Gensim](https://github.com/piskvorky/gensim) | Topic modelling, word2vec | |
| [Stanza](https://github.com/stanfordnlp/stanza) | Multilingual NLP pipelines | |
| [Flair](https://github.com/flairNLP/flair) | Sequence labelling and embeddings | |

### LLM Fine-Tuning

| Library | What it does | Notes |
|---|---|---|
| [TRL](https://github.com/huggingface/trl) | SFT, DPO, GRPO and other post-training methods | **Best pick** for flexibility |
| [PEFT](https://github.com/huggingface/peft) | LoRA and other parameter-efficient methods | Pairs with TRL |
| [Unsloth](https://github.com/unslothai/unsloth) | Faster, lower-memory fine-tuning | **Best pick** on a single GPU |
| [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) | Config-driven fine-tuning | Good for repeatable recipes |
| [torchtune](https://github.com/meta-pytorch/torchtune) | PyTorch-native fine-tuning recipes | |
| [LitGPT](https://github.com/Lightning-AI/litgpt) | Pretrain, fine-tune and serve many LLMs | Readable implementations |
| [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) | 8-bit and 4-bit quantization (QLoRA) | |

### LLM Inference and Serving

| Tool | What it does | Notes |
|---|---|---|
| [vLLM](https://github.com/vllm-project/vllm) | High-throughput serving, OpenAI-compatible server | **Best pick** for GPU servers |
| [SGLang](https://github.com/sgl-project/sglang) | Fast serving with structured generation | Strong alternative to vLLM |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | C/C++ inference for GGUF models on CPU/GPU/Apple | **Best pick** for local and edge |
| [Ollama](https://github.com/ollama/ollama) | Easy local model runner with an API | Easiest local setup |
| [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | NVIDIA-optimized LLM inference | Maximum speed on NVIDIA GPUs |
| [ONNX Runtime](https://onnxruntime.ai/) | Cross-platform inference for ONNX models | CPU, GPU, mobile, web |
| [ExecuTorch](https://github.com/pytorch/executorch) | On-device PyTorch inference | Mobile and embedded |
| [Open WebUI](https://github.com/open-webui/open-webui) | Self-hosted chat UI for local or remote models | |
| [LocalAI](https://github.com/mudler/LocalAI) | OpenAI-compatible local server for many model types | |

Note: Hugging Face's Text Generation Inference (TGI) repository is archived; see [Legacy](#legacy-and-archived-projects).

### LLM Applications, RAG and Agents

| Library | What it does | Notes |
|---|---|---|
| [LangChain](https://github.com/langchain-ai/langchain) | Components for LLM apps | Large integration catalog |
| [LangGraph](https://github.com/langchain-ai/langgraph) | Stateful, graph-based agent workflows | |
| [LlamaIndex](https://github.com/run-llama/llama_index) | Data connectors and indexing for RAG | Strong for document-heavy apps |
| [DSPy](https://github.com/stanfordnlp/dspy) | Program and optimize LM pipelines instead of hand-writing prompts | |
| [Pydantic AI](https://github.com/pydantic/pydantic-ai) | Type-safe agent framework | |
| [OpenAI Agents SDK](https://github.com/openai/openai-agents-python) | Lightweight multi-agent framework | Works with other providers too |
| [smolagents](https://github.com/huggingface/smolagents) | Minimal code-writing agents | |
| [CrewAI](https://github.com/crewAIInc/crewAI) | Role-based multi-agent orchestration | |

**Best pick:** start without a framework (direct API calls plus your own retrieval), then adopt one when you feel real pain. Microsoft's AutoGen repository is archived; see [Legacy](#legacy-and-archived-projects).

### Vector Search

| Tool | Type | Notes |
|---|---|---|
| [FAISS](https://github.com/facebookresearch/faiss) | Library | **Best pick** for in-process similarity search |
| [Chroma](https://github.com/chroma-core/chroma) | Embedded/server DB | Easy for prototypes |
| [Qdrant](https://github.com/qdrant/qdrant) | Server (Rust) | Filtering, production-ready |
| [Milvus](https://github.com/milvus-io/milvus) | Distributed server | Very large collections |
| [LanceDB](https://github.com/lancedb/lancedb) | Embedded, columnar | Multimodal data on disk |
| [pgvector](https://github.com/pgvector/pgvector) | Postgres extension | Keep vectors next to your relational data |

### Speech and Audio

| Library | What it does |
|---|---|
| [Whisper](https://github.com/openai/whisper) | Open speech recognition and translation models |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Faster Whisper inference with CTranslate2 |
| [torchaudio](https://github.com/pytorch/audio) | Audio I/O and transforms for PyTorch |
| [librosa](https://github.com/librosa/librosa) | Audio and music analysis |

### Generative Images and Video

| Tool | What it does |
|---|---|
| [Diffusers](https://github.com/huggingface/diffusers) | Diffusion pipelines for image, video and audio generation |
| [ComfyUI](https://github.com/Comfy-Org/ComfyUI) | Node-based UI and engine for diffusion workflows |
| [Stable Diffusion WebUI](https://github.com/AUTOMATIC1111/stable-diffusion-webui) | Popular web UI for image generation |

### Time Series and Forecasting

| Library | What it does | Notes |
|---|---|---|
| [StatsForecast](https://github.com/Nixtla/statsforecast) | Fast statistical models (ARIMA, ETS, Theta) | **Best pick** for strong baselines |
| [Darts](https://github.com/unit8co/darts) | Unified API for classical and deep forecasting | |
| [sktime](https://github.com/sktime/sktime) | scikit-learn-style time-series toolkit | Classification and forecasting |
| [Prophet](https://github.com/meta/prophet) | Additive forecasting with seasonality and holidays | Easy, but benchmark against baselines |

### Graph Machine Learning

| Library | Notes |
|---|---|
| [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric) | **Best pick**: the most widely used GNN library |
| [DGL](https://github.com/dmlc/dgl) | Framework-agnostic GNNs |
| [NetworkX](https://github.com/networkx/networkx) | Graph algorithms (not deep learning) |

### Reinforcement Learning and Robotics

| Library | What it does | Notes |
|---|---|---|
| [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) | Standard RL environment API | Maintained successor of OpenAI Gym |
| [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) | Reliable implementations of PPO, SAC, DQN and more | **Best pick** to apply RL |
| [CleanRL](https://github.com/vwxyzjn/cleanrl) | Single-file RL implementations | **Best pick** to learn RL |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | Physics simulator for robotics | |
| [LeRobot](https://github.com/huggingface/lerobot) | Models, datasets and tools for real-world robotics | |
| [Unity ML-Agents](https://github.com/Unity-Technologies/ml-agents) | RL in Unity game environments | |

### Probabilistic Programming and Bayesian ML

| Library | Notes |
|---|---|
| [PyMC](https://github.com/pymc-devs/pymc) | **Best pick** for Bayesian modelling in Python |
| [NumPyro](https://github.com/pyro-ppl/numpyro) | Fast NUTS sampling on JAX |
| [Pyro](https://github.com/pyro-ppl/pyro) | Deep probabilistic programming on PyTorch |
| [Stan](https://github.com/stan-dev/stan) | Mature probabilistic language with Python/R interfaces |
| [ArviZ](https://github.com/arviz-devs/arviz) | Diagnostics and plots for Bayesian models |

### AutoML and Hyperparameter Optimization

| Library | Notes |
|---|---|
| [Optuna](https://github.com/optuna/optuna) | **Best pick** for hyperparameter search |
| [AutoGluon](https://github.com/autogluon/autogluon) | Strong AutoML for tabular, text, image and time series |
| [Ray Tune](https://github.com/ray-project/ray) | Distributed tuning (part of Ray) |
| [Hyperopt](https://github.com/hyperopt/hyperopt) | Classic Bayesian optimization |
| [KerasTuner](https://github.com/keras-team/keras-tuner) | Tuning for Keras models |
| [PyCaret](https://github.com/pycaret/pycaret) | Low-code ML workflows |
| [Featuretools](https://github.com/alteryx/featuretools) | Automated feature engineering |

### Explainability, Fairness and Data Quality

| Library | What it does |
|---|---|
| [SHAP](https://github.com/shap/shap) | Shapley-value explanations for any model |
| [Captum](https://github.com/meta-pytorch/captum) | Attribution methods for PyTorch |
| [InterpretML](https://github.com/interpretml/interpret) | Glass-box models (EBMs) and explanations |
| [Fairlearn](https://github.com/fairlearn/fairlearn) | Fairness assessment and mitigation |
| [AIF360](https://github.com/Trusted-AI/AIF360) | Bias metrics and mitigation algorithms |
| [cleanlab](https://github.com/cleanlab/cleanlab) | Find label errors and data issues |
| [Great Expectations](https://github.com/fivetran/great_expectations) | Data validation tests |
| [Deepchecks](https://github.com/deepchecks/deepchecks) | Tests for data and model integrity |
| [Evidently](https://github.com/evidentlyai/evidently) | Data drift and model monitoring reports |

### Evaluation

| Tool | Focus |
|---|---|
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | Standard benchmarks for language models |
| [Ragas](https://github.com/vibrantlabsai/ragas) | Metrics for RAG pipelines |
| [DeepEval](https://github.com/confident-ai/deepeval) | Unit-test-style LLM evaluations |

### MLOps: Tracking, Versioning, Pipelines

| Tool | What it does | Notes |
|---|---|---|
| [MLflow](https://github.com/mlflow/mlflow) | Tracking, model registry, LLM tracing | **Best pick** open-source tracker |
| [Weights & Biases](https://github.com/wandb/wandb) | Hosted experiment tracking | Client is open source; service is paid with a free tier |
| [DVC](https://github.com/treeverse/dvc) | Data and model versioning with Git | Now under the `treeverse` org |
| [Feast](https://github.com/feast-dev/feast) | Feature store | |
| [Kubeflow](https://github.com/kubeflow/kubeflow) | ML platform on Kubernetes | |
| [Ray](https://github.com/ray-project/ray) | Distributed compute for data, training, tuning and serving | |

### Model Serving and Deployment

| Tool | Notes |
|---|---|
| [BentoML](https://github.com/bentoml/BentoML) | Package and serve models as APIs |
| [NVIDIA Triton Inference Server](https://github.com/triton-inference-server/server) | Multi-framework, high-performance serving |
| [TensorRT](https://github.com/NVIDIA/TensorRT) | NVIDIA inference optimizer |
| [ONNX Runtime](https://onnxruntime.ai/) | Portable inference runtime |
| [Core ML Tools](https://github.com/apple/coremltools) | Convert models for Apple devices |

### Distributed Training and Scale

| Tool | Notes |
|---|---|
| [DeepSpeed](https://github.com/deepspeedai/DeepSpeed) | ZeRO optimizer sharding, large-model training |
| [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) | Tensor/pipeline parallel training at scale |
| [FlashAttention](https://github.com/Dao-AILab/flash-attention) | Fast, memory-efficient exact attention kernels |
| [xFormers](https://github.com/facebookresearch/xformers) | Composable transformer building blocks and kernels |

PyTorch's built-in FSDP is the usual starting point before reaching for these.

### GPU Kernels and Performance

| Tool | Notes |
|---|---|
| [Triton](https://github.com/triton-lang/triton) | Python-like language for writing GPU kernels |
| [CUDA Toolkit docs](https://docs.nvidia.com/cuda/) | The reference for NVIDIA GPU programming |

### Notebooks and Demos

| Tool | Notes |
|---|---|
| [JupyterLab](https://github.com/jupyterlab/jupyterlab) | The standard notebook environment |
| [marimo](https://github.com/marimo-team/marimo) | Reactive notebooks stored as plain Python files |
| [Gradio](https://github.com/gradio-app/gradio) | Build ML demos with a few lines |
| [Streamlit](https://github.com/streamlit/streamlit) | Data apps in Python |

---

## R

| Library | What it does |
|---|---|
| [tidymodels](https://github.com/tidymodels/tidymodels) | **Best pick**: modern, consistent modelling framework |
| [mlr3](https://github.com/mlr-org/mlr3) | Object-oriented ML framework with benchmarking |
| [caret](https://github.com/topepo/caret) | Classic unified interface (superseded by tidymodels for new work) |
| [xgboost (R package)](https://github.com/dmlc/xgboost) | Gradient boosting |
| [torch for R](https://github.com/mlverse/torch) | PyTorch's backend (LibTorch) with an R API |
| [Stan via cmdstanr](https://github.com/stan-dev/cmdstanr) | Bayesian modelling |

## Julia

| Library | What it does |
|---|---|
| [Flux.jl](https://github.com/FluxML/Flux.jl) | Deep learning in pure Julia |
| [Lux.jl](https://github.com/LuxDL/Lux.jl) | Explicit-parameter neural networks, good for scientific ML |
| [MLJ.jl](https://github.com/JuliaAI/MLJ.jl) | Unified interface to many ML models |

## JavaScript and TypeScript

| Library | What it does | Notes |
|---|---|---|
| [Transformers.js](https://github.com/huggingface/transformers.js) | Run Hugging Face models in the browser and Node | **Best pick** for client-side models |
| [ONNX Runtime Web](https://onnxruntime.ai/) | Run ONNX models in the browser | WebGPU and WASM backends |
| [TensorFlow.js](https://github.com/tensorflow/tfjs) | Train and run models in JavaScript | Slower development pace in 2026 |
| [ml5.js](https://github.com/ml5js/ml5-next-gen) | Friendly ML for creative coding (p5.js) | Great for beginners and artists |

## Java and the JVM

| Library | What it does |
|---|---|
| [Deep Java Library (DJL)](https://github.com/deepjavalibrary/djl) | Engine-agnostic deep learning for Java |
| [Smile](https://github.com/haifengl/smile) | Comprehensive ML library for Java/Scala |
| [Tribuo](https://github.com/oracle/tribuo) | ML library with provenance tracking |
| [Deeplearning4j](https://github.com/deeplearning4j/deeplearning4j) | Deep learning suite for the JVM |
| [Spark MLlib](https://github.com/apache/spark) | Distributed ML in Scala/Java |

## C and C++

| Library | What it does |
|---|---|
| [LibTorch (PyTorch C++ API)](https://pytorch.org/cppdocs/) | PyTorch from C++ |
| [ggml](https://github.com/ggml-org/ggml) | Tensor library behind llama.cpp and whisper.cpp |
| [whisper.cpp](https://github.com/ggml-org/whisper.cpp) | Whisper speech recognition in C/C++ |
| [mlpack](https://github.com/mlpack/mlpack) | Fast header-only C++ ML library |
| [dlib](https://github.com/davisking/dlib) | ML and computer vision toolkit |
| [OpenCV](https://github.com/opencv/opencv) | Computer vision |

## Rust

| Library | What it does |
|---|---|
| [Candle](https://github.com/huggingface/candle) | Minimalist ML framework from Hugging Face, good for inference |
| [Burn](https://github.com/tracel-ai/burn) | Full deep learning framework with multiple backends |
| [linfa](https://github.com/rust-ml/linfa) | scikit-learn-style classical ML |
| [tch-rs](https://github.com/LaurentMazare/tch-rs) | Rust bindings to LibTorch |
| [Polars](https://github.com/pola-rs/polars) | DataFrames (native Rust API) |

## Go

| Library | What it does |
|---|---|
| [GoMLX](https://github.com/gomlx/gomlx) | ML framework for Go built on XLA |
| [Ollama](https://github.com/ollama/ollama) | Written in Go; use its API from Go apps |

Gorgonia has had little activity since 2024; prefer GoMLX for new projects or call Python/ONNX services.

## Swift and Apple Platforms

| Library | What it does |
|---|---|
| [MLX Swift](https://github.com/ml-explore/mlx-swift) | MLX for Swift apps |
| [Core ML Tools](https://github.com/apple/coremltools) | Convert PyTorch/TF models to Core ML |
| [Core ML docs](https://developer.apple.com/documentation/coreml) | On-device inference on Apple platforms |

## C# and .NET

| Library | What it does |
|---|---|
| [ML.NET](https://github.com/dotnet/machinelearning) | Microsoft's ML framework for .NET |
| [TorchSharp](https://github.com/dotnet/TorchSharp) | .NET bindings to LibTorch |
| [ONNX Runtime](https://onnxruntime.ai/) | C# API for inference |

---

## Educational Implementations

Small, readable code bases that teach how things work inside:

| Project | What it teaches |
|---|---|
| [micrograd](https://github.com/karpathy/micrograd) | Autograd engine in about 100 lines |
| [nanoGPT](https://github.com/karpathy/nanoGPT) | Minimal GPT training |
| [nanochat](https://github.com/karpathy/nanochat) | End-to-end small ChatGPT-style pipeline (tokenizer, pretraining, fine-tuning, chat UI) |
| [llm.c](https://github.com/karpathy/llm.c) | GPT-2 training in raw C/CUDA |
| [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) | Code for a book on building an LLM in PyTorch |
| [CleanRL](https://github.com/vwxyzjn/cleanrl) | Single-file RL algorithms |
| [tinygrad](https://github.com/tinygrad/tinygrad) | A full framework small enough to read |

---

## Legacy and Archived Projects

These still appear in older tutorials. Status as of December 2026:

| Project | Status | Use instead |
|---|---|---|
| [Theano](https://github.com/Theano) | Discontinued | PyTorch or JAX |
| [Caffe](https://github.com/BVLC/caffe) | Inactive | PyTorch |
| [Caffe2](https://github.com/facebookarchive/caffe2) | Archived (merged into PyTorch) | PyTorch |
| [Apache MXNet](https://github.com/apache/mxnet) | Archived (retired to the Apache Attic) | PyTorch |
| [Microsoft CNTK](https://github.com/microsoft/CNTK) | Archived | PyTorch |
| [OpenAI Gym](https://github.com/openai/gym) | Archived | Gymnasium |
| [AllenNLP](https://github.com/allenai/allennlp) | Archived | Transformers |
| [fairseq](https://github.com/facebookresearch/fairseq) | Archived | Transformers |
| [torchtext](https://github.com/pytorch/text) | Archived | Hugging Face Datasets/Tokenizers |
| [scikit-optimize](https://github.com/scikit-optimize/scikit-optimize) | Archived | Optuna |
| [Text Generation Inference](https://github.com/huggingface/text-generation-inference) | Archived | vLLM or SGLang |
| [Microsoft AutoGen](https://github.com/microsoft/autogen) | Archived | Another agent framework from the list above |
| [Segment Anything (v1)](https://github.com/facebookresearch/segment-anything) | Superseded | SAM 2 |
| [MMDetection](https://github.com/open-mmlab/mmdetection) | Little activity since 2024 | Detectron2, Ultralytics or Transformers detectors |
| [Gorgonia](https://github.com/gorgonia/gorgonia) | Little activity since 2024 | GoMLX |
| [LIME](https://github.com/marcotcr/lime) | Little activity since 2024 | SHAP |

---

## Learning Resources

| Resource | Type | Cost |
|---|---|---|
| [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html) | Docs that double as a textbook | Free |
| [PyTorch Tutorials](https://docs.pytorch.org/tutorials/) | Official tutorials | Free |
| [Dive into Deep Learning](https://d2l.ai/) | Interactive book with code | Free |
| [An Introduction to Statistical Learning (ISLP)](https://www.statlearning.com/) | Textbook with Python labs | Free PDF from the authors |
| [Hugging Face Learn](https://huggingface.co/learn) | Courses on LLMs, agents, diffusion, RL, audio, vision | Free |
| [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course) | Short course with exercises | Free |
| [Kaggle Learn](https://www.kaggle.com/learn) | Bite-size hands-on courses | Free |
| [Hugging Face Daily Papers](https://huggingface.co/papers) | Daily papers with linked models | Free |

For a full study plan see the companion lists [best-places-to-learn-ai-ml](https://github.com/Ralpberry-Labs/best-places-to-learn-ai-ml) and [awesome-deep-learning-courses](https://github.com/Ralpberry-Labs/awesome-deep-learning-courses).

## FAQ

**What is the best machine learning library in 2027?**
For classical ML, scikit-learn; for deep learning, PyTorch; for tabular competitions, gradient boosting (XGBoost, LightGBM, CatBoost). Most real projects use all three.

**Is TensorFlow dead?**
No, but most new research and open models target PyTorch first. Keras 3 lets you write high-level code that runs on JAX, PyTorch or TensorFlow.

**PyTorch or JAX?**
PyTorch for most people and most jobs. JAX if you work on TPUs, need heavy function transforms, or join a team that already uses it.

**What is the best library to run LLMs locally?**
llama.cpp (or Ollama on top of similar technology) for laptops and desktops; MLX on Apple Silicon; vLLM or SGLang on GPU servers.

**Can I do machine learning in JavaScript?**
Yes, especially inference: Transformers.js and ONNX Runtime Web run many models in the browser. Training large models is still a Python job.

**Which vector database should I use?**
Start with FAISS or pgvector if you already use Postgres. Move to Qdrant or Milvus when you need a dedicated service with filtering and scale.

**Is Ultralytics YOLO free for commercial use?**
It is AGPL-3.0; closed-source commercial use generally needs their commercial license. Read the license before shipping.

## Where to Go Next

- New to ML? Do [Google's ML Crash Course](https://developers.google.com/machine-learning/crash-course), then the [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html).
- Moving to deep learning? Pick a course from [awesome-deep-learning-courses](https://github.com/Ralpberry-Labs/awesome-deep-learning-courses).
- Building LLM apps? Combine Transformers, vLLM or Ollama, a vector store and an evaluation tool from this list.

## Contributing

Pull requests are welcome. To add a project it should be open source (or clearly marked), documented, and active within the last 12 months. Include the category, a one-line description in your own words, and why it belongs. Please also report projects that become archived so they can move to Legacy.

If this helped you, a star helps others find it.

## License

Content is licensed under [CC BY 4.0](LICENSE).

## More free resources
Part of the [Ralpberry Labs](https://github.com/Ralpberry-Labs) open-source collection. See also [Top 100 Open Source](https://github.com/Ralpberry-Labs/top-100-oss).
