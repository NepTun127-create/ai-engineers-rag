# ai-engineers-rag

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Llama.cpp](https://img.shields.io/badge/Llama.cpp-000000?style=flat-square)
![Qdrant](https://img.shields.io/badge/Qdrant-FD5279?style=flat-square&logo=qdrant&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-121212?style=flat-square&logo=langchain&logoColor=white)

## TL;DR
A baseline, monolithic local RAG implementation built to evaluate LLM telemetry (TTFT, ITL) and vector database performance. Designed to run a 4-bit quantized Llama-3-8B locally with hardware acceleration (`llama-cpp-python`), integrating document chunking, semantic search, and streaming generation into a single pipeline.

## 🧠 Key Engineering Decisions

*   **Model Quantization & Execution:** Uses `llama-cpp-python` with `Meta-Llama-3-8B-Instruct.Q4_K_M.gguf`. Enabled `flash_attn=True` and `use_mmap=True` for optimized memory access, offloading 31 layers (`n_gpu_layers=31`) to the GPU for accelerated inference.
*   **Vector DB Optimization:** Qdrant is configured with `m=16` (HNSW) and INT8 Scalar Quantization (`always_ram=True`). Payloads are stored on disk (`on_disk_payload=True`) to minimize RAM footprint while keeping index structures fast.
*   **Text Processing Strategy:** Utilizes LangChain's `RecursiveCharacterTextSplitter` with `chunk_size=445` and `chunk_overlap=50` to balance context retention with LLM context window limits (`n_ctx=2048`).
*   **Strict Prompt Engineering:** The Llama 3 prompt format (`<|begin_of_text|><|start_header_id|>...`) is hardcoded to enforce a strict corporate persona. The model is explicitly instructed to refuse answering if the context lacks the required information, preventing hallucination.
*   **Built-in Telemetry:** The pipeline calculates and logs crucial inference metrics in real-time: Database Retrieval Time (`db_time_ms`), Time To First Token (`TTFT`), and Inter-Token Latency (`ITL`).

## Quick Start

Ensure Qdrant is running locally:
```bash
docker run -p 6333:6333 qdrant/qdrant
```

Run the monolithic pipeline:
```bash
python rag_db.py
```
*(Note: Requires the GGUF model file placed in the `model/` directory and a `documents.txt` file for knowledge ingestion).*

## Project Structure

*   `rag_db.py` — The core monolithic script handling embedding (FastEmbed), Qdrant ingestion, prompt formatting, Llama 3 inference, and metric calculation.
*   `documents.txt` — The raw source knowledge base ingested by the text splitter.

## Telemetry (Lessons Learned)
The project successfully established a baseline for local RAG performance. By streaming the output (`stream=True`), the pipeline calculates accurate Time-To-First-Token (TTFT) and Inter-Token Latency (ITL) metrics, proving that an INT8 quantized Qdrant index combined with a Q4_K_M Llama model provides a viable balance between retrieval speed and generation quality on consumer hardware.
