from langchain_text_splitters import RecursiveCharacterTextSplitter
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
from qdrant_client import QdrantClient, models
import time
from llama_cpp import Llama

COLLECTION_NAME = "llama-multi"

client = QdrantClient(url="http://localhost:6333/")

client.set_model(embedding_model_name="sentence-transformers/all-MiniLM-L6-v2")

llm = Llama(
    model_path="model/Meta-Llama-3-8B-Instruct.Q4_K_M.gguf",
    n_gpu_layers=31,
    n_ctx=2048,
    flash_attn=True,
    use_mmap=True,
    verbose=False
)

if client.collection_exists(COLLECTION_NAME):
    client.delete_collection(COLLECTION_NAME)

client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=client.get_fastembed_vector_params(),
    on_disk_payload=True,
    hnsw_config=models.HnswConfigDiff(m=16),

    quantization_config=models.ScalarQuantization(
        scalar=models.ScalarQuantizationConfig(
            type=models.ScalarType.INT8,
            always_ram=True
        )
    )
)
print("Колекцію успішно створено з правильними параметрами!")
user_question = "Who won the Champions League in 2023?"
user_question_2 = "Who won the Champions League in 2025?"


with open("documents.txt", "r", encoding="utf-8") as file:
    raw_text = file.read()

splitter = RecursiveCharacterTextSplitter(chunk_size=445, chunk_overlap=50)
chunks = splitter.split_text(raw_text)

client.add(
    collection_name=COLLECTION_NAME,
    documents=chunks
)


def ask_rag(question):
    start_db_time = time.perf_counter()
    results = client.query(
        collection_name=COLLECTION_NAME,
        query_text=question,
        limit=3
    )

    found_texts = [hit.document for hit in results]
    context = "\n".join(found_texts)
    end_db_time = time.perf_counter()

    result_db_time = (end_db_time - start_db_time) * 1000

    start_llm_time = time.perf_counter()

    PROMPT = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
    Ти корпоративний RAG асистент. Твоє ЄДИНЕ джерело інформації — це наданий Контекст.
    Правила:
    1. Відповідай виключно українською мовою.
    2. Якщо в Контексті Є відповідь — сформулюй її коротко і чітко.
    3. Якщо в Контексті НЕМАЄ відповіді на питання — тобі КАТЕГОРИЧНО ЗАБОРОНЕНО використовувати власні знання. Ти МАЄШ відповісти дослівно: "На жаль, у моїй базі документів немає інформації для відповіді на це питання."

    Контекст: {context}<|eot_id|><|start_header_id|>user<|end_header_id|>
    {question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
    """

    response_stream = llm(PROMPT, max_tokens=512, stream=True)
    print(f"\n💥 Answer for question: ", end="", flush=True)

    ttft_ms = None
    token_count = 0
    start_decode_time = 0
    full_text = ""

    for chunk in response_stream:
        text_chunk = chunk["choices"][0]["text"]
        print(text_chunk, end="", flush=True)
        full_text += text_chunk

        if ttft_ms is None:
            first_token_time = time.perf_counter()
            ttft_ms = (first_token_time - start_llm_time) * 1000
            start_decode_time = first_token_time

        token_count += 1

    end_llm_time = time.perf_counter()

    total_decode_time_ms = (end_llm_time - start_decode_time) * 1000
    decode_tokens = max(1, token_count - 1)
    avg_itl_ms = total_decode_time_ms / decode_tokens

    return {
        "text": full_text.strip(),
        "db_time_ms": result_db_time,
        "ttft_ms": ttft_ms,
        "itl_ms": avg_itl_ms
    }

answer = ask_rag(user_question)
answer_2 = ask_rag(user_question_2)

print("\n")
print(f"Metrics | Search: {answer['db_time_ms']:.2f} ms | TTFT: {answer['ttft_ms']:.2f} ms | ITL: {answer['itl_ms']:.2f} ms/token")
print("\n")
print(f"2Metrics | Search: {answer_2['db_time_ms']:.2f} ms | 2TTFT: {answer_2['ttft_ms']:.2f} ms | 2ITL: {answer_2['itl_ms']:.2f} ms/token")