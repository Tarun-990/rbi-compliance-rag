import argparse
import importlib
import json
import time

from dotenv import load_dotenv
from datasets import Dataset
from tqdm import tqdm
from ragas import evaluate
from ragas.run_config import RunConfig
from ragas.metrics import (
    AnswerRelevancy,
    faithfulness,
    context_precision,
    context_recall,
)
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import BASE_DIR, EMBEDDING_MODEL
from src.retriever import RBIRetriever
from src.generator import generate_answer

load_dotenv()

GOLDEN_PATH = BASE_DIR / "eval" / "golden_set.json"
RESULTS_DIR = BASE_DIR / "eval" / "results"


def run_eval(mode: str, limit: int = None):
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    if limit:
        golden = golden[:limit]

    retriever = RBIRetriever(mode=mode)

    questions, answers, contexts_list, ground_truths, latencies_ms = [], [], [], [], []

    for item in tqdm(golden, desc=f"Evaluating [{mode}]"):
        q = item["question"]
        gt = item["ground_truth"]

        t0 = time.perf_counter()
        docs = retriever.retrieve(q, top_k=5)
        ans = generate_answer(q, docs)
        latency = (time.perf_counter() - t0) * 1000

        questions.append(q)
        answers.append(ans)
        contexts_list.append([d["text"] for d in docs])
        ground_truths.append(gt)
        latencies_ms.append(round(latency, 1))
        time.sleep(2)  # light pacing for Gemini free tier

    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts_list,
        "ground_truth": ground_truths,
    })

    try:
        ChatGoogleGenerativeAI = importlib.import_module(
            "langchain_google_genai"
        ).ChatGoogleGenerativeAI
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install the missing dependency with: pip install langchain-google-genai"
        ) from exc

    judge_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
    judge_emb = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    run_config = RunConfig(max_workers=1, max_retries=5, timeout=120)
    answer_relevancy_metric = AnswerRelevancy(strictness=1)

    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy_metric, context_precision, context_recall],
        llm=judge_llm,
        embeddings=judge_emb,
        run_config=run_config,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = result.to_pandas()
    df["latency_ms"] = latencies_ms
    df["mode"] = mode
    out_csv = RESULTS_DIR / f"results_{mode}.csv"
    df.to_csv(out_csv, index=False)

    print(f"\n=== [{mode}] RAGAS Summary ===")
    print(result)
    print(f"Avg Latency: {sum(latencies_ms) / len(latencies_ms):.1f} ms")
    print(f"Saved detailed results to {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["v0", "v1", "v2", "v3"], default="v0")
    parser.add_argument("--limit", type=int, default=None, help="Run quick smoke test on N questions")
    args = parser.parse_args()
    run_eval(args.mode, args.limit)