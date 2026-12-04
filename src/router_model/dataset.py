"""Dataset construction for the Smart LLM Router PyTorch classifier.

Combines real public Hugging Face datasets:
- Complex (label = 1):
    * openai/gsm8k (multi-step mathematical word problems)
    * cais/mmlu hard STEM/logic/law subsets (stem questions without MC leakage)
    * Curated software engineering, system design, debugging & reasoning prompts
- Simple (label = 0):
    * databricks/databricks-dolly-15k (short factual/QA/classification prompts)
    * rajpurkar/squad (concise factoid QA)
    * Curated everyday chat, definition, translation & formatting prompts
"""

from __future__ import annotations

import logging
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

# Hard MMLU subjects requiring multi-step domain reasoning
HARD_MMLU_SUBJECTS = [
    "abstract_algebra",
    "college_mathematics",
    "college_physics",
    "formal_logic",
    "machine_learning",
    "computer_security",
    "econometrics",
    "college_chemistry",
]

# Keywords that indicate a Dolly prompt is actually complex (exclude from Simple class)
_COMPLEX_FILTER_RE = re.compile(
    r"\b(prove|theorem|algorithm|dynamic programming|implement|debug|refactor|"
    r"derive|differential equation|integral|eigenvalue|big-?o|time complexity|"
    r"distributed system|architecture|sql query|regex|optimize|cryptograph|"
    r"step-by-step calculation|probability that|how many ways)\b",
    re.IGNORECASE,
)

# Curated real-world Simple prompts (ensures strong generalization on chat/assistant queries)
CURATED_SIMPLE_PROMPTS: List[str] = [
    "What is the capital of France?",
    "Translate 'Good morning, how are you?' into Spanish.",
    "Give me a 2-sentence summary of what photosynthesis is.",
    "Who wrote Pride and Prejudice?",
    "Convert 72 degrees Fahrenheit to Celsius.",
    "List 5 healthy breakfast ideas.",
    "What does HTTP stand for?",
    "Write a short thank-you note to a colleague for helping with a presentation.",
    "What is the boiling point of water at sea level?",
    "Give me 3 synonyms for the word 'efficient'.",
    "Hey! How is your day going?",
    "Fix the grammar in this sentence: 'She don't like apples very much.'",
    "What year did the Apollo 11 moon landing happen?",
    "Explain what an API is in one simple sentence.",
    "What is the largest ocean on Earth?",
    "Format the date 2026-11-26 in a friendly US format.",
    "Name the planets in our solar system in order from the Sun.",
    "Translate 'Where is the train station?' to French.",
    "What is the chemical symbol for gold?",
    "Write a friendly out-of-office email reply for a 3-day vacation.",
    "Who painted the Mona Lisa?",
    "What is the difference between 'affect' and 'effect'?",
    "Give me a one-line motivational quote for Monday morning.",
    "What currency is used in Japan?",
    "Spell 'accommodate' and use it in a short sentence.",
    "Summarize this headline in 5 words: Local bakery wins national award for sourdough bread.",
    "What is the square root of 144?",
    "Classify the sentiment of this review as positive, negative, or neutral: 'The shipping was fast and the jacket fits great!'",
    "Extract the person's name and city from: 'Priya Sharma moved to Bengaluru last month.'",
    "Turn these bullet points into a short polite Slack message: meeting moved to 3pm, bring slides.",
    "What is the primary language spoken in Brazil?",
    "Define the word 'ephemeral' briefly.",
    "How many continents are there on Earth?",
    "Write a catchy subject line for a product launch newsletter.",
    "What does JSON stand for?",
    "Give me 4 gift ideas for someone who loves coffee.",
    "Convert 5 kilometers to miles.",
    "What color do you get when you mix blue and yellow?",
    "Rewrite this casually: 'I would appreciate it if you could send the document by Friday.'",
    "What is the tallest mountain in the world?",
    "Is a tomato technically a fruit or a vegetable?",
    "List 3 popular Python web frameworks.",
    "What time zone is New York in?",
    "Give a brief definition of machine learning for a beginner.",
    "Translate 'Thank you very much' into German.",
    "What is the freezing point of water in Celsius?",
    "Suggest 3 short names for a pet golden retriever.",
    "Classify this support ticket into Billing, Technical, or General: 'I need a copy of my invoice from October.'",
    "Write a haiku about autumn rain.",
    "What is the capital city of Japan?",
    "How many days are in a leap year?",
    "Explain the meaning of the idiom 'break a leg'.",
    "Convert 250 grams to ounces.",
    "Who invented the telephone?",
    "Give me 3 fun facts about dolphins.",
    "Correct the spelling: 'Recieve the seperate calender tomorow.'",
    "What is the main ingredient in guacamole?",
    "List 5 European capital cities.",
    "What does CPU stand for?",
    "Say hello in Italian, Japanese, and Arabic.",
    "What is 15 percent of 200?",
    "Name three renewable energy sources.",
    "Give a one-sentence description of the Eiffel Tower.",
    "Extract the email address from: 'Contact support at help@example.com for returns.'",
    "Write a 1-sentence welcome message for a new team member named Alex.",
    "What is the fastest land animal?",
    "How many minutes are in 3 hours?",
    "Summarize the plot of Romeo and Juliet in two sentences.",
    "What does RAM stand for in computing?",
    "List 4 common HTTP status codes and their short names.",
    "What is the antonym of 'transparent'?",
    "Translate 'I am learning Python' into Hindi.",
    "Who was the first President of the United States?",
    "Give me a quick checklist for packing for a weekend trip.",
    "What is the capital of Australia?",
    "Explain what a PDF file is in simple terms.",
    "Write a short birthday wish for a friend.",
    "What is the longest river in South America?",
    "Convert 100 USD to cents.",
    "Name two differences between a list and a tuple in Python.",
]

# Curated real-world Complex prompts (coding, architecture, math proofs, deep debugging, analysis)
CURATED_COMPLEX_PROMPTS: List[str] = [
    "Design a distributed rate limiter supporting 100k requests/sec across multiple regions with eventual consistency trade-offs and Redis Lua script pseudocode.",
    "Prove by mathematical induction that for all integers n >= 1, the sum of the first n odd positive integers equals n^2, and explain where the inductive hypothesis is used.",
    "Implement a thread-safe LRU cache in Python with O(1) get and put operations using a doubly linked list and hash map, handling concurrent read/write contention.",
    "My PyTorch training loop has decreasing training loss but validation loss diverges after epoch 2 and gradients spike on batch 140. Diagnose the root causes and provide a concrete debugging checklist with code fixes.",
    "Compare Raft and Paxos consensus algorithms across leader election, log replication, network partition behavior, and split-brain mitigation.",
    "Write a SQL query using window functions and CTEs to compute 7-day rolling retention cohorts and detect anomalies where retention drops more than 2 standard deviations below the trailing 30-day mean.",
    "Derive the backpropagation gradient of Cross-Entropy Loss combined with Softmax with respect to the pre-softmax logits, showing every algebraic simplification.",
    "Analyze the time and space complexity of Dijkstra's algorithm with a binary heap vs. a Fibonacci heap, and prove why Dijkstra fails when negative edge weights exist.",
    "Design a zero-downtime database migration strategy to split a 2TB monolithic PostgreSQL orders table into a sharded microservice schema with dual-write verification and rollback triggers.",
    "Debug this race condition: two async FastAPI workers read an account balance, check balance >= amount, and update the row without SELECT FOR UPDATE. Explain isolation levels (Read Committed vs Serializable) and write the exact fix.",
    "Explain how FlashAttention reduces HBM memory I/O from O(N^2) to O(N) using tiling and online softmax rescaling, including the exact recurrence equations for running max and normalization factor.",
    "Given an array of n integers, design an O(n log n) algorithm to count the number of inversions using merge sort, write clean Python code, and prove its correctness.",
    "Evaluate the trade-offs between LoRA, QLoRA, and full fine-tuning for adapting a 7B parameter LLM on 24GB VRAM, including memory footprint formulas for weights, gradients, optimizer states, and activations.",
    "A fair 6-sided die is rolled repeatedly until the sum of all rolls is at least 100. Using the Central Limit Theorem and renewal theory, approximate the expected number of rolls and the variance.",
    "Write a compiler pass in Python that performs constant folding and dead-code elimination on a three-address-code intermediate representation, handling basic blocks and control-flow edges.",
    "Analyze the security vulnerabilities in JWT authentication when algorithms are not pinned (alg=none and RS256-to-HS256 key confusion attacks), and design a hardened verification middleware.",
    "Solve the recurrence relation T(n) = 3T(n/2) + n^2 log n using the Master Theorem or recursion trees, and prove the tight asymptotic bound.",
    "Architect an end-to-end RAG evaluation pipeline that separates retrieval failure from generation hallucination using Recall@k, MRR, faithfulness scoring, and counterfactual perturbation tests.",
    "Explain the CAP theorem and PACELC theorem in detail, then classify DynamoDB, Cassandra, PostgreSQL, and Spanner with concrete failure scenarios during a cross-AZ partition.",
    "Write a PyTorch custom autograd Function implementing Straight-Through Estimator (STE) quantization for 4-bit weights, including forward quantization, clamping, and backward gradient flow.",
    "You have a weighted directed graph with possible negative cycles. Implement Bellman-Ford to detect any negative cycle reachable from the source and reconstruct the exact cycle vertices.",
    "Compare KV-cache memory consumption between Multi-Head Attention (MHA), Multi-Query Attention (MQA), and Grouped-Query Attention (GQA) for a 32-layer model with hidden dimension 4096 and context length 32768.",
    "Given a nonlinear system dx/dt = x(3 - x - 2y) and dy/dt = y(2 - x - y), find all equilibrium points, compute the Jacobian matrix at each point, and classify their stability via eigenvalues.",
    "Design a low-latency LLM routing gateway that minimizes p99 latency under bursty traffic using dynamic batching, circuit breakers, adaptive confidence thresholds, and fallback queues.",
    "Implement a lock-free ring buffer in C++ using std::atomic with acquire-release memory ordering, and explain why memory_order_relaxed is insufficient for the head/tail publication.",
    "Critically analyze why naive accuracy is misleading on imbalanced fraud detection datasets (0.1% positive rate), derive Precision-Recall AUC vs ROC-AUC differences, and formulate cost-sensitive thresholding.",
    "Write a Python script using asyncio to build a bounded concurrency web crawler with exponential backoff, per-domain rate limiting, graceful cancellation, and deduplication.",
    "Prove that the halting problem is undecidable using diagonalization, and explain how Rice's Theorem generalizes undecidability to non-trivial semantic properties of programs.",
    "Optimize a slow PyTorch DataLoader pipeline bottlenecked by CPU image decoding and small random disk reads on NVMe storage; detail pinned memory, persistent workers, prefetching, and WebDataset sharding.",
    "Derive the closed-form solution for Ridge Regression (L2-regularized least squares), show why X^T X + lambda I is always invertible for lambda > 0, and connect it to a Gaussian prior in MAP estimation.",
    "Design a multi-tenant SaaS authorization architecture combining RBAC and ReBAC (Zanzibar-style tuples), detailing permission caching invalidation and cycle detection in group hierarchies.",
    "Explain how Speculative Decoding accelerates autoregressive LLM inference without changing the output distribution, deriving the exact acceptance probability min(1, p(x)/q(x)) and residual resampling.",
    "Solve the 0/1 Knapsack problem with item weight reconstruction using bottom-up dynamic programming, then reduce its space complexity to O(W) and explain why reconstruction needs extra bookkeeping.",
    "Compare B-Trees and LSM-Trees for write-heavy time-series workloads, quantifying write amplification, read amplification, space amplification, and compaction latency spikes.",
    "Given two sorted arrays of sizes m and n, write an O(log(min(m, n))) binary search algorithm to find the median of the combined sorted arrays, proving all boundary invariants.",
    "Formulate the dual problem of a soft-margin Support Vector Machine using Lagrange multipliers and KKT conditions, and show how the kernel trick emerges from the inner products.",
    "Diagnose why a Kubernetes microservice experiences periodic OOMKills despite Go heap metrics staying below 60% of the container limit, analyzing cgroup page cache, GOMEMLIMIT, and memory fragmentation.",
    "Implement Temperature Scaling calibration in PyTorch using L-BFGS over validation logits, explain why temperature preserves top-1 accuracy while reducing Expected Calibration Error (ECE).",
    "Design an A/B testing statistical framework with sequential testing (alpha spending / O'Brien-Fleming boundaries) to avoid peeking inflation while detecting a 1.5% relative lift at 80% power.",
    "Explain Byzantine Fault Tolerance and prove why asynchronous/partially synchronous BFT protocols require at least 3f + 1 replicas to tolerate f Byzantine faults.",
]


@dataclass
class DatasetBundle:
    """Train/val/test text and binary label splits (0=simple, 1=complex)."""

    train_texts: List[str]
    train_labels: List[int]
    val_texts: List[str]
    val_labels: List[int]
    test_texts: List[str]
    test_labels: List[int]
    source_counts: Dict[str, int]


def _clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    return text


def _load_hf_datasets(
    max_per_class: int,
    seed: int = 42,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Load real public datasets from Hugging Face Hub.

    Returns:
        simple_samples: list of (text, source_name)
        complex_samples: list of (text, source_name)
    """
    from datasets import load_dataset

    rng = random.Random(seed)
    simple_samples: List[Tuple[str, str]] = []
    complex_samples: List[Tuple[str, str]] = []

    # 1. Complex: GSM8K multi-step math word problems
    target_gsm8k = int(max_per_class * 0.50)
    try:
        logger.info("Loading openai/gsm8k (train)...")
        gsm = load_dataset("openai/gsm8k", "main", split="train")
        indices = list(range(len(gsm)))
        rng.shuffle(indices)
        for idx in indices:
            q = _clean_text(gsm[idx]["question"])
            if 30 <= len(q) <= 650:
                complex_samples.append((q, "gsm8k"))
                if len(complex_samples) >= target_gsm8k:
                    break
        logger.info("Loaded %d GSM8K complex prompts.", len(complex_samples))
    except Exception as exc:
        logger.warning("Could not load openai/gsm8k: %s", exc)

    # 2. Complex: MMLU hard STEM/logic/law subsets (stem questions only to avoid MC shortcutting)
    target_mmlu = int(max_per_class * 0.42)
    mmlu_collected = 0
    per_subject = max(20, target_mmlu // len(HARD_MMLU_SUBJECTS) + 15)
    for subj in HARD_MMLU_SUBJECTS:
        if mmlu_collected >= target_mmlu:
            break
        try:
            ds = load_dataset("cais/mmlu", subj, split="test")
            indices = list(range(len(ds)))
            rng.shuffle(indices)
            subj_added = 0
            for idx in indices:
                q = _clean_text(ds[idx]["question"])
                # Avoid trivial fill-in-the-blank stubs without context
                if 35 <= len(q) <= 650 and "____" not in q[:15]:
                    complex_samples.append((q, f"mmlu:{subj}"))
                    mmlu_collected += 1
                    subj_added += 1
                    if subj_added >= per_subject or mmlu_collected >= target_mmlu:
                        break
        except Exception as exc:
            logger.warning("Could not load cais/mmlu (%s): %s", subj, exc)
    logger.info("Loaded %d MMLU hard complex prompts.", mmlu_collected)

    # 3. Simple: Databricks Dolly 15k (short straightforward QA/classification/extraction)
    target_dolly = int(max_per_class * 0.55)
    try:
        logger.info("Loading databricks/databricks-dolly-15k (train)...")
        dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
        indices = list(range(len(dolly)))
        rng.shuffle(indices)
        simple_cats = {"open_qa", "closed_qa", "classification", "information_extraction", "general_qa"}
        for idx in indices:
            row = dolly[idx]
            cat = row.get("category", "")
            instr = _clean_text(row.get("instruction", ""))
            ctx = _clean_text(row.get("context", ""))
            if cat not in simple_cats:
                continue
            if not (15 <= len(instr) <= 220):
                continue
            if _COMPLEX_FILTER_RE.search(instr):
                continue
            # Include short context if present and brief
            prompt = instr if not ctx or len(ctx) > 220 else f"{instr} Context: {ctx}"
            simple_samples.append((prompt, "dolly-15k"))
            if len(simple_samples) >= target_dolly:
                break
        logger.info("Loaded %d Dolly simple prompts.", len(simple_samples))
    except Exception as exc:
        logger.warning("Could not load databricks/databricks-dolly-15k: %s", exc)

    # 4. Simple: SQuAD concise factoid questions
    target_squad = int(max_per_class * 0.35)
    squad_collected = 0
    try:
        logger.info("Loading rajpurkar/squad (train)...")
        squad = load_dataset("rajpurkar/squad", split="train")
        indices = list(range(min(len(squad), 15000)))
        rng.shuffle(indices)
        for idx in indices:
            q = _clean_text(squad[idx]["question"])
            if 18 <= len(q) <= 180 and not _COMPLEX_FILTER_RE.search(q):
                simple_samples.append((q, "squad"))
                squad_collected += 1
                if squad_collected >= target_squad:
                    break
        logger.info("Loaded %d SQuAD simple prompts.", squad_collected)
    except Exception as exc:
        logger.warning("Could not load rajpurkar/squad: %s", exc)

    return simple_samples, complex_samples


def build_router_dataset(
    max_samples: int = 1600,
    seed: int = 42,
    use_hf: bool = True,
) -> DatasetBundle:
    """Build a balanced, deduplicated train/val/test dataset for query difficulty classification.

    Args:
        max_samples: Total target samples across both classes (split 50/50 simple vs complex).
        seed: Random seed for reproducible sampling and splits.
        use_hf: Whether to fetch real public datasets from Hugging Face Hub.
    """
    rng = random.Random(seed)
    max_per_class = max_samples // 2

    simple_pool: List[Tuple[str, str]] = []
    complex_pool: List[Tuple[str, str]] = []

    if use_hf:
        hf_simple, hf_complex = _load_hf_datasets(max_per_class=max_per_class, seed=seed)
        simple_pool.extend(hf_simple)
        complex_pool.extend(hf_complex)

    # Always mix in curated real-world chat/coding/reasoning prompts so live assistant prompts generalize well
    for s in CURATED_SIMPLE_PROMPTS:
        simple_pool.append((_clean_text(s), "curated_simple"))
    for c in CURATED_COMPLEX_PROMPTS:
        complex_pool.append((_clean_text(c), "curated_complex"))

    # Deduplicate by lowercase text
    def _dedup(items: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        seen = set()
        out = []
        for text, src in items:
            key = text.lower()
            if key and key not in seen:
                seen.add(key)
                out.append((text, src))
        return out

    simple_pool = _dedup(simple_pool)
    complex_pool = _dedup(complex_pool)

    # Guarantee curated examples stay represented when trimming to max_per_class
    def _balanced_trim(items: List[Tuple[str, str]], limit: int) -> List[Tuple[str, str]]:
        curated = [x for x in items if x[1].startswith("curated_")]
        external = [x for x in items if not x[1].startswith("curated_")]
        rng.shuffle(external)
        keep_ext = max(0, limit - len(curated))
        selected = curated + external[:keep_ext]
        rng.shuffle(selected)
        return selected[:limit]

    effective_per_class = min(max_per_class, len(simple_pool), len(complex_pool))
    simple_final = _balanced_trim(simple_pool, effective_per_class)
    complex_final = _balanced_trim(complex_pool, effective_per_class)

    source_counts: Dict[str, int] = {}
    texts: List[str] = []
    labels: List[int] = []

    for text, src in simple_final:
        texts.append(text)
        labels.append(0)
        source_counts[src] = source_counts.get(src, 0) + 1

    for text, src in complex_final:
        texts.append(text)
        labels.append(1)
        source_counts[src] = source_counts.get(src, 0) + 1

    # Stratified 70% train / 15% val / 15% test split
    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        texts,
        labels,
        test_size=0.30,
        random_state=seed,
        stratify=labels,
    )
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts,
        temp_labels,
        test_size=0.50,
        random_state=seed,
        stratify=temp_labels,
    )

    return DatasetBundle(
        train_texts=list(train_texts),
        train_labels=list(train_labels),
        val_texts=list(val_texts),
        val_labels=list(val_labels),
        test_texts=list(test_texts),
        test_labels=list(test_labels),
        source_counts=source_counts,
    )
