
import requests
import time
import statistics
from datetime import datetime

# -----------------------------------------
# 1. CONFIGURATION
# -----------------------------------------

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:1b"

# Generation settings to compare
TEMPERATURES = [0.0, 0.2, 0.7]

TOP_P = 0.9
MAX_TOKENS = 120
REPEATS = 1

# -----------------------------------------
# 2. FIXED EVALUATION DATASET
# -----------------------------------------

test_cases = [
    {
        "question": "What is the minimum attendance required?",
        "context": (
            "Students must maintain a minimum attendance "
            "of 75% to be eligible for examinations."
        ),
        "keywords": ["75%", "attendance", "examinations"],
        "supported": True
    },

    {
        "question": "What are the library opening hours?",
        "context": (
            "The university library opens at 9 AM and "
            "closes at 5 PM on working days."
        ),
        "keywords": ["9 AM", "5 PM", "library"],
        "supported": True
    },

    {
        "question": "How can students pay examination fees?",
        "context": (
            "Students can pay examination fees through "
            "the university student portal using online payment."
        ),
        "keywords": ["examination fees", "student portal", "online"],
        "supported": True
    },

    {
        "question": "Who will be the next Vice Chancellor?",
        "context": (
            "No information about the next Vice Chancellor "
            "is available in the retrieved documents."
        ),
        "keywords": [],
        "supported": False
    }
]

# -----------------------------------------
# 3. GENERATE ANSWER USING OLLAMA
# -----------------------------------------

def generate_answer(question, context, temperature):

    prompt = f"""
You are a university document assistant.

Answer the question using ONLY the retrieved context.

If the answer is not available in the context,
clearly say that the information is not available.

Do not invent facts.

Retrieved Context:
{context}

Question:
{question}

Answer:
"""

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": TOP_P,
            "num_predict": MAX_TOKENS
        }
    }

    start_time = time.perf_counter()

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    answer = response.json()["response"]

    end_time = time.perf_counter()

    latency = (end_time - start_time) * 1000

    return answer.strip(), latency


# -----------------------------------------
# 4. MEASURE ANSWER QUALITY
# -----------------------------------------

def evaluate_answer(answer, test_case):

    answer_lower = answer.lower()

    if not test_case["supported"]:

        refusal_words = [
            "not available",
            "no information",
            "cannot determine",
            "not provided",
            "insufficient information",
            "don't know",
            "do not know"
        ]

        refused = any(
            word in answer_lower for word in refusal_words
        )

        return 1.0 if refused else 0.0

    keywords = test_case["keywords"]

    matched = sum(
        1 for word in keywords
        if word.lower() in answer_lower
    )

    return matched / len(keywords)


# -----------------------------------------
# 5. RUN GENERATION EXPERIMENTS
# -----------------------------------------

results = []

print("\n==========================================")
print(" GENERATION DEFAULTS BENCHMARK")
print(" Release: v0.2")
print("==========================================")

for temperature in TEMPERATURES:

    print(f"\nTesting Temperature: {temperature}")

    scores = []
    latencies = []
    refusal_scores = []

    for repeat in range(REPEATS):

        for index, case in enumerate(test_cases):

            try:

                answer, latency = generate_answer(
                    case["question"],
                    case["context"],
                    temperature
                )

                quality = evaluate_answer(answer, case)

                scores.append(quality)
                latencies.append(latency)

                if not case["supported"]:
                    refusal_scores.append(quality)

                print(f"\nQuestion: {case['question']}")
                print(f"Answer: {answer}")
                print(f"Quality Score: {quality:.2f}")
                print(f"Latency: {latency:.2f} ms")

            except requests.exceptions.RequestException as error:

                print("\nOllama API Error:", error)
                raise SystemExit(
                    "Experiment stopped. Check Ollama and model."
                )

    average_quality = statistics.mean(scores)
    average_latency = statistics.mean(latencies)
    refusal_rate = statistics.mean(refusal_scores) * 100

    results.append({
        "temperature": temperature,
        "quality": average_quality * 100,
        "latency": average_latency,
        "refusal": refusal_rate
    })


# -----------------------------------------
# 6. DISPLAY COMPARISON RESULTS
# -----------------------------------------

print("\n\n==========================================")
print(" EXPERIMENT COMPARISON")
print("==========================================")

print(
    f"{'Temp':<10}"
    f"{'Quality %':<15}"
    f"{'Latency ms':<15}"
    f"{'Refusal %':<12}"
)

for result in results:

    print(
        f"{result['temperature']:<10}"
        f"{result['quality']:<15.2f}"
        f"{result['latency']:<15.2f}"
        f"{result['refusal']:<12.2f}"
    )


# -----------------------------------------
# 7. SELECT BEST GENERATION DEFAULT
# -----------------------------------------

# Highest measured quality is preferred.
# If quality is equal, prefer higher refusal
# performance, then lower latency.

best = sorted(
    results,
    key=lambda x: (
        -x["quality"],
        -x["refusal"],
        x["latency"]
    )
)[0]

print("\n==========================================")
print(" SELECTED GENERATION DEFAULTS")
print("==========================================")

print("Temperature :", best["temperature"])
print("Top-p       :", TOP_P)
print("Max Tokens  :", MAX_TOKENS)
print("Quality     :", round(best["quality"], 2), "%")
print("Latency     :", round(best["latency"], 2), "ms")
print("Refusal     :", round(best["refusal"], 2), "%")


# -----------------------------------------
# 8. GENERATE ADR-001 DOCUMENT
# -----------------------------------------

adr_content = f"""
# ADR-001: Select Generation Defaults
## Release v0.2

### Status
Accepted based on the benchmark results.

### Context
Different LLM generation configurations were tested
using a fixed university document question dataset.

### Decision
The selected generation configuration is:

- Model: {MODEL_NAME}
- Temperature: {best['temperature']}
- Top-p: {TOP_P}
- Maximum output tokens: {MAX_TOKENS}

### Measured Evidence

| Temperature | Quality (%) | Latency (ms) | Refusal (%) |
|---|---:|---:|---:|
"""

for result in results:

    adr_content += (
        f"| {result['temperature']} "
        f"| {result['quality']:.2f} "
        f"| {result['latency']:.2f} "
        f"| {result['refusal']:.2f} |\n"
    )

adr_content += f"""

### Rationale
Temperature {best['temperature']} was selected because
it achieved the best measured quality under the
defined selection criteria.

### Consequences
- Generation defaults are based on experimental evidence.
- Answers are expected to remain grounded in retrieved context.
- Unsupported questions are evaluated for refusal.
- Latency is monitored for performance.
- Future versions can repeat this benchmark.

### Evaluation Limitations
The quality score uses keyword coverage as a simple
automatic proxy. It does not prove complete factual
correctness. Human review and citation verification
are required for stronger evaluation.

### Release
v0.2

### Decision Date
{datetime.now().strftime("%Y-%m-%d")}
"""

with open("ADR-001.md", "w", encoding="utf-8") as file:
    file.write(adr_content)

print("\nADR-001.md created successfully!")

print("\n========== EXPERIMENT COMPLETED ==========")
