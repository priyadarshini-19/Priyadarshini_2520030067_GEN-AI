# ============================================================
# EMBEDDINGS LAB
# Sentence-Transformers vs TF-IDF vs BM25
# Course Material Retrieval and Performance Evaluation System
# ============================================================

import numpy as np
import time
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi


# ------------------------------------------------------------
# STEP 1: COURSE MATERIAL DOCUMENTS
# ------------------------------------------------------------

documents = [
    {
        "id": "D1",
        "title": "Attendance Policy",
        "content": "Students must maintain minimum attendance to appear for university examinations. Attendance requirements are important."
    },
    {
        "id": "D2",
        "title": "Examination Regulations",
        "content": "University examinations are conducted according to academic regulations. Students must follow examination rules and schedules."
    },
    {
        "id": "D3",
        "title": "Embeddings",
        "content": "Embeddings convert sentences into dense numerical vectors. Similar meanings are represented by nearby vectors in vector space."
    },
    {
        "id": "D4",
        "title": "TF-IDF",
        "content": "TF-IDF calculates word importance using term frequency and inverse document frequency. It is used for sparse information retrieval."
    },
    {
        "id": "D5",
        "title": "BM25",
        "content": "BM25 ranks documents using term frequency, inverse document frequency and document length normalization."
    },
    {
        "id": "D6",
        "title": "RAG Architecture",
        "content": "Retrieval Augmented Generation retrieves relevant document chunks and provides context to a language model to generate grounded answers."
    },
    {
        "id": "D7",
        "title": "Vector Databases",
        "content": "Vector databases store embeddings and support efficient similarity search using approximate nearest neighbour indexing."
    },
    {
        "id": "D8",
        "title": "Document Chunking",
        "content": "Large documents are divided into smaller text chunks with overlap to improve document retrieval and preserve context."
    }
]


# ------------------------------------------------------------
# STEP 2: STUDENT QUERIES
# ------------------------------------------------------------

queries = [
    {
        "query": "How can I find documents with similar meanings?",
        "relevant": ["D3", "D7"]
    },
    {
        "query": "What is the minimum attendance required for exams?",
        "relevant": ["D1"]
    },
    {
        "query": "How does a system retrieve relevant information for an AI answer?",
        "relevant": ["D6", "D8"]
    },
    {
        "query": "Explain term frequency and inverse document frequency.",
        "relevant": ["D4", "D5"]
    }
]


corpus = [doc["content"] for doc in documents]
doc_ids = [doc["id"] for doc in documents]


# ------------------------------------------------------------
# STEP 3: PERFORMANCE EVALUATION FUNCTIONS
# ------------------------------------------------------------

def evaluate(ranked_ids, relevant_ids):

    relevant_ids = set(relevant_ids)

    # Precision at 1
    p_at_1 = (
        1.0 if ranked_ids and ranked_ids[0] in relevant_ids
        else 0.0
    )

    # Recall at 3
    top_3 = ranked_ids[:3]

    recall_at_3 = (
        sum(1 for d in top_3 if d in relevant_ids)
        / len(relevant_ids)
    )

    # Mean Reciprocal Rank
    mrr = 0.0

    for position, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant_ids:
            mrr = 1.0 / position
            break

    # nDCG at 5
    top_5 = ranked_ids[:5]

    dcg = sum(
        1.0 / np.log2(position + 1)
        for position, doc_id in enumerate(top_5, start=1)
        if doc_id in relevant_ids
    )

    ideal_count = min(len(relevant_ids), 5)

    idcg = sum(
        1.0 / np.log2(position + 1)
        for position in range(1, ideal_count + 1)
    )

    ndcg_at_5 = dcg / idcg if idcg > 0 else 0.0

    return {
        "P@1": p_at_1,
        "Recall@3": recall_at_3,
        "MRR": mrr,
        "nDCG@5": ndcg_at_5
    }


# ------------------------------------------------------------
# STEP 4: SENTENCE-TRANSFORMERS RETRIEVAL
# ------------------------------------------------------------

def sentence_transformer_retrieval():

    print("\nLoading Sentence Transformer Model...")

    start = time.perf_counter()

    model = SentenceTransformer("all-MiniLM-L6-v2")

    document_embeddings = model.encode(
        corpus,
        normalize_embeddings=True
    )

    build_time = time.perf_counter() - start

    def search(query):

        query_embedding = model.encode(
            [query],
            normalize_embeddings=True
        )

        scores = np.dot(
            document_embeddings,
            query_embedding[0]
        )

        return scores

    return search, build_time


# ------------------------------------------------------------
# STEP 5: TF-IDF RETRIEVAL
# ------------------------------------------------------------

def tfidf_retrieval():

    start = time.perf_counter()

    vectorizer = TfidfVectorizer()

    tfidf_matrix = vectorizer.fit_transform(corpus)

    build_time = time.perf_counter() - start

    def search(query):

        query_vector = vectorizer.transform([query])

        scores = cosine_similarity(
            query_vector,
            tfidf_matrix
        )[0]

        return scores

    return search, build_time


# ------------------------------------------------------------
# STEP 6: BM25 RETRIEVAL
# ------------------------------------------------------------

def bm25_retrieval():

    start = time.perf_counter()

    tokenized_corpus = [
        text.lower().split()
        for text in corpus
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    build_time = time.perf_counter() - start

    def search(query):

        tokenized_query = query.lower().split()

        scores = bm25.get_scores(tokenized_query)

        return scores

    return search, build_time


# ------------------------------------------------------------
# STEP 7: INITIALIZE ALL THREE RETRIEVAL TECHNIQUES
# ------------------------------------------------------------

print("\n==============================================")
print("       COURSE MATERIAL RETRIEVAL SYSTEM")
print("==============================================")

retrievers = {}

# Sentence Transformers
search, build_time = sentence_transformer_retrieval()

retrievers["Sentence-Transformers"] = {
    "search": search,
    "build_time": build_time
}

# TF-IDF
search, build_time = tfidf_retrieval()

retrievers["TF-IDF"] = {
    "search": search,
    "build_time": build_time
}

# BM25
search, build_time = bm25_retrieval()

retrievers["BM25"] = {
    "search": search,
    "build_time": build_time
}


# ------------------------------------------------------------
# STEP 8: RETRIEVAL AND PERFORMANCE EVALUATION
# ------------------------------------------------------------

results = {
    name: {
        "metrics": [],
        "query_times": [],
        "total_queries": 0
    }
    for name in retrievers
}


for method, details in retrievers.items():

    print("\n\n==============================================")
    print("       ", method.upper(), "RETRIEVAL")
    print("==============================================")

    for query_data in queries:

        query = query_data["query"]
        relevant = query_data["relevant"]

        start = time.perf_counter()

        scores = details["search"](query)

        query_time = (time.perf_counter() - start) * 1000

        # Rank documents in descending order
        ranked_indices = np.argsort(
            -scores,
            kind="stable"
        )

        # Exclude documents having zero lexical scores
        if method in ["TF-IDF", "BM25"]:
            ranked_indices = [
                i for i in ranked_indices if scores[i] > 0
            ]
        else:
            ranked_indices = list(ranked_indices)

        ranked_ids = [
            doc_ids[i] for i in ranked_indices
        ]

        # Evaluate retrieval performance
        metric = evaluate(ranked_ids, relevant)

        results[method]["metrics"].append(metric)

        results[method]["query_times"].append(query_time)

        results[method]["total_queries"] += 1

        # Display retrieval results
        print("\nQuery:", query)

        print("Expected Relevant Documents:", relevant)

        print("Top 3 Retrieved Documents:")

        for index in ranked_indices[:3]:

            print(
                doc_ids[index],
                "-",
                documents[index]["title"],
                "| Score:",
                round(float(scores[index]), 4)
            )

        print(
            "P@1:", round(metric["P@1"], 4),
            "| Recall@3:", round(metric["Recall@3"], 4),
            "| MRR:", round(metric["MRR"], 4),
            "| nDCG@5:", round(metric["nDCG@5"], 4)
        )

        print("Query Execution Time:", round(query_time, 4), "ms")


# ------------------------------------------------------------
# STEP 9: OVERALL PERFORMANCE COMPARISON
# ------------------------------------------------------------

print("\n\n==============================================================")
print("              OVERALL PERFORMANCE COMPARISON")
print("==============================================================")

summary = {}

for method, data in results.items():

    metrics = data["metrics"]

    avg_p1 = np.mean([m["P@1"] for m in metrics])

    avg_recall = np.mean([m["Recall@3"] for m in metrics])

    avg_mrr = np.mean([m["MRR"] for m in metrics])

    avg_ndcg = np.mean([m["nDCG@5"] for m in metrics])

    avg_query_time = np.mean(data["query_times"])

    build_time = retrievers[method]["build_time"]

    total_query_time = sum(data["query_times"])

    total_time = build_time * 1000 + total_query_time

    # Overall score based on four retrieval metrics
    performance_score = (
        avg_p1 + avg_recall + avg_mrr + avg_ndcg
    ) / 4 * 100

    summary[method] = {
        "P@1": avg_p1,
        "Recall@3": avg_recall,
        "MRR": avg_mrr,
        "nDCG@5": avg_ndcg,
        "Score": performance_score,
        "Build Time": build_time * 1000,
        "Avg Query Time": avg_query_time,
        "Total Time": total_time
    }


# ------------------------------------------------------------
# STEP 10: PRINT COMPARISON TABLE
# ------------------------------------------------------------

print(
    f"\n{'Technique':<23}"
    f"{'P@1':>9}"
    f"{'Recall@3':>11}"
    f"{'MRR':>9}"
    f"{'nDCG@5':>10}"
    f"{'Score %':>10}"
)

print("-" * 72)

for method, data in summary.items():

    print(
        f"{method:<23}"
        f"{data['P@1']:>9.3f}"
        f"{data['Recall@3']:>11.3f}"
        f"{data['MRR']:>9.3f}"
        f"{data['nDCG@5']:>10.3f}"
        f"{data['Score']:>10.2f}"
    )

print("\n\nEXECUTION TIME COMPARISON")

print("-" * 75)

print(
    f"{'Technique':<23}"
    f"{'Build (ms)':>14}"
    f"{'Avg Query (ms)':>17}"
    f"{'Total (ms)':>14}"
)

print("-" * 75)

for method, data in summary.items():

    print(
        f"{method:<23}"
        f"{data['Build Time']:>14.3f}"
        f"{data['Avg Query Time']:>17.3f}"
        f"{data['Total Time']:>14.3f}"
    )


# ------------------------------------------------------------
# STEP 11: FINAL PERFORMANCE ANALYSIS
# ------------------------------------------------------------

best_accuracy = max(
    summary,
    key=lambda method: summary[method]["Score"]
)

fastest_method = min(
    summary,
    key=lambda method: summary[method]["Avg Query Time"]
)

best_precision = max(
    summary,
    key=lambda method: summary[method]["P@1"]
)

best_recall = max(
    summary,
    key=lambda method: summary[method]["Recall@3"]
)

best_ranking = max(
    summary,
    key=lambda method: summary[method]["nDCG@5"]
)

print("\n\n==============================================================")
print("                 FINAL COMPARISON")
print("==============================================================")

print("\n1. SENTENCE-TRANSFORMERS")
print("   Uses semantic meaning to retrieve relevant documents.")
print("   Average Performance Score:",
      round(summary["Sentence-Transformers"]["Score"], 2), "%")

print("\n2. TF-IDF")
print("   Uses important matching keywords for document retrieval.")
print("   Average Performance Score:",
      round(summary["TF-IDF"]["Score"], 2), "%")

print("\n3. BM25")
print("   Uses term frequency, inverse document frequency and")
print("   document length normalization for ranking.")
print("   Average Performance Score:",
      round(summary["BM25"]["Score"], 2), "%")


print("\n\n==============================================================")
print("                 PERFORMANCE RESULTS")
print("==============================================================")

print("\nBest Overall Retrieval Performance:", best_accuracy)

print("Fastest Average Query Retrieval:", fastest_method)

print("Best Precision@1:", best_precision)

print("Best Recall@3:", best_recall)

print("Best Ranking Quality (nDCG@5):", best_ranking)


print("\n\n==============================================================")
print("                  FINAL CONCLUSION")
print("==============================================================")

print(
    "\nThe three retrieval techniques were evaluated using "
    "Precision@1, Recall@3, MRR and nDCG@5."
)

print(
    "\nSentence-Transformers focuses on semantic meaning, "
    "while TF-IDF and BM25 focus on keyword-based retrieval."
)

print(
    "\nThe overall performance score is calculated using "
    "the average of the four retrieval metrics."
)

print(
    "\nThe fastest technique is identified separately using "
    "average query execution time."
)

print(
    "\nThe best overall retrieval technique for this dataset is:",
    best_accuracy
)

print("\n========== LAB EXECUTION COMPLETED ==========")
