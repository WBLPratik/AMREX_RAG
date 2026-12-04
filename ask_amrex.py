"""
Step 3 of the AMReX RAG pipeline: ask a question.

Examples:
  python ask_amrex.py "fill a MultiFab with a ParallelFor loop"
  python ask_amrex.py "fill a MultiFab with a ParallelFor loop" --no-rag
  python ask_amrex.py "fill a MultiFab with a ParallelFor loop" --model qwen2.5-coder:1.5b --k 3

--no-rag sends the question to the model without any retrieved code.
Use it to get the baseline you compare against.
"""
import argparse
import collections
import json
import math
import os
import re
import sys

import chromadb
import requests

from index_amrex import CHUNKS_FILE, COLLECTION, DB_PATH, OLLAMA, embed

PROMPT_CHARS = 3000  # max characters of each retrieved snippet sent to the model

SYSTEM = (
    "You are an expert in AMReX (the C++ adaptive mesh refinement framework). "
    "Write correct, compilable C++17. Use the loop style shown in the snippets; "
    "otherwise use amrex::ParallelFor with AMREX_GPU_DEVICE lambdas so the code "
    "runs on CPU and GPU. When reference snippets are given, use the exact AMReX "
    "names and signatures from them. If a snippet shows an existing AMReX "
    "function that already does the job (for example MultiFab::Copy), call that "
    "function instead of writing your own loop. Copy a formula from a snippet "
    "only if the snippet clearly matches the request; if no snippet matches, "
    "say so and answer from general knowledge, clearly marked as such. "
    "Only #include headers that appear in the "
    "snippets or that you are sure exist. If a part of your answer is not "
    "covered by the snippets, say that it comes from general knowledge. Give the "
    "code first, then at most three short sentences of explanation."
)



# ---------------- retrieval: dense, keyword (BM25) or hybrid ----------------
STOPWORDS = set(
    "a an the of to in on for and or with from into by is are be it its this that "
    "i me my we you your how do does can what which write make use using get set "
    "one another each every all amrex".split()
)
RRF_K = 60            # reciprocal rank fusion constant
CANDIDATES = 50       # how many results each search contributes before fusion
NAME_WEIGHT = 3       # the chunk name is repeated this many times for keyword search

_bm25 = None


def tokenize(text):
    """Lowercase identifiers, plus their camelCase / snake_case parts."""
    tokens = []
    for ident in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
        low = ident.lower()
        if low in STOPWORDS:
            continue
        tokens.append(low)
        parts = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", ident.replace("_", " "))
        if len(parts) > 1:
            tokens.extend(p.lower() for p in parts if p.lower() not in STOPWORDS and len(p) > 2)
    return tokens


class BM25:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.ids = [c["id"] for c in chunks]
        self.index = collections.defaultdict(list)   # token -> [(doc number, term count)]
        self.length = []
        for n, c in enumerate(chunks):
            name = (c["symbol"] + " ") * NAME_WEIGHT + os.path.basename(c["file"]) + " "
            counts = collections.Counter(tokenize(name + c["text"][:3000]))
            self.length.append(sum(counts.values()))
            for token, count in counts.items():
                self.index[token].append((n, count))
        self.avg = sum(self.length) / max(1, len(self.length))
        self.n_docs = len(chunks)

    def search(self, query, limit):
        scores = collections.defaultdict(float)
        for token in set(tokenize(query)):
            postings = self.index.get(token)
            if not postings:
                continue
            idf = math.log(1 + (self.n_docs - len(postings) + 0.5) / (len(postings) + 0.5))
            for n, tf in postings:
                norm = tf + self.k1 * (1 - self.b + self.b * self.length[n] / self.avg)
                scores[n] += idf * tf * (self.k1 + 1) / norm
        ranked = sorted(scores, key=scores.get, reverse=True)[:limit]
        return [self.ids[n] for n in ranked]


def load_keyword_search():
    global _bm25
    if _bm25 is None:
        with open(CHUNKS_FILE, encoding="utf-8") as f:
            chunks = [json.loads(line) for line in f]
        _bm25 = BM25(chunks)
        _bm25.by_id = {c["id"]: c for c in chunks}
    return _bm25


def strip_part(symbol):
    return re.sub(r"\s*\(part \d+/\d+\)$", "", symbol)


def dense_search(question, limit):
    collection = chromadb.PersistentClient(path=DB_PATH).get_collection(COLLECTION)
    vector = embed(["search_query: " + question])[0]
    result = collection.query(query_embeddings=[vector], n_results=limit)
    return [
        {"id": i, "text": doc, "meta": meta, "distance": dist}
        for i, doc, meta, dist in zip(result["ids"][0], result["documents"][0],
                                      result["metadatas"][0], result["distances"][0])
    ]


def retrieve(question, k, mode=None):
    """mode: 'dense' (default), 'keyword' or 'hybrid'. Env var AMREX_RETRIEVER also works."""
    mode = (mode or os.environ.get("AMREX_RETRIEVER", "dense")).lower()
    limit = max(k * 6, CANDIDATES)

    if mode == "dense":
        candidates = dense_search(question, limit)
    else:
        bm25 = load_keyword_search()
        keyword_ids = bm25.search(question, limit)
        dense = dense_search(question, limit) if mode == "hybrid" else []
        scores, info = collections.defaultdict(float), {}
        for rank, hit in enumerate(dense, start=1):
            scores[hit["id"]] += 1.0 / (RRF_K + rank)
            info[hit["id"]] = hit
        for rank, cid in enumerate(keyword_ids, start=1):
            scores[cid] += 1.0 / (RRF_K + rank)
        best = (2.0 if mode == "hybrid" else 1.0) / (RRF_K + 1)
        candidates = []
        for cid in sorted(scores, key=scores.get, reverse=True):
            c = bm25.by_id[cid]
            meta = {key: c[key] for key in ("file", "symbol", "kind", "start_line", "end_line",
                                            "doc_type", "module", "version") if key in c}
            candidates.append({
                "id": cid,
                "text": c["text"],
                "meta": meta,
                # smaller = closer, so the existing printing code keeps working
                "distance": 1.0 - scores[cid] / best,
            })

    hits, seen = [], set()
    for hit in candidates:
        key = (hit["meta"]["file"], strip_part(hit["meta"]["symbol"]))
        if key in seen:
            continue
        seen.add(key)
        hits.append({"text": hit["text"], "meta": hit["meta"], "distance": hit["distance"]})
        if len(hits) == k:
            break
    return hits


def build_user_message(question, hits):
    if not hits:
        return question
    parts = ["REFERENCE SNIPPETS FROM THE AMREX SOURCE AND DOCUMENTATION:"]
    for number, hit in enumerate(hits, start=1):
        m = hit["meta"]
        parts.append(
            "--- [%d] %s lines %s-%s (%s)\n%s"
            % (number, m["file"], m["start_line"], m["end_line"], m["symbol"], hit["text"][:PROMPT_CHARS])
        )
    parts.append("USER REQUEST:\n" + question)
    return "\n\n".join(parts)


def chat(model, user_message):
    try:
        r = requests.post(
            OLLAMA + "/api/chat",
            json={
                "model": model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": user_message},
                ],
                "options": {"temperature": 0.2, "num_ctx": 8192, "num_predict": 1024},
            },
            timeout=600,
        )
    except requests.exceptions.Timeout:
        return "[no answer: the model did not finish within 600 seconds]"
    if r.status_code != 200:
        raise RuntimeError("Ollama said: " + r.text)
    return r.json()["message"]["content"]

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--model", default="qwen2.5-coder:7b")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--no-rag", action="store_true")
    ap.add_argument("--retriever", choices=["dense", "keyword", "hybrid"], default=None,
                    help="search method (default: dense, or the AMREX_RETRIEVER variable)")
    args = ap.parse_args()

    hits = [] if args.no_rag else retrieve(args.question, args.k, args.retriever)
    answer = chat(args.model, build_user_message(args.question, hits))

    print(answer)
    print()
    if hits:
        print("Sources used (smaller distance = closer match):")
        for hit in hits:
            m = hit["meta"]
            print("  %s lines %s-%s | %s | distance %.3f"
                  % (m["file"], m["start_line"], m["end_line"], m["symbol"], hit["distance"]))
    else:
        print("(no retrieval: baseline run)")


if __name__ == "__main__":
    try:
        main()
    except requests.exceptions.ConnectionError:
        print("Cannot reach Ollama at", OLLAMA, "- is it running? Try: ollama list")
        sys.exit(1)"""
Step 3 of the AMReX RAG pipeline: ask a question.

Examples:
  python ask_amrex.py "fill a MultiFab with a ParallelFor loop"
  python ask_amrex.py "fill a MultiFab with a ParallelFor loop" --no-rag
  python ask_amrex.py "fill a MultiFab with a ParallelFor loop" --model qwen2.5-coder:1.5b --k 3

--no-rag sends the question to the model without any retrieved code.
Use it to get the baseline you compare against.
"""
import argparse
import collections
import json
import math
import os
import re
import sys

import chromadb
import requests

from index_amrex import CHUNKS_FILE, COLLECTION, DB_PATH, OLLAMA, embed

PROMPT_CHARS = 3000  # max characters of each retrieved snippet sent to the model

SYSTEM = (
    "You are an expert in AMReX (the C++ adaptive mesh refinement framework). "
    "Write correct, compilable C++17. Use the loop style shown in the snippets; "
    "otherwise use amrex::ParallelFor with AMREX_GPU_DEVICE lambdas so the code "
    "runs on CPU and GPU. When reference snippets are given, use the exact AMReX "
    "names and signatures from them. If a snippet shows an existing AMReX "
    "function that already does the job (for example MultiFab::Copy), call that "
    "function instead of writing your own loop. Copy a formula from a snippet "
    "only if the snippet clearly matches the request; if no snippet matches, "
    "say so and answer from general knowledge, clearly marked as such. "
    "Only #include headers that appear in the "
    "snippets or that you are sure exist. If a part of your answer is not "
    "covered by the snippets, say that it comes from general knowledge. Give the "
    "code first, then at most three short sentences of explanation."
)



# ---------------- retrieval: dense, keyword (BM25) or hybrid ----------------
STOPWORDS = set(
    "a an the of to in on for and or with from into by is are be it its this that "
    "i me my we you your how do does can what which write make use using get set "
    "one another each every all amrex".split()
)
RRF_K = 60            # reciprocal rank fusion constant
CANDIDATES = 50       # how many results each search contributes before fusion
NAME_WEIGHT = 3       # the chunk name is repeated this many times for keyword search

_bm25 = None


def tokenize(text):
    """Lowercase identifiers, plus their camelCase / snake_case parts."""
    tokens = []
    for ident in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
        low = ident.lower()
        if low in STOPWORDS:
            continue
        tokens.append(low)
        parts = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", ident.replace("_", " "))
        if len(parts) > 1:
            tokens.extend(p.lower() for p in parts if p.lower() not in STOPWORDS and len(p) > 2)
    return tokens


class BM25:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.ids = [c["id"] for c in chunks]
        self.index = collections.defaultdict(list)   # token -> [(doc number, term count)]
        self.length = []
        for n, c in enumerate(chunks):
            name = (c["symbol"] + " ") * NAME_WEIGHT + os.path.basename(c["file"]) + " "
            counts = collections.Counter(tokenize(name + c["text"][:3000]))
            self.length.append(sum(counts.values()))
            for token, count in counts.items():
                self.index[token].append((n, count))
        self.avg = sum(self.length) / max(1, len(self.length))
        self.n_docs = len(chunks)

    def search(self, query, limit):
        scores = collections.defaultdict(float)
        for token in set(tokenize(query)):
            postings = self.index.get(token)
            if not postings:
                continue
            idf = math.log(1 + (self.n_docs - len(postings) + 0.5) / (len(postings) + 0.5))
            for n, tf in postings:
                norm = tf + self.k1 * (1 - self.b + self.b * self.length[n] / self.avg)
                scores[n] += idf * tf * (self.k1 + 1) / norm
        ranked = sorted(scores, key=scores.get, reverse=True)[:limit]
        return [self.ids[n] for n in ranked]


def load_keyword_search():
    global _bm25
    if _bm25 is None:
        with open(CHUNKS_FILE, encoding="utf-8") as f:
            chunks = [json.loads(line) for line in f]
        _bm25 = BM25(chunks)
        _bm25.by_id = {c["id"]: c for c in chunks}
    return _bm25


def strip_part(symbol):
    return re.sub(r"\s*\(part \d+/\d+\)$", "", symbol)


def dense_search(question, limit):
    collection = chromadb.PersistentClient(path=DB_PATH).get_collection(COLLECTION)
    vector = embed(["search_query: " + question])[0]
    result = collection.query(query_embeddings=[vector], n_results=limit)
    return [
        {"id": i, "text": doc, "meta": meta, "distance": dist}
        for i, doc, meta, dist in zip(result["ids"][0], result["documents"][0],
                                      result["metadatas"][0], result["distances"][0])
    ]


def retrieve(question, k, mode=None):
    """mode: 'dense' (default), 'keyword' or 'hybrid'. Env var AMREX_RETRIEVER also works."""
    mode = (mode or os.environ.get("AMREX_RETRIEVER", "dense")).lower()
    limit = max(k * 6, CANDIDATES)

    if mode == "dense":
        candidates = dense_search(question, limit)
    else:
        bm25 = load_keyword_search()
        keyword_ids = bm25.search(question, limit)
        dense = dense_search(question, limit) if mode == "hybrid" else []
        scores, info = collections.defaultdict(float), {}
        for rank, hit in enumerate(dense, start=1):
            scores[hit["id"]] += 1.0 / (RRF_K + rank)
            info[hit["id"]] = hit
        for rank, cid in enumerate(keyword_ids, start=1):
            scores[cid] += 1.0 / (RRF_K + rank)
        best = (2.0 if mode == "hybrid" else 1.0) / (RRF_K + 1)
        candidates = []
        for cid in sorted(scores, key=scores.get, reverse=True):
            c = bm25.by_id[cid]
            meta = {key: c[key] for key in ("file", "symbol", "kind", "start_line", "end_line",
                                            "doc_type", "module", "version") if key in c}
            candidates.append({
                "id": cid,
                "text": c["text"],
                "meta": meta,
                # smaller = closer, so the existing printing code keeps working
                "distance": 1.0 - scores[cid] / best,
            })

    hits, seen = [], set()
    for hit in candidates:
        key = (hit["meta"]["file"], strip_part(hit["meta"]["symbol"]))
        if key in seen:
            continue
        seen.add(key)
        hits.append({"text": hit["text"], "meta": hit["meta"], "distance": hit["distance"]})
        if len(hits) == k:
            break
    return hits


def build_user_message(question, hits):
    if not hits:
        return question
    parts = ["REFERENCE SNIPPETS FROM THE AMREX SOURCE AND DOCUMENTATION:"]
    for number, hit in enumerate(hits, start=1):
        m = hit["meta"]
        parts.append(
            "--- [%d] %s lines %s-%s (%s)\n%s"
            % (number, m["file"], m["start_line"], m["end_line"], m["symbol"], hit["text"][:PROMPT_CHARS])
        )
    parts.append("USER REQUEST:\n" + question)
    return "\n\n".join(parts)


def chat(model, user_message):
    try:
        r = requests.post(
            OLLAMA + "/api/chat",
            json={
                "model": model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": user_message},
                ],
                "options": {"temperature": 0.2, "num_ctx": 8192, "num_predict": 1024},
            },
            timeout=600,
        )
    except requests.exceptions.Timeout:
        return "[no answer: the model did not finish within 600 seconds]"
    if r.status_code != 200:
        raise RuntimeError("Ollama said: " + r.text)
    return r.json()["message"]["content"]

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--model", default="qwen2.5-coder:7b")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--no-rag", action="store_true")
    ap.add_argument("--retriever", choices=["dense", "keyword", "hybrid"], default=None,
                    help="search method (default: dense, or the AMREX_RETRIEVER variable)")
    args = ap.parse_args()

    hits = [] if args.no_rag else retrieve(args.question, args.k, args.retriever)
    answer = chat(args.model, build_user_message(args.question, hits))

    print(answer)
    print()
    if hits:
        print("Sources used (smaller distance = closer match):")
        for hit in hits:
            m = hit["meta"]
            print("  %s lines %s-%s | %s | distance %.3f"
                  % (m["file"], m["start_line"], m["end_line"], m["symbol"], hit["distance"]))
    else:
        print("(no retrieval: baseline run)")


if __name__ == "__main__":
    try:
        main()
    except requests.exceptions.ConnectionError:
        print("Cannot reach Ollama at", OLLAMA, "- is it running? Try: ollama list")
        sys.exit(1)