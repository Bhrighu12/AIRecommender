"""
Study Material Recommender - Flask app

Improved and robust version of the recommender provided by the user.

Features/ fixes:
- safer dataset handling (don't index characters)
- embeddings caching per sample size
- device-aware saving/loading of tensors to avoid CUDA->CPU issues
- configurable sample size via environment variable
- CORS and small health endpoint
- clear log messages
"""
import os
import logging
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from datasets import load_dataset
from collections import Counter
from math import sqrt
import re
import nltk

# NLTK initialization for tokenizer/stopwords (lazy)
_NLTK_INIT_DONE = False
_STOP_WORDS = set()

def _init_nltk():
    global _NLTK_INIT_DONE, _STOP_WORDS
    if _NLTK_INIT_DONE:
        return
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        from nltk.corpus import stopwords
        _STOP_WORDS = set(stopwords.words('english'))
        _NLTK_INIT_DONE = True
        logger.info('NLTK initialized for tokenization')
    except Exception as e:
        logger.warning(f'NLTK init failed: {e}')
        _NLTK_INIT_DONE = False


def tokenize(text):
    """Tokenize text for BM25: keep words, fractions (3/4), decimals (1.25), and simple alphanum tokens.
    Remove English stopwords. This preserves math tokens like '3/4' and '1.25'."""
    try:
        if not _NLTK_INIT_DONE:
            _init_nltk()
        from nltk.tokenize import word_tokenize
        toks = word_tokenize(str(text))
    except Exception:
        toks = str(text).split()

    out = []
    for t in toks:
        t = t.lower().strip()
        # keep tokens that are alphabetic, numeric, fractions (digits/digits), decimals, or include ^ for exponents
        if re.match(r'^[a-z0-9/\.\^]+$', t):
            if _NLTK_INIT_DONE:
                if t in _STOP_WORDS:
                    continue
            # strip surrounding punctuation except valid characters
            out.append(t)
    return out

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Configuration ---
MODEL_NAME = os.environ.get('RECOMMENDER_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')
DATASET_NAME = os.environ.get('RECOMMENDER_DATASET', 'ms_marco')
DATASET_CONFIG = os.environ.get('RECOMMENDER_DATASET_CONFIG', 'v1.1')
# Allow overriding the number of samples via env var; default to a smaller number to be safer
NUM_SAMPLES = int(os.environ.get('RECOMMENDER_NUM_SAMPLES', '20000'))
EMBEDDINGS_FILE = f'embeddings_{NUM_SAMPLES}.pt'

app = Flask(__name__, template_folder='templates')
CORS(app, resources={r"/*": {"origins": [
    "https://edubridge-frontend-7ddr.onrender.com",
    "http://localhost:3000"
]}})


# Globals
model = None
df = None
embeddings_tensor = None
bm25 = None
tokenized_corpus = None
faiss_index = None


def load_and_embed_data():
    """Load dataset (robust to different field shapes) and create or load embeddings."""
    global model, df, embeddings_tensor
    logger.info(f"Preparing recommender data (embeddings file: {EMBEDDINGS_FILE})")

    # If embeddings already exist, prefer loading embeddings + contexts only (avoid loading model/dataset at startup)
    if os.path.exists(EMBEDDINGS_FILE):
        logger.info(f"Found embeddings file {EMBEDDINGS_FILE}; loading embeddings and contexts only")
        embeddings_tensor = torch.load(EMBEDDINGS_FILE, map_location='cpu')
        contexts_file = f'contexts_{NUM_SAMPLES}.csv'
        if os.path.exists(contexts_file):
            try:
                df = pd.read_csv(contexts_file)
                logger.info(f"Loaded contexts from {contexts_file} (rows={len(df)})")
            except Exception as e:
                logger.warning(f"Failed to load contexts CSV: {e}")
                df = pd.DataFrame({'title': [], 'context': []})
        else:
            # Last resort: load dataset to build df (rare if precompute was used)
            logger.info(f"Contexts CSV not found; loading dataset to build contexts")
            try:
                # use top-level import for load_dataset to avoid local binding issues
                dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, split=f"train[:{NUM_SAMPLES}]")
            except Exception as e:
                logger.error(f"Failed to load dataset: {e}")
                dataset = None
            if dataset is not None:
                # extract passages similar to precompute
                def extract_field(field_name):
                    if field_name not in dataset.column_names:
                        return []
                    field = dataset[field_name]
                    out = []
                    for item in field:
                        if isinstance(item, (list, tuple)) and len(item) > 0:
                            out.append(item[0])
                        elif isinstance(item, dict):
                            val = item.get('text') or item.get('content') or next(iter(item.values()), None)
                            out.append(val if isinstance(val, str) else str(val))
                        else:
                            out.append(item)
                    return out
                queries = extract_field('query')
                passages = []
                if 'passages' in dataset.column_names:
                    for p in dataset['passages']:
                        if isinstance(p, dict):
                            pt = p.get('passage_text')
                            if isinstance(pt, (list, tuple)) and len(pt) > 0:
                                passages.append(pt[0])
                            elif isinstance(pt, str):
                                passages.append(pt)
                            else:
                                passages.append(str(pt))
                        else:
                            passages.append(str(p))
                else:
                    passages = extract_field('passage_text')
                n = min(len(queries), len(passages))
                df = pd.DataFrame({'title': queries[:n], 'context': passages[:n]})
                df.drop_duplicates(subset='context', inplace=True)
                df.reset_index(drop=True, inplace=True)
        logger.info(f"Dataset ready with {len(df):,} unique passages (loaded from cached files)")
        # Build BM25 index for token-overlap hybrid scoring
        try:
            import nltk
            from rank_bm25 import BM25Okapi
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
            from nltk.corpus import stopwords
            from nltk.tokenize import word_tokenize
            stop_words = set(stopwords.words('english'))
            def tokenize(text):
                toks = [t.lower() for t in word_tokenize(str(text)) if t.isalpha()]
                return [t for t in toks if t not in stop_words]
            tokenized_corpus = [tokenize(c) for c in df['context'].astype(str).tolist()]
            bm25 = BM25Okapi(tokenized_corpus)
            logger.info('BM25 index built with NLTK tokenization')
        except Exception as e:
            logger.warning(f'Failed to build BM25 index: {e}')
        return

    # No embeddings file: load model and dataset and compute embeddings
    logger.info(f"Loading Sentence Transformer model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    logger.info("Model loaded.")

    logger.info(f"Loading dataset {DATASET_NAME} (first {NUM_SAMPLES:,} samples)")
    try:
        dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, split=f"train[:{NUM_SAMPLES}]")
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        raise

    # Extract query and passage_text fields robustly
    def extract_field(field_name):
        if field_name not in dataset.column_names:
            return []
        field = dataset[field_name]
        # field is usually a list of strings. If elements are lists/tuples/dicts, handle common shapes.
        out = []
        for item in field:
            if isinstance(item, (list, tuple)) and len(item) > 0:
                out.append(item[0])
            elif isinstance(item, dict):
                # try common keys
                val = item.get('text') or item.get('content') or next(iter(item.values()), None)
                out.append(val if isinstance(val, str) else str(val))
            else:
                out.append(item)
        return out

    queries = extract_field('query')

    # Special-case ms_marco: passages is a dict with lists under keys like 'passage_text'
    passages = []
    if 'passages' in dataset.column_names:
        for p in dataset['passages']:
            if isinstance(p, dict):
                pt = p.get('passage_text')
                if isinstance(pt, (list, tuple)) and len(pt) > 0:
                    passages.append(pt[0])
                elif isinstance(pt, str):
                    passages.append(pt)
                else:
                    passages.append(str(pt))
            else:
                passages.append(str(p))
    else:
        passages = extract_field('passage_text')

    if len(queries) != len(passages):
        logger.warning('Query and passage length mismatch — truncating to shortest length')
        n = min(len(queries), len(passages))
        queries = queries[:n]
        passages = passages[:n]

    df = pd.DataFrame({'title': queries, 'context': passages})
    df.drop_duplicates(subset='context', inplace=True)
    df.reset_index(drop=True, inplace=True)
    logger.info(f"Dataset ready with {len(df):,} unique passages")

    # Build BM25 index from df contexts
    try:
        import nltk
        from rank_bm25 import BM25Okapi
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        from nltk.corpus import stopwords
        from nltk.tokenize import word_tokenize
        stop_words = set(stopwords.words('english'))
        def tokenize(text):
            toks = [t.lower() for t in word_tokenize(str(text)) if t.isalpha()]
            return [t for t in toks if t not in stop_words]
        tokenized_corpus = [tokenize(c) for c in df['context'].astype(str).tolist()]
        bm25 = BM25Okapi(tokenized_corpus)
        logger.info('BM25 index built with NLTK tokenization')
    except Exception as e:
        logger.warning(f'Failed to build BM25 index: {e}')

    # If embeddings for this sample size exist, load them
    if os.path.exists(EMBEDDINGS_FILE):
        logger.info(f"Loading embeddings from {EMBEDDINGS_FILE}")
        # map_location='cpu' to avoid CUDA device issues
        embeddings_tensor = torch.load(EMBEDDINGS_FILE, map_location='cpu')
        logger.info("Embeddings loaded from disk.")
        # build FAISS index for dense retrieval if possible
        try:
            import faiss
            emb = embeddings_tensor.numpy()
            faiss.normalize_L2(emb)
            d = emb.shape[1]
            index = faiss.IndexFlatIP(d)
            index.add(emb)
            faiss_index = index
            logger.info('FAISS index built for dense retrieval')
        except Exception as e:
            logger.warning(f'Failed to build FAISS index: {e}')
        # If we have a saved contexts CSV, load it to align df with embeddings
        contexts_file = f'contexts_{NUM_SAMPLES}.csv'
        if os.path.exists(contexts_file):
            try:
                df = pd.read_csv(contexts_file)
                logger.info(f"Loaded contexts from {contexts_file} (rows={len(df)})")
            except Exception as e:
                logger.warning(f"Failed to load contexts CSV: {e}")
    else:
        logger.info("Computing embeddings (this may take a while)...")
        embeddings_tensor = model.encode(
            df['context'].tolist(),
            convert_to_tensor=True,
            show_progress_bar=True,
            batch_size=64
        )
        # Ensure tensor is on CPU when saved
        try:
            torch.save(embeddings_tensor.cpu(), EMBEDDINGS_FILE)
            logger.info(f"Embeddings saved to {EMBEDDINGS_FILE}")
        except Exception as e:
            logger.warning(f"Failed to save embeddings to disk: {e}")
        # Try to build FAISS index from freshly computed embeddings
        try:
            import faiss
            emb = embeddings_tensor.cpu().numpy()
            faiss.normalize_L2(emb)
            d = emb.shape[1]
            index = faiss.IndexFlatIP(d)
            index.add(emb)
            faiss_index = index
            logger.info('FAISS index built for dense retrieval')
        except Exception as e:
            logger.warning(f'Failed to build FAISS index after computing embeddings: {e}')


def recommend_materials(query: str, top_k: int = 5):
    """Return top_k most semantically-similar passages for a query."""
    global model, df, embeddings_tensor
    global bm25, tokenized_corpus
    if embeddings_tensor is None or df is None:
        raise RuntimeError('Embeddings and contexts are not loaded')

    logger.info(f"Searching for query: {query}")

    # Lazy-load model if needed for encoding the query
    if model is None:
        try:
            from sentence_transformers import SentenceTransformer
            logger.info('Lazy-loading sentence transformer model...')
            model = SentenceTransformer(MODEL_NAME)
            logger.info('Model loaded (lazy).')
        except Exception as e:
            logger.warning(f'Failed to load model for semantic encoding: {e}. Falling back to simple keyword scoring.')

    # If model is available, compute embedding and use FAISS for fast candidate retrieval
    candidate_indices = None
    cosine_scores = None
    if model is not None:
        query_embedding = model.encode(query, convert_to_tensor=True)
        if query_embedding.dim() == 2 and query_embedding.size(0) == 1:
            query_embedding = query_embedding.squeeze(0)
        # Use FAISS to get top candidate indices if available
        if faiss_index is not None:
            try:
                import faiss
                qv = query_embedding.cpu().numpy().astype('float32')
                faiss.normalize_L2(qv)
                D, I = faiss_index.search(qv.reshape(1, -1), min(len(df), max(100, top_k*10)))
                candidate_indices = [int(i) for i in I[0] if i != -1]
            except Exception as e:
                logger.warning(f'FAISS search failed: {e}')
        # compute dense scores only for candidates if faiss provided them, else for all
        if candidate_indices is not None and len(candidate_indices) > 0:
            emb_candidates = embeddings_tensor[candidate_indices]
            q_emb = query_embedding.unsqueeze(0)
            cosine_scores_full = torch.nn.functional.cosine_similarity(q_emb, emb_candidates, dim=1)
            # Map back to full-length tensor for compatibility with downstream code
            cosine_scores = torch.zeros(len(df), dtype=torch.float32)
            for idx, score in zip(candidate_indices, cosine_scores_full):
                cosine_scores[idx] = float(score.item())
        else:
            cosine_scores = torch.nn.functional.cosine_similarity(query_embedding.unsqueeze(0), embeddings_tensor, dim=1)
    else:
        # Fallback: simple token overlap scoring (fast, not semantic)
        q_tokens = set(str(query).lower().split())
        scores = []
        for c in df['context'].astype(str):
            c_tokens = set(c.lower().split())
            scores.append(len(q_tokens & c_tokens))
        cosine_scores = torch.tensor(scores, dtype=torch.float32)

    # BM25 scoring (if available) - normalized and combined with cosine
    bm25_scores = None
    if bm25 is not None:
        try:
            # tokenize query using same tokenizer
            try:
                q_tok = tokenize(query)
            except Exception:
                q_tok = str(query).lower().split()
            # If faiss gave candidate indices, compute BM25 only for those, else for all
            if candidate_indices is not None and len(candidate_indices) > 0:
                raw_bm25_full = [0.0] * len(df)
                bm25_scores_candidates = bm25.get_scores(q_tok)
                for i, val in enumerate(bm25_scores_candidates):
                    raw_bm25_full[i] = val
                raw_bm25 = raw_bm25_full
            else:
                raw_bm25 = bm25.get_scores(q_tok)
            bm25_scores = torch.tensor(raw_bm25, dtype=torch.float32)
            # Normalize both scores to [0,1]
            def normalize(t):
                if t.numel() == 0:
                    return t
                mi = float(t.min().item())
                ma = float(t.max().item())
                if ma - mi <= 1e-6:
                    return t - mi
                return (t - mi) / (ma - mi)
            cos_n = normalize(cosine_scores)
            bm25_n = normalize(bm25_scores)
            # Blend: weight_dense governs influence of semantic (dense) vs BM25 (sparse)
            weight_dense = float(os.environ.get('RECOMMENDER_WEIGHT_DENSE', '0.7'))
            combined = weight_dense * cos_n + (1.0 - weight_dense) * bm25_n
        except Exception as e:
            logger.warning(f'BM25 scoring failed: {e}')
            combined = cosine_scores
    else:
        combined = cosine_scores

    topk = min(top_k, len(df))
    values, indices = torch.topk(combined, k=topk)

    recommendations = []
    for score, idx in zip(values, indices):
        i = int(idx.item())
        recommendations.append({
            'question': df['title'].iloc[i],
            'context': df['context'].iloc[i],
            'score': float(score.item())
        })
    return recommendations


# Load on startup
logger.info('Initializing recommender service...')
load_and_embed_data()


@app.route('/')
def home():
    return jsonify({'status': 'recommender online'})


@app.route('/health')
def health():
    return jsonify({'status': 'ok'})


@app.route('/recommend', methods=['POST'])
def recommend():
    payload = request.get_json(force=True, silent=True)
    if not payload or 'query' not in payload:
        return jsonify({'error': 'Query parameter is required (json with key "query")'}), 400

    query = payload['query']
    top_k = int(payload.get('top_k', 5))
    try:
        recs = recommend_materials(query, top_k=top_k)
    except Exception as e:
        logger.exception('Recommendation failed')
        return jsonify({'error': str(e)}), 500

    return jsonify(recs)


if __name__ == '__main__':
    # When running directly, enable debug and use host 0.0.0.0 for local testing
    # disable the auto reloader to keep process stable in this environment
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)), debug=False, use_reloader=False)
