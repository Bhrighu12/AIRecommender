"""
Precompute embeddings script
This script downloads the model and dataset and saves embeddings to the embeddings_{NUM_SAMPLES}.pt file.
Run with:
python precompute.py
or set RECOMMENDER_NUM_SAMPLES env var to change dataset size.
"""
import os
import logging
from sentence_transformers import SentenceTransformer
from datasets import load_dataset
import torch
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_NAME = os.environ.get('RECOMMENDER_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')
DATASET_NAME = os.environ.get('RECOMMENDER_DATASET', 'ms_marco')
DATASET_CONFIG = os.environ.get('RECOMMENDER_DATASET_CONFIG', 'v1.1')
NUM_SAMPLES = int(os.environ.get('RECOMMENDER_NUM_SAMPLES', '20000'))
EMBEDDINGS_FILE = f'embeddings_{NUM_SAMPLES}.pt'


def main():
    logger.info(f"Loading model {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    logger.info(f"Loading dataset {DATASET_NAME} ({NUM_SAMPLES} samples)")
    ds = load_dataset(DATASET_NAME, DATASET_CONFIG, split=f"train[:{NUM_SAMPLES}]")

    # Robust extraction (same logic as recommender app)
    def extract_field(dataset, field_name):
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

    queries = extract_field(ds, 'query')

    # Special-case ms_marco: passages is a dict with lists under keys like 'passage_text'
    passages = []
    if 'passages' in ds.column_names:
        # each item in ds['passages'] is a dict containing lists
        for p in ds['passages']:
            if isinstance(p, dict):
                pt = p.get('passage_text')
                if isinstance(pt, (list, tuple)) and len(pt) > 0:
                    passages.append(pt[0])
                elif isinstance(pt, str):
                    passages.append(pt)
                else:
                    # fallback to stringify
                    passages.append(str(pt))
            else:
                passages.append(str(p))
    else:
        passages = extract_field(ds, 'passage_text')

    if len(queries) != len(passages):
        logger.warning('Query and passage length mismatch — truncating to shortest length')
        n = min(len(queries), len(passages))
        queries = queries[:n]
        passages = passages[:n]

    df = pd.DataFrame({'title': queries, 'context': passages})
    df.drop_duplicates(subset='context', inplace=True)
    df.reset_index(drop=True, inplace=True)

    logger.info(f"Computing embeddings for {len(df)} passages")
    embeddings = model.encode(df['context'].tolist(), convert_to_tensor=True, show_progress_bar=True, batch_size=64)
    torch.save(embeddings.cpu(), EMBEDDINGS_FILE)
    # Also save the contexts so the app can load the same mapping
    contexts_file = f'contexts_{NUM_SAMPLES}.csv'
    try:
        df.to_csv(contexts_file, index=False)
        logger.info(f"Saved contexts to {contexts_file}")
    except Exception as e:
        logger.warning(f"Failed to save contexts file: {e}")

    logger.info(f"Saved embeddings to {EMBEDDINGS_FILE}")


if __name__ == '__main__':
    main()
