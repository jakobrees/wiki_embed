#!/bin/bash

TOKEN_FILE="../wikipedia_tokens.wikitok"
OUT_FOLDER="../wikipedia_embeddings"


python embed_wikipedia.py ${TOKEN_FILE} -o ${OUT_FOLDER} \
    --batch-size 128 \
    --shard-size 5000 \
    --device mps \
    --resume


# Create venv using pip install torch --index-url https://download.pytorch.org/whl/cu128