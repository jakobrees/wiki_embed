#!/bin/bash

WIKI_CONTENT_FILE="../wikipedia_content.wikibin"
OUT_FILE="../wikipedia_tokens.wikitok"

python tokenize_wikipedia.py ${WIKI_CONTENT_FILE} -o ${OUT_FILE} \
    --min-tokens 4000 --max-tokens 8000 --target-tokens 8000 --batch-size 3750 --workers 8