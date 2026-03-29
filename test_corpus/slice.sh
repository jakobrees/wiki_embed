# Step 1: slice wikitok
python slice_wikitok.py wikipedia_tokens.wikitok -n 1000 -o test_corpus.wikitok --random --seed 42

# Step 2: slice wikibin using page_ids read directly from the wikitok
python slice_wikibin.py wikipedia_content.wikibin test_corpus.wikitok -o test_corpus.wikibin

# Step 3: embed (vary to appropriate device)
python embedding/embed_wikipedia_v2.py test_corpus.wikitok -o test_embeddings --device mps --max-tokens 2048