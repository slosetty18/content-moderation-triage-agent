#!/bin/bash
mkdir -p data/raw
curl -L -o data/raw/samples-1680.jsonl.gz \
  https://github.com/openai/moderation-api-release/raw/main/data/samples-1680.jsonl.gz
gunzip -kf data/raw/samples-1680.jsonl.gz
echo "Downloaded: $(wc -l < data/raw/samples-1680.jsonl) rows"
