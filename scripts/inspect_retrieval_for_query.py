import json

with open('data/eval_sets/feedback_log.jsonl') as f:
    lines = [json.loads(l) for l in f]

for r in lines[-8:]:
    if 'long-term memory' in r['query'].lower() or 'short-term' in r['query'].lower():
        print('=' * 80)
        print('QUERY:', r['query'])
        print('RETRIEVED CHUNK IDS:', r['retrieved_chunk_ids'])