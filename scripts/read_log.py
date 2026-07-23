import json

with open('data/eval_sets/feedback_log.jsonl') as f:
    lines = [json.loads(l) for l in f]

for r in lines[-8:]:
    print('=' * 80)
    print('QUERY:', r['query'])
    print('OVERALL FAITHFULNESS:', r['faithfulness_score'], '| supported:', r['is_supported'])
    print('ANSWER:', r['answer'][:200])
    print('--- CLAIMS ---')
    claims = r.get('claims') or []
    scores = r.get('per_claim_scores') or []
    for claim, score in zip(claims, scores):
        print(f'  [{score:.3f}] {claim}')