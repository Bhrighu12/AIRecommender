import requests, json
r = requests.post('http://localhost:5000/recommend', json={'query':'What is photosynthesis?','top_k':3}, timeout=30)
print('Status', r.status_code)
print(json.dumps(r.json(), indent=2, ensure_ascii=False))
