import requests
import json

URL = 'http://localhost:5000/recommend'
PAYLOAD = {'query': 'What is photosynthesis?', 'top_k': 5}

try:
    r = requests.post(URL, json=PAYLOAD, timeout=30)
    print('Status:', r.status_code)
    try:
        print(json.dumps(r.json(), indent=2, ensure_ascii=False))
    except Exception as e:
        print('Failed to parse JSON:', e)
        print(r.text)
except Exception as e:
    print('Request failed:', e)
