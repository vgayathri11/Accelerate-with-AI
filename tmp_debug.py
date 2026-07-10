import os
import requests
from dotenv import load_dotenv

load_dotenv()
key = os.getenv('GITHUB_API_KEY', '').strip()
url = os.getenv('GITHUB_API_URL', 'https://models.inference.ai.azure.com/chat/completions').strip()
model = os.getenv('LLM_MODEL', 'gpt-4o-mini').strip()
payload = {
    'model': model,
    'messages': [{'role': 'user', 'content': 'hi'}],
    'max_tokens': 5,
}
headers = {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'}
resp = requests.post(url, headers=headers, json=payload, timeout=30)
print('STATUS', resp.status_code)
print(resp.text)
