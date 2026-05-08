import requests
import json

response = requests.get("http://localhost:11434/api/tags")
print(json.dumps(response.json(), indent=2))
