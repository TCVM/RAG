from datasets import load_dataset
import os
from urllib.parse import unquote

dataset = load_dataset("bilgeyucel/seven-wonders", split="train")
os.makedirs("documents", exist_ok=True)
for i, doc in enumerate(dataset):
    url = doc["meta"]["url"]
    title = unquote(url.split("/wiki/")[-1].replace("_", " "))
    filename = f'documents/{title.replace(" ", "_")}.txt'
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f'Title: {title}\n\n{doc["content"]}')
    print(f"Creado: {filename}")
print(f"Total documentos: {len(dataset)}")
