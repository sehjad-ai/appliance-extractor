import requests
import time

test_files = [
    "dataset/raw_images/282afbf9-9e85-4499-b3b1-ba0d17ef8bef.jpg",
    "dataset/raw_images/51831cd6-2785-42ec-927a-64800ead70b4.jpg",
    "dataset/raw_images/b4bc7963-aeab-492b-ae2a-ec59b3ba07ab.jpg",
    "dataset/raw_images/16051781-ef42-4d07-8f83-c219607016dc.jpg",
]

print("=== Benchmarking http://127.0.0.1:8000/extract ===")
for p in test_files:
    fname = p.split("/")[-1]
    with open(p, "rb") as f:
        t0 = time.time()
        res = requests.post("http://127.0.0.1:8000/extract", files={"file": f})
        roundtrip = time.time() - t0
        data = res.json()
        print(f"[{fname[:18]}] Roundtrip: {roundtrip:.2f}s | Server elapsed: {data.get('elapsed_ms')}ms")
        print(f"   Status: {data.get('status')} | Model: {data.get('model')} | Serial: {data.get('serial')}")
