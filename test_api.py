import json

import requests

print("Testing API endpoints...\n")

# Test health
print("1. Health check:")
response = requests.get("http://localhost:8000/api/health")
print(f"   Status: {response.status_code}")
print(f"   Response: {response.json()}\n")

# Test patients
print("2. List patients:")
response = requests.get("http://localhost:8000/api/patients")
print(f"   Status: {response.status_code}")
print(f"   Response: {response.json()}\n")

# Test assessment
print("3. Assess patient PT-101:")
try:
    response = requests.post("http://localhost:8000/api/assess/PT-101")
    print(f"   Status: {response.status_code}")
    if response.status_code == 200:
        print(f"   Response: {json.dumps(response.json(), indent=2)}")
    else:
        print(f"   Error: {response.text}")
except Exception as e:
    print(f"   Exception: {e}")

print("\n4. Chat query:")
try:
    response = requests.post(
        "http://localhost:8000/api/chat",
        json={
            "session_id": "test",
            "message": "What are lung cancer symptoms?",
            "top_k": 5,
        },
    )
    print(f"   Status: {response.status_code}")
    if response.status_code == 200:
        print(f"   Response: {json.dumps(response.json(), indent=2)}")
    else:
        print(f"   Error: {response.text}")
except Exception as e:
    print(f"   Exception: {e}")
