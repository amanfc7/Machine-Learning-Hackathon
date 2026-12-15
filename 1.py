
import requests

url = "https://zenodo.org/api/records/24786597/files/data.zip/content"

response = requests.get(
    url,
    headers={
        "Range": "bytes=0-1023",
        "Accept-Encoding": "identity"
    },
    stream=True,
    timeout=30
)

print("HTTP status:", response.status_code)
print("Content-Range:", response.headers.get("Content-Range"))
print("Content-Length:", response.headers.get("Content-Length"))
print("Accept-Ranges:", response.headers.get("Accept-Ranges"))

response.close()
