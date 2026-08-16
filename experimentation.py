import requests
from bs4 import BeautifulSoup

URL = "https://numpy.org/doc/stable/"

headers = {
    "User-Agent": "ResearchLens/1.0"
}

response = requests.get(
    URL,
    headers=headers,
    timeout=30
)

response.raise_for_status()

soup = BeautifulSoup(
    response.text,
    "html.parser"
)

# Get the main documentation content
main = soup.find("main")

if main is None:
    raise RuntimeError("Could not find <main> element")

# Remove unnecessary elements
for element in main(["script", "style"]):
    element.decompose()

# Extract readable text
content = main.get_text(
    separator="\n",
    strip=True
)

print("=" * 100)
print("SOURCE")
print("=" * 100)
print(URL)

print("\n" + "=" * 100)
print("TITLE")
print("=" * 100)
print(soup.title.get_text(strip=True))

print("\n" + "=" * 100)
print("CONTENT")
print("=" * 100)
print(content)