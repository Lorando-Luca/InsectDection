import os
import requests
from tqdm import tqdm

article_id = "31645966"
url = f"https://api.figshare.com/v2/articles/{article_id}"

print("Fetching dataset metadata...")
response = requests.get(url)
data = response.json()

print(f"Dataset Title: {data.get('title')}")
files = data.get("files", [])
print(f"Found {len(files)} files. Starting download...\n")

# Create a folder for the files
os.makedirs("figshare_dataset", exist_ok=True)

for i, file_info in enumerate(files, 1):
    file_name = file_info["name"]
    download_url = file_info["download_url"]
    file_path = os.path.join("figshare_dataset", file_name)
    
    # Stream the file down to disk with progress tracking
    with requests.get(download_url, stream=True) as r:
        r.raise_for_status()
        total_size = int(r.headers.get('content-length', 0))
        
        # Configure tqdm progress bar
        print(f"[{i}/{len(files)}] Downloading {file_name}")
        with open(file_path, "wb") as f, tqdm(
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
            leave=True
        ) as bar:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))

print("\nAll files downloaded successfully into the 'figshare_dataset' folder!")