import json
import requests
import time
import os

def download_with_retries(url, headers, max_retries=5):
    """
    Attempts to download a URL, catching network errors and server-side
    timeouts (502, 503, 504) and applying an exponential backoff.
    """
    for attempt in range(max_retries):
        try:
            # Increased timeout to 30s for large JSON serializations
            response = requests.get(url, headers=headers, timeout=30)
            
            if response.status_code == 200:
                return response
            
            # If the server is overloaded (5xx) or rate-limiting (429), back off and retry
            elif response.status_code in [429, 500, 502, 503, 504]:
                wait_time = 2 ** attempt  # 1s, 2s, 4s, 8s, 16s
                print(f"      -> {response.status_code} Gateway Error. Retrying in {wait_time}s...")
                time.sleep(wait_time)
                
            else:
                # For 404 (Not Found) or 403 (Forbidden), fail immediately
                return response
                
        except requests.exceptions.RequestException as e:
            wait_time = 2 ** attempt
            print(f"      -> Network/Timeout Error ({e}). Retrying in {wait_time}s...")
            time.sleep(wait_time)
            
    # Return None if all retries are exhausted
    return None

def download_encode_experiments(search_json_path, output_directory="."):
    """
    Parses an ENCODE search result JSON, extracts experiment accessions,
    and downloads their full JSON representations resiliently.
    """
    os.makedirs(output_directory, exist_ok=True)
    
    print(f"Loading search results from {search_json_path}...")
    with open(search_json_path, 'r') as f:
        search_data = json.load(f)
        
    experiments = search_data.get('@graph', [])
    if not experiments:
        print("No experiments found in the '@graph' array.")
        return

    print(f"Found {len(experiments)} experiments. Starting resilient download...\n")

    # Standard browser User-Agent
    headers = {
        "Accept": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }

    success_count = 0
    
    for i, exp in enumerate(experiments):
        accession = exp.get('accession')
        if not accession:
            continue
            
        file_name = f"{accession}.json"
        file_path = os.path.join(output_directory, file_name)
        
        # Skip existing files to easily resume broken downloads
        if os.path.exists(file_path):
            print(f"[{i+1}/{len(experiments)}] {file_name} already exists. Skipping.")
            continue
            
        url = f"https://www.encodeproject.org/experiments/{accession}/?format=json"
        print(f"[{i+1}/{len(experiments)}] Downloading {accession}...")
        
        # Call the resilient downloader
        response = download_with_retries(url, headers)
        
        if response and response.status_code == 200:
            with open(file_path, 'w') as out_f:
                json.dump(response.json(), out_f, indent=2)
            success_count += 1
        else:
            final_status = response.status_code if response else "Max Retries Exceeded"
            print(f"  -> Error {final_status}: Failed to download {accession} after multiple attempts.")
            
        # Standard rate-limit pacing between successful requests
        time.sleep(0.5) 
        
    print(f"\nDone! Successfully downloaded {success_count} JSON files to '{output_directory}'.")

# ==========================================
# Execution Block
# ==========================================
if __name__ == "__main__":
    input_search_file = 'U54HG007005.json'
    output_folder = './encode_jsons' 
    
    download_encode_experiments(input_search_file, output_folder)
