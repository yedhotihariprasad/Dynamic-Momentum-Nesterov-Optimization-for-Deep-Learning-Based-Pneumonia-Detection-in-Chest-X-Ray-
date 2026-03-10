import os
import zipfile
import requests
from tqdm import tqdm

def download_chest_xray_dataset(data_dir='data'):
    """
    Download the Chest X-Ray Pneumonia dataset from Kaggle.
    Note: Requires Kaggle API key setup.
    """

    # Create data directory
    os.makedirs(data_dir, exist_ok=True)

    # Kaggle dataset URL (requires authentication)
    url = "https://www.kaggle.com/api/v1/datasets/download/paultimothymooney/chest-xray-pneumonia"

    print("Downloading Chest X-Ray Pneumonia dataset...")
    print("Note: This requires Kaggle API setup. Alternatively, download manually from:")
    print("https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia")

    # For manual download, provide instructions
    print("\nInstructions:")
    print("1. Go to https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia")
    print("2. Download the dataset (chest-xray-pneumonia.zip)")
    print("3. Extract it to the 'data' directory")
    print("4. The directory structure should be:")
    print("   data/")
    print("     chest_xray/")
    print("       train/")
    print("       test/")
    print("       val/")

    # If you have Kaggle API, uncomment below
    # response = requests.get(url, stream=True)
    # with open(os.path.join(data_dir, 'chest-xray-pneumonia.zip'), 'wb') as f:
    #     for chunk in tqdm(response.iter_content(chunk_size=8192)):
    #         f.write(chunk)

    # # Extract
    # with zipfile.ZipFile(os.path.join(data_dir, 'chest-xray-pneumonia.zip'), 'r') as zip_ref:
    #     zip_ref.extractall(data_dir)

if __name__ == "__main__":
    download_chest_xray_dataset()