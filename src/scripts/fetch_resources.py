from pathlib import Path
import gdown

def fetch():
    folder_url = "https://drive.google.com/drive/folders/1lmbhiZPli7pGrCBDna_hqy7yDURl6vdQ?usp=drive_link"
    
    script_dir = Path(__file__).resolve().parent
    resources_dir = script_dir.parent.parent / "resources"
    
    resources_dir.mkdir(parents=True, exist_ok=True)

    gdown.download_folder(
        url=folder_url, 
        output=str(resources_dir), 
        quiet=False, 
        use_cookies=False
    )

if __name__ == "__main__":
    fetch()