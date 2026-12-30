"""
One-Click Launch Script for Mood-Based Music Recommender
Starts the FastAPI backend and launches the browser dashboard.
"""

import os
import sys
import webbrowser
import time
import subprocess

def main():
    print("=" * 65)
    print("  MOOD-BASED MUSIC RECOMMENDER (KNN & GENERATIVE AI)")
    print("  Dual-Engine Affective Audio Intelligence System")
    print("=" * 65)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_file = os.path.join(base_dir, "data", "music_dataset.json")

    # 1. Ensure Dataset Exists
    if not os.path.exists(dataset_file):
        print("\n[*] Initializing music dataset with 100+ tracks...")
        from backend.dataset import save_dataset
        save_dataset()

    # 2. Check Dependencies
    try:
        import uvicorn
        import fastapi
        import sklearn
        import numpy
    except ImportError as e:
        print(f"\n[!] Missing dependency: {e.name}. Installing requirements...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "backend/requirements.txt"])

    port = 8000
    url = f"http://127.0.0.1:{port}"
    print(f"\n[+] Launching server on {url}...")
    print("[+] Opening web browser dashboard...")

    # Open browser after slight delay
    def open_browser():
        time.sleep(1.2)
        webbrowser.open(url)

    import threading
    threading.Thread(target=open_browser, daemon=True).start()

    # Run Uvicorn server
    import uvicorn
    uvicorn.run("backend.app:app", host="127.0.0.1", port=port, reload=False)

if __name__ == "__main__":
    main()
