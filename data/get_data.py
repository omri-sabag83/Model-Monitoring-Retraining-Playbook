"""Download the UCI Bike Sharing dataset (Fanaee-T, 2013, CC BY 4.0) into data/raw/.

Source: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
Citation: Fanaee-T, H. (2013). Bike Sharing. UCI Machine Learning Repository.
https://doi.org/10.24432/C5W894
"""
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
SHA256 = "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f"
RAW = Path(__file__).resolve().parent / "raw"


def main():
    RAW.mkdir(exist_ok=True)
    data = urllib.request.urlopen(URL, timeout=60).read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        hour = z.read("hour.csv")
        readme = z.read("Readme.txt")
    digest = hashlib.sha256(hour).hexdigest()
    if digest != SHA256:
        raise ValueError(f"hour.csv checksum mismatch: {digest}")
    (RAW / "hour.csv").write_bytes(hour)
    (RAW / "Readme.txt").write_bytes(readme)
    print(f"Saved hour.csv ({len(hour):,} bytes, checksum OK) to {RAW}")


if __name__ == "__main__":
    main()
