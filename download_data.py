"""Fetch the online shoppers dataset from the UCI Machine Learning Repository.

The CSV is already committed to this repository, so this script is only needed
if you want a fresh copy.

    python download_data.py
"""

import io
import os
import sys
import urllib.request
import zipfile

UCI_ZIP = (
    "https://archive.ics.uci.edu/static/public/468/"
    "online+shoppers+purchasing+intention+dataset.zip"
)
HERE = os.path.dirname(os.path.abspath(__file__))
target = os.path.join(HERE, "online_shoppers_intention.csv")

print("Downloading the UCI online shoppers dataset ...")
try:
    with urllib.request.urlopen(UCI_ZIP, timeout=120) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        with archive.open("online_shoppers_intention.csv") as source:
            with open(target, "wb") as out:
                out.write(source.read())
    print(f"  saved {target}")
except Exception as error:  # noqa: BLE001 - report and continue
    print(f"  could not download the file: {error}", file=sys.stderr)
