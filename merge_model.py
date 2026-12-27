import hashlib
import os

MODEL_PATH = "plant_classifier.keras"
PARTS = [
    "plant_classifier.keras.part1",
    "plant_classifier.keras.part2",
]
EXPECTED_SHA256 = "f9234f2324d4e387d632fd6cf6c69125244eaf92a04aec45f8e2aafdcd9e7b78"


def merge_model():
    missing = [part for part in PARTS if not os.path.exists(part)]
    if missing:
        raise FileNotFoundError(f"Missing model part(s): {', '.join(missing)}")

    hasher = hashlib.sha256()
    with open(MODEL_PATH, "wb") as out:
        for part in PARTS:
            with open(part, "rb") as src:
                while chunk := src.read(1024 * 1024):
                    out.write(chunk)
                    hasher.update(chunk)

    actual_sha256 = hasher.hexdigest()
    if actual_sha256 != EXPECTED_SHA256:
        raise ValueError(
            f"SHA-256 mismatch after merging!\n"
            f"Expected: {EXPECTED_SHA256}\n"
            f"Actual:   {actual_sha256}"
        )

    size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
    print(f"Successfully merged {MODEL_PATH} ({size_mb:.2f} MiB)")
    print(f"SHA-256 verified: {actual_sha256}")


if __name__ == "__main__":
    merge_model()
