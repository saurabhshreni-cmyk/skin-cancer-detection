"""Check the ISIC 2020 photos for damage and for duplicates that ISIC does not list.

    python audit_images.py --scan     read every photo once (about 6 minutes)
    python audit_images.py --match    search for duplicates and check the likely ones

The external drive is only ever read. Results go to outputs/reports/image_audit on this PC.
No model is trained or scored here, and the patient split is not changed.

How duplicates are found:
  1. Files with the same fingerprint (SHA-256) are exact copies.
  2. Every photo is described by its most distinctive points (SIFT), such as hairs, dots and
     vessels. Photos that share several points become candidates, even if one was cropped,
     turned or recoloured.
  3. Each candidate pair is lined up at a larger size. It counts as a match only if many points
     agree on one position. Different lesions can look alike, but their hairs and dots do not
     line up. The printed ruler does, so some of the points must also be away from the edges,
     where the ruler usually is.
  4. The script only suggests matches. Look at the photos before trusting one.
"""
import argparse
import hashlib
import io
import logging
import os
import zipfile
from itertools import combinations
from multiprocessing import Pool
from typing import Dict, List, NamedTuple, Optional, Set, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image

import config
from dataset import load_isic2020_table
from utils import ensure_dir, refuse_to_overwrite, setup_logging

LOGGER = logging.getLogger(__name__)

AUDIT_DIR = os.path.join(config.REPORT_DIR, "image_audit")
DUPLICATES_CSV = os.path.join(
    config.PROJECT_ROOT, "data", "isic2020", "ISIC_2020_Training_Duplicates.csv"
)
SIDE = 640  # longest side used for matching
POINTS = 64  # distinctive points kept per photo for the search
MIN_SHARED_POINTS = 3  # shared points needed to become a candidate
MIN_SIMILARITY = 0.85  # how alike two points must be to count as shared
MIN_ALIGNED_POINTS = 25  # points that must agree on one position to be the same skin
EDGE = 0.2  # share of each side treated as the edge, where the printed ruler usually is
MIN_CENTRE_POINTS = 8  # agreeing points needed away from the edges
REVIEW_POINTS = 15  # this many points, or enough in the centre: look at the pair by eye
SAME_PHOTO_LIKENESS = 0.995  # above this, the lined-up photos are practically identical
WORKERS = 8
BLOCK = 4096 * POINTS  # library points compared at a time, to fit in GPU memory

_originals: Optional[zipfile.ZipFile] = None


# ---------- Step 1: read every photo ----------
def open_originals() -> None:
    """Each worker opens the zip once, read-only."""
    global _originals
    cv2.setNumThreads(1)
    _originals = zipfile.ZipFile(config.ISIC2020_ORIGINALS_ZIP, mode="r")


def read_original(image_id: str) -> bytes:
    return _originals.read(f"jpeg/train/{image_id}.jpg")  # also checks the zip's checksum


def decode(data: bytes) -> np.ndarray:
    """Return a grey photo with its longest side at SIDE. Cut-off files raise an error."""
    image = Image.open(io.BytesIO(data))
    image.draft("RGB", (SIDE, SIDE))  # faster: shrinks while reading
    grey = np.asarray(image.convert("L"))
    scale = SIDE / max(grey.shape)
    size = (round(grey.shape[1] * scale), round(grey.shape[0] * scale))
    return cv2.resize(grey, size, interpolation=cv2.INTER_AREA)


def check_file(data: bytes) -> str:
    """Return '' if the photo is fine, otherwise what is wrong."""
    try:
        grey = decode(data)
    except Exception as error:  # any failure to read a photo is a finding, so record it
        return f"unreadable: {error}"
    if grey.std() < 2:
        return "blank"
    return ""


def centre_crop(grey: np.ndarray) -> np.ndarray:
    side = min(grey.shape)
    top, left = (grey.shape[0] - side) // 2, (grey.shape[1] - side) // 2
    return grey[top : top + side, left : left + side]


def likeness(a: np.ndarray, b: np.ndarray) -> float:
    """Correlation of two pictures: 1 is the same, 0 is unrelated. Ignores brightness."""
    a, b = a.astype(float).ravel(), b.astype(float).ravel()
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def find_points(grey: np.ndarray, count: int) -> Tuple[np.ndarray, np.ndarray]:
    """Positions and descriptions of the strongest distinctive points."""
    points, described = cv2.SIFT_create(count, contrastThreshold=0.01).detectAndCompute(grey, None)
    if described is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8)
    strongest = np.argsort([-p.response for p in points])[:count]
    places = np.float32([points[i].pt for i in strongest])
    return places, described[strongest].astype(np.uint8)


def scan_one(image_id: str) -> Tuple[Dict, np.ndarray, np.ndarray]:
    """Check both copies of one photo, and describe its points as it is and mirrored."""
    row = {"isic_id": image_id}
    normal, mirrored = (np.zeros((POINTS, 128), np.uint8) for _ in range(2))
    with open(os.path.join(config.ISIC2020_IMG_DIR, f"{image_id}.jpg"), "rb") as f:
        small = f.read()
    try:
        original = read_original(image_id)
    except Exception as error:  # failed checksum: record it and carry on
        return {**row, "original_problem": f"unreadable: {error}"}, normal, mirrored

    row = {
        **row,
        "small_problem": check_file(small),
        "original_problem": check_file(original),
        "small_sha256": hashlib.sha256(small).hexdigest(),
        "original_sha256": hashlib.sha256(original).hexdigest(),
    }
    if row["original_problem"]:
        return row, normal, mirrored
    row["width"], row["height"] = Image.open(io.BytesIO(original)).size
    grey = decode(original)
    shrink = lambda picture: cv2.resize(picture, (56, 56), interpolation=cv2.INTER_AREA)
    if not row["small_problem"]:
        row["small_matches_centre"] = likeness(shrink(decode(small)), shrink(centre_crop(grey)))
    for table, picture in ((normal, grey), (mirrored, np.ascontiguousarray(grey[:, ::-1]))):
        described = find_points(picture, POINTS)[1]
        table[: len(described)] = described
    return row, normal, mirrored


def check_names(image_ids: List[str]) -> None:
    """Stop unless the metadata, both sets of photos and the split name the same images."""
    with zipfile.ZipFile(config.ISIC2020_ORIGINALS_ZIP) as originals:
        in_zip = [n for n in originals.namelist() if n.startswith("jpeg/train/") and n.endswith(".jpg")]
    places = {
        "metadata": load_isic2020_table(config.ISIC2020_METADATA_CSV)["isic_id"].tolist(),
        "small copies": [entry.name[:-4] for entry in os.scandir(config.ISIC2020_IMG_DIR)],
        "originals": [os.path.basename(name)[:-4] for name in in_zip],
    }
    for name, found in places.items():
        LOGGER.info("%s: %d images", name, len(found))
        if sorted(found) != sorted(image_ids):
            raise ValueError(f"The {name} do not name the same images as the split file")


def scan(image_ids: List[str]) -> None:
    with Pool(WORKERS, initializer=open_originals) as pool:
        rows, normal, mirrored = zip(*pool.imap(scan_one, image_ids, chunksize=32))
    ensure_dir(AUDIT_DIR)
    np.savez(os.path.join(AUDIT_DIR, "points.npz"), normal=normal, mirrored=mirrored)
    pd.DataFrame(rows).fillna({"small_problem": "", "original_problem": ""}).to_csv(
        os.path.join(AUDIT_DIR, "files.csv"), index=False
    )


# ---------- Step 2: find candidates ----------
def to_unit(described: np.ndarray):
    """RootSIFT: a standard rescaling that makes point comparisons more reliable."""
    import torch  # imported here so the 8 scan workers stay small

    values = torch.from_numpy(described).float()
    values = values / values.sum(dim=-1, keepdim=True).clamp(min=1)
    return values.sqrt()


def shared_points(
    queries: np.ndarray, query_owner: np.ndarray, library: np.ndarray, device: str
) -> Dict[Tuple[int, int], int]:
    """For each query photo, count its points whose closest matches lie in another photo.

    queries and library have shape (photos, points, 128). query_owner gives each query photo's
    own position in the library, so that a photo is not matched with itself.
    """
    import torch

    per_photo, half = library.shape[1], device == "cuda"
    kind = torch.float16 if half else torch.float32
    points = library.reshape(-1, 128)
    blocks = [
        to_unit(points[i : i + BLOCK]).to(device, kind) for i in range(0, len(points), BLOCK)
    ]
    votes: Dict[Tuple[int, int], int] = {}
    batch = 32  # photos per step
    for start in range(0, len(queries), batch):
        chunk = queries[start : start + batch]
        flat = to_unit(chunk.reshape(-1, 128)).to(device, kind)
        owner = np.repeat(query_owner[start : start + batch], chunk.shape[1])
        inside = np.flatnonzero(owner < len(library))  # points whose own photo is in the library
        own_line, own_photo = torch.from_numpy(inside).to(device), torch.from_numpy(owner[inside]).to(device)
        best = []
        for block in blocks:
            similarity = flat @ block.T
            # For each query point, the most alike point in each library photo
            best.append(similarity.view(len(flat), -1, per_photo).amax(dim=2))
        value = torch.cat(best, dim=1)
        value[own_line, own_photo] = -1  # ignore the photo itself
        value, photo = value.topk(min(3, value.shape[1]), dim=1)
        line, column = torch.where(value > MIN_SIMILARITY)
        # A set, so that one point votes for the same photo only once
        for i, other in set(zip(line.tolist(), photo[line, column].tolist())):
            key = (int(owner[i]), other)
            votes[key] = votes.get(key, 0) + 1
    return votes


def find_candidates(normal: np.ndarray, mirrored: np.ndarray, device: str) -> Set[Tuple[int, int]]:
    """Pairs of photos that share enough points, in either direction or mirrored."""
    owner = np.arange(len(normal))
    pairs = set()
    for queries in (normal, mirrored):
        for (a, b), count in shared_points(queries, owner, normal, device).items():
            if count >= MIN_SHARED_POINTS:
                pairs.add((min(a, b), max(a, b)))
    return pairs


# ---------- Step 3: check each candidate ----------
class Match(NamedTuple):
    aligned_points: int
    centre_points: int  # the ones away from the edges of both photos
    likeness: float
    overlap: float
    mirrored: bool


def in_centre(places: np.ndarray, photo: np.ndarray) -> np.ndarray:
    size = np.array(photo.shape[::-1])
    return ((places > EDGE * size) & (places < (1 - EDGE) * size)).all(axis=1)


def line_up(a: np.ndarray, b: np.ndarray) -> Match:
    """Move, turn and resize photo a onto photo b, then compare the part they share."""
    best = Match(0, 0, 0.0, 0.0, False)
    places_b, described_b = find_points(b, 1500)
    for mirrored in (False, True):
        photo = np.ascontiguousarray(a[:, ::-1]) if mirrored else a
        places_a, described_a = find_points(photo, 1500)
        if min(len(places_a), len(places_b)) < 4:
            continue
        nearest = cv2.BFMatcher().knnMatch(described_a, described_b, k=2)
        clear = [m[0] for m in nearest if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(clear) < 4:
            continue
        from_a = places_a[[m.queryIdx for m in clear]]
        from_b = places_b[[m.trainIdx for m in clear]]
        move, agree = cv2.estimateAffinePartial2D(from_a, from_b, ransacReprojThreshold=4)
        if move is None or int(agree.sum()) <= best.aligned_points:
            continue
        if not 0.3 < np.hypot(move[0, 0], move[1, 0]) < 3.3:  # an unrealistic zoom
            continue
        size = b.shape[::-1]
        moved = cv2.warpAffine(cv2.GaussianBlur(photo, (0, 0), 2), move, size)
        shared = cv2.warpAffine(np.full_like(photo, 255), move, size) > 250
        same = likeness(moved[shared], cv2.GaussianBlur(b, (0, 0), 2)[shared]) if shared.any() else 0.0
        centre = (agree.ravel() > 0) & in_centre(from_a, photo) & in_centre(from_b, b)
        best = Match(int(agree.sum()), int(centre.sum()), same, float(shared.mean()), mirrored)
    return best


def describe(match: Match, same_file: bool) -> str:
    if same_file:
        return "identical file"
    in_the_centre = match.centre_points >= MIN_CENTRE_POINTS
    if match.aligned_points >= MIN_ALIGNED_POINTS and in_the_centre:
        return "same photo" if match.likeness >= SAME_PHOTO_LIKENESS else "same skin, other photo"
    return "check by eye" if match.aligned_points >= REVIEW_POINTS or in_the_centre else "no match"


def check_pair(pair: Tuple[str, str]) -> Match:
    return line_up(decode(read_original(pair[0])), decode(read_original(pair[1])))


def identical_pairs(files: pd.DataFrame) -> Set[Tuple[str, str]]:
    """Every pair of photos whose original files are byte-for-byte the same."""
    groups = files.dropna(subset=["original_sha256"]).groupby("original_sha256")["isic_id"]
    return {pair for _, ids in groups for pair in combinations(sorted(ids), 2)}


def official_pairs() -> Set[Tuple[str, str]]:
    return {tuple(sorted(pair)) for pair in pd.read_csv(DUPLICATES_CSV).to_numpy()}


def add_facts(pairs: pd.DataFrame, split: pd.DataFrame) -> pd.DataFrame:
    """Add whether each pair is on ISIC's list, shares a patient, and crosses the split."""
    known = split.set_index("isic_id")
    first, second = known.loc[pairs["image_1"]], known.loc[pairs["image_2"]]
    listed = official_pairs()
    return pairs.assign(
        on_official_list=[pair in listed for pair in zip(pairs["image_1"], pairs["image_2"])],
        same_patient=first["patient_id"].to_numpy() == second["patient_id"].to_numpy(),
        same_label=first["target"].to_numpy() == second["target"].to_numpy(),
        split_1=first["split"].to_numpy(),
        split_2=second["split"].to_numpy(),
        crosses_split=first["split"].to_numpy() != second["split"].to_numpy(),
    )


def match(split: pd.DataFrame) -> pd.DataFrame:
    files = pd.read_csv(os.path.join(AUDIT_DIR, "files.csv"))
    points = np.load(os.path.join(AUDIT_DIR, "points.npz"))
    ids = files["isic_id"].tolist()
    found = find_candidates(points["normal"], points["mirrored"], config.DEVICE)
    identical = identical_pairs(files)
    found = {tuple(sorted((ids[a], ids[b]))) for a, b in found}
    damaged = set(files.loc[files["original_problem"].notna(), "isic_id"])
    if damaged:
        LOGGER.warning("Skipping pairs with damaged originals: %s", sorted(damaged))
    pairs = sorted(p for p in found | identical | official_pairs() if damaged.isdisjoint(p))
    LOGGER.info("%d candidate pairs to check", len(pairs))
    with Pool(WORKERS, initializer=open_originals) as pool:
        matches = pool.map(check_pair, pairs, chunksize=16)
    table = pd.DataFrame(pairs, columns=["image_1", "image_2"]).join(pd.DataFrame(matches))
    table["result"] = [describe(m, pair in identical) for m, pair in zip(matches, pairs)]
    table["found_by_search"] = [pair in found for pair in pairs]
    return add_facts(table, split).sort_values("aligned_points", ascending=False)


def count_problems(files: pd.DataFrame) -> Dict[str, int]:
    return {
        "photos checked": len(files),
        "damaged small copies": int(files["small_problem"].notna().sum()),
        "damaged originals": int(files["original_problem"].notna().sum()),
        "small copies that do not match their original": int((files["small_matches_centre"] < 0.98).sum()),
    }


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scan", action="store_true", help="read and check every photo")
    mode.add_argument("--match", action="store_true", help="search for duplicates")
    options = parser.parse_args(argv)
    setup_logging()
    split = pd.read_csv(config.ISIC2020_SPLIT_CSV)
    if options.scan:
        refuse_to_overwrite([AUDIT_DIR])
        check_names(split["isic_id"].tolist())
        scan(split["isic_id"].tolist())
        files = pd.read_csv(os.path.join(AUDIT_DIR, "files.csv"))
        LOGGER.info("%s", count_problems(files))
        return
    path = os.path.join(AUDIT_DIR, "pairs.csv")
    refuse_to_overwrite([path])
    pairs = match(split)
    pairs.to_csv(path, index=False)
    columns = ["result", "on_official_list", "same_patient", "crosses_split"]
    LOGGER.info("\n%s", pairs.groupby(columns).size().to_string())


if __name__ == "__main__":
    main()
