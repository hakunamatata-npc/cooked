"""Reader for the SmartDoc 2015 Challenge 1 dataset (real smartphone videos of documents
on desks, every frame annotated with the page's four corners) - build/evaluation time only.

Dataset: J. Chazalon, M. Rusinol, J.-M. Ogier, J. Llados, "A Semi-Automatic Groundtruthing
Tool for Mobile-Captured Document Segmentation", ICDAR 2015. Download (CC BY 4.0):
https://doi.org/10.5281/zenodo.1230217  (testDataset.tar.gz: background01..05/*.avi + *.gt.xml)

Split used by SchoolScanner: documents numbered 005 (30 videos, all five backgrounds) are
held out for testing; documents 001-004 (120 videos) are used for training. So every test
page is a document the models never saw, on every desk, including the cluttered one.
"""
from __future__ import annotations

import glob
import os
import xml.etree.ElementTree as ET

import cv2
import numpy as np

TEST_DOC = "005"


def videos(root: str, split: str):
    """[(avi path, gt.xml path)] for 'train' (docs 001-004) or 'test' (doc 005)."""
    out = []
    for avi in sorted(glob.glob(os.path.join(root, "background0*", "*.avi"))):
        gt = avi[:-4] + ".gt.xml"
        if not os.path.exists(gt):
            continue
        is_test = os.path.basename(avi)[:-4].endswith(TEST_DOC)
        if (split == "test") == is_test:
            out.append((avi, gt))
    return out


def read_gt(path: str) -> dict:
    """frame index (0-based) -> quad float32 [TL, TR, BR, BL] in frame pixels."""
    quads = {}
    for fr in ET.parse(path).getroot().iter("frame"):
        if fr.get("rejected", "false") == "true":
            continue
        pts = {p.get("name"): (float(p.get("x")), float(p.get("y"))) for p in fr.iter("point")}
        if len(pts) == 4:
            quads[int(fr.get("index")) - 1] = np.float32([pts["tl"], pts["tr"], pts["br"], pts["bl"]])
    return quads


def frames(avi: str, gt: str, every: int = 1):
    """Yield (index, BGR frame, quad) for annotated frames, keeping every n-th one."""
    quads = read_gt(gt)
    cap = cv2.VideoCapture(avi)
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % every == 0 and i in quads:
            yield i, f, quads[i]
        i += 1
    cap.release()


def jaccard(gt_quad: np.ndarray, quad: np.ndarray | None, ref_size=(2100, 2970)) -> float:
    """SmartDoc's measure: both quads are mapped by the homography that sends the ground
    truth to the document's own (upright) frame, then intersection over union."""
    if quad is None:
        return 0.0
    w, h = ref_size
    ref = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    H = cv2.getPerspectiveTransform(np.float32(gt_quad), ref)
    q = cv2.perspectiveTransform(np.float32(quad).reshape(-1, 1, 2), H).reshape(-1, 2)
    if not cv2.isContourConvex(q.reshape(-1, 1, 2).astype(np.float32)):
        q = cv2.convexHull(q.astype(np.float32)).reshape(-1, 2)
    inter, _ = cv2.intersectConvexConvex(ref, q.astype(np.float32))
    union = w * h + abs(cv2.contourArea(q.astype(np.float32))) - inter
    return float(inter / union) if union > 0 else 0.0
