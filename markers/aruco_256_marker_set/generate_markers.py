"""Recreate the 256-marker dictionary and PNGs. Requires opencv-contrib-python >= 4.7 and numpy."""
from pathlib import Path
import cv2
COUNT, GRID, SEED = 256, 6, 20261223
OUT = Path("aruco_256_generated"); OUT.mkdir(exist_ok=True)
PNG = OUT / "markers_png"; PNG.mkdir(exist_ok=True)
d = cv2.aruco.extendDictionary(COUNT, GRID, None, SEED)
d.maxCorrectionBits = 5
fs = cv2.FileStorage(str(OUT / "aruco_256_custom_dictionary.yml"), cv2.FILE_STORAGE_WRITE)
d.writeDictionary(fs); fs.release()
for marker_id in range(COUNT):
    cv2.imwrite(str(PNG / f"aruco_id_{marker_id:03d}.png"), d.generateImageMarker(marker_id, 1000, 1))
print("Generated custom 6x6 dictionary with IDs 0-255.")
