import os
import h5py
import numpy as np
from PIL import Image

DATA_DIR = r"d:\DC Package\data\brats2020"
OUT_DIR = r"d:\DC Package\demo_output"
os.makedirs(OUT_DIR, exist_ok=True)

# find first .h5 file
files = [f for f in os.listdir(DATA_DIR) if f.endswith('.h5')]
if not files:
    raise SystemExit('No .h5 files found in ' + DATA_DIR)

fpath = os.path.join(DATA_DIR, files[0])
print('Reading', fpath)
with h5py.File(fpath, 'r') as h:
    print('Keys:', list(h.keys()))
    # try some common names
    for candidate in ['image', 'img', 'data', 'slice', 'volume', 'x']:
        if candidate in h:
            d = h[candidate][()]
            print('Used key:', candidate)
            break
    else:
        # pick the first dataset
        key = list(h.keys())[0]
        d = h[key][()]
        print('Used key (first):', key)

# d may be HxW, HxWxC, CxHxW; normalize and pick one channel
print('Raw shape:', d.shape)
if d.ndim == 3:
    # choose channel if shape is CxHxW or HxWxC
    if d.shape[0] <= 4 and d.shape[0] > 1:
        arr = d[0]
    else:
        arr = d[:, :, 0]
elif d.ndim == 2:
    arr = d
else:
    # flatten extra dims
    arr = np.squeeze(d)

# normalize to 0-255
arr = np.array(arr, dtype=np.float32)
arr = arr - arr.min()
if arr.max() > 0:
    arr = arr / arr.max()
arr8 = (arr * 255).astype(np.uint8)
img = Image.fromarray(arr8)
out_path = os.path.join(OUT_DIR, 'original_mri.png')
img.save(out_path)
print('Saved to', out_path)
