import os
from PIL import Image

SRC = r"d:\DC Package\demo_compression\download.jpeg"
OUT_DIR = r"d:\DC Package\demo_output"
os.makedirs(OUT_DIR, exist_ok=True)
OUT = os.path.join(OUT_DIR, 'compressed_download.jpg')

print('Source:', SRC)
try:
    orig_size = os.path.getsize(SRC)
except Exception as e:
    print('Error reading source file size:', e)
    raise

img = Image.open(SRC)
# convert to RGB if needed
if img.mode != 'RGB':
    img = img.convert('RGB')
# save compressed
img.save(OUT, format='JPEG', quality=25, optimize=True, progressive=True)
new_size = os.path.getsize(OUT)
print(f'Saved compressed image: {OUT}')
print(f'Original size: {orig_size} bytes')
print(f'Compressed size: {new_size} bytes')
print(f'Reduction: {100*(orig_size-new_size)/orig_size:.1f}%')
