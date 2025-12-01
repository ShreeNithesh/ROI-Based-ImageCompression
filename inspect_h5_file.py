import h5py
p='data/brats2020/volume_1_slice_0.h5'
with h5py.File(p,'r') as f:
    print('Keys:', list(f.keys()))
    for k in f.keys():
        print(k, 'shape=', f[k].shape, 'dtype=', f[k].dtype)
