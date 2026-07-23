import numpy as np
import matplotlib.pyplot as plt

path = ('/data/zy/UPL-SFDA/results_TMI_v1/VoxTell_UPL_SFDA_3D_P0_liver/'
        'debug_first_case/CYST_PA19/decoder_3_prediction_thr_0.30/mask.npy')
data = np.load(path)

slice_sums = data.reshape(data.shape[0], -1).sum(axis=1)
foreground_slices = np.where(slice_sums > 0)[0]

if len(foreground_slices) == 0:
    slices = np.linspace(0, data.shape[0] - 1, 9).astype(int)
else:
    slices = np.linspace(foreground_slices[0], foreground_slices[-1], 9).astype(int)

plt.figure(figsize=(12, 12))
for i, z in enumerate(slices):
    plt.subplot(3, 3, i + 1)
    plt.imshow(data[z], cmap='gray')
    plt.title(f"z={z}, sum={int(slice_sums[z])}")
    plt.axis("off")

plt.tight_layout()
plt.show()