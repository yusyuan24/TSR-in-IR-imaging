from pathlib import Path 
import numpy as np 
import matplotlib.pyplot as plt 
path = Path("temp4envi") 
data = np.memmap(path, mode="r", dtype="<f8", 
shape=(2700, 240, 320)) 
first = data[0] 
series = data[:, 120:140, 150:170].mean(axis=(1, 2)) 
print(data.shape, round(first.min(), 4), round(first.max(), 4)) 
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3)) 
im = ax1.imshow(first, cmap="inferno") 
ax1.set(title="Frame 0", xlabel="Column", ylabel="Row") 
fig.colorbar(im, ax=ax1, label="Pixel value") 
ax2.plot(series) 
ax2.set(xlabel="Frame index", ylabel="Mean pixel value") 
fig.tight_layout() 
plt.show()