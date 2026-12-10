# -*- coding: utf-8 -*-
"""
Created on Wed Apr 30 16:56:11 2025

@author: Atul Kumar Dubey, Ph.D.
@position: Beckman Postdoctoral Fellow
@affiliation: University of California, Irvine (UCI)
@uci_email: atulkumd@hs.uci.edu
@gmail: atuldubey413@gmail.com
"""

import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog
import csv

# Step 1: Select folder containing 120 PNG images
root = tk.Tk()
root.withdraw()
folder_path = filedialog.askdirectory(title="Select Folder with 120 PNG Images")
root.destroy()

if not folder_path:
    raise Exception("No folder selected!")

# Step 2: Select reference image manually
root = tk.Tk()
root.withdraw()
ref_image_path = filedialog.askopenfilename(title="Select Reference Image", filetypes=[("PNG Files", "*.png")])
root.destroy()

if not ref_image_path:
    raise Exception("No reference image selected!")

# Step 3: Load reference and calculate x₀
ref_array = np.array(Image.open(ref_image_path).convert('L'))
ref_proj = np.sum(ref_array, axis=0)  # Sum along rows for horizontal projection
x0 = np.argmax(ref_proj)  # Peak position in reference

# Step 4: Load all PNG files from selected folder
png_files = sorted([f for f in os.listdir(folder_path) if f.endswith('.png')])
num_files = len(png_files)

displacements = []

# Step 5: Compute (x - x₀) for each frame
for i, fname in enumerate(png_files):
    img_path = os.path.join(folder_path, fname)
    img_array = np.array(Image.open(img_path).convert('L'))
    proj = np.sum(img_array, axis=0)
    x = np.argmax(proj)
    displacements.append((i+1, x - x0))  # Frame index, displacement

# Step 6: Save displacements to CSV
output_csv = os.path.join(folder_path, 'displacement_results_120.csv')
with open(output_csv, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Frame', 'x_minus_x0'])
    writer.writerows(displacements)

# Step 7: Plot displacement with average line
displacements_np = np.array(displacements)
frames = displacements_np[:, 0]
x_minus_x0 = displacements_np[:, 1]
mean_disp = np.mean(x_minus_x0)

plt.figure(figsize=(10, 5))
plt.plot(frames, x_minus_x0, label='x − x₀ (per frame)', linewidth=2)
plt.axhline(mean_disp, color='red', linestyle='--', label=f'Average = {mean_disp:.2f}')
plt.xlabel("Frame Number", fontsize=12)
plt.ylabel("Displacement (x − x₀)", fontsize=12)
plt.title("Displacement per Frame with Average Line", fontsize=14)
plt.grid(True)
plt.legend()
plt.tight_layout()

# Save the plot
plot_path = os.path.join(folder_path, 'displacement_plot_with_average.png')
plt.savefig(plot_path)
plt.show()

print(f"\n✅ CSV saved at: {output_csv}")
print(f"✅ Plot saved at: {plot_path}")
