import numpy as np

from he_preprocessing.qc.pens import pen_percent

# A quarter of the image has a red pen mark.
image = np.full((40, 40, 3), 255, np.uint8)
image[:10] = (200, 20, 40)

print(pen_percent(image, "red"))  # 0.25
print(pen_percent(image, "blue"))  # 0.0
