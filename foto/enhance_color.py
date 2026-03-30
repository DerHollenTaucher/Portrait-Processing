from PIL import Image
import cv2
import numpy as np
image = Image.open("20672.jpg")
image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
upscaled = cv2.resize(image_cv,(image_cv.shape[1] * 4,image_cv.shape[0] * 4), interpolation=cv2.INTER_CUBIC)
colorized = cv2.applyColorMap(upscaled,cv2.COLORMAP_JET)
cv2.imwrite("super_res_upscaled.jpg",upscaled)
cv2.imwrite("super_res_colorized.jpg",colorized)

