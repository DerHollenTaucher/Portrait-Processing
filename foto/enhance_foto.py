from realesrgan import RealESRGANer
from PIL import Image
import cv2
import numpy as np
model = RealESRGANer(
    scale=4,
    model_path='https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',
    title=0,
    device='cpu'
)
#load the image
image = Image.open("20672.jpg")
sr_image = model.enhance(np.array(image))[0]
#save result
Image.fromarray(sr_image).save("super_res_photo.jpg")
cv2.imwrite("super_res_photo_cv.jpg",cv2.cvtColor(sr_image, cv2.COLOR_RGB2BGR))

