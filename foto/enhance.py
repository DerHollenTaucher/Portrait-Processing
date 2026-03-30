from PIL import Image
import cv2
import numpy as np
#load the image
image = Image.open("foto.jpg")
image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
#upscale
upscaled = cv2.resize(image_cv, (image_cv.shape[1] * 4, image_cv.shape[0] * 4), interpolation=cv2.INTER_CUBIC)
#sr_image = image.resize((image.width * 4,image.height * 4), Image.BICUBIC)
#convert to opencv format and apply sharpening
sharpen_kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
sharpened = cv2.filter2D(upscaled,-1,sharpen_kernel)
#round noise
denoised = cv2.fastNlMeansDenoisingColored(sharpened,None,10,10,7,21)
#sr_image_cv = cv2.cvtColor(np.array(sr_image), cv2.COLOR_RGB2BGR)
#sharpen_kernel = np.array([[0,-1,0], [-1,5,-1], [0,-1,0]])
#sr_image_cv = cv2.filter2D(sr_image_cv, -1,sharpen_kernel)
#save it
#sr_image.save("super_res_photo.jpg")
cv2.imwrite("super_res_enhanced.jpg",denoised)
Image.fromarray(cv2.cvtColor(denoised,cv2.COLOR_BGR2RGB)).save("super_res_enhanced_pil.jpg")
