#import cv2
#import tensorflow as tf
#from tensorflow.keras.models import load_model
#load the model
#example EDSR model
#model = load_model("edsr_model.h5")
#load and process it
#image = cv2.imread("20672.jpg")
#image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#image = image / 255.0 #normalize
#image = np.expand_dims(image, axis=0) #add batch dimension
#generate super-resolved image
#super_res = model.predict(image)[0]
#super_res =np.clip(super_res * 255, 0 ,255).astype(np.uint8)
#super_res =cv2.cvtColor(super_res, cv2.COLOR_RGB2BGR)
#save the result
#cv2.imwrite("super_res_photo.jpg",super_res)
from super_image import EdsrModel, ImageLoader
from PIL import Image
import cv2
import numpy as np
#load edsr model
model = EdsrModel.from_pretrained('eugenesiow/edsr-base', scale=4)
#load the input image
image = Image.open("20672.jpg")
#process the code
inputs = ImageLoader.load_image(image)
prediction = model(inputs)
#convert to opencv format and save
super_res_pil = ImageLoader.save_image(prediction,"super_res_photo.jpg")
super_res_cv = cv2.cvtColor(np.array(super_res_pil), cv2.COLOR_RGB2BGR)
cv2.imwrite("super_res_photo_cv.jpg",super_res_cv)
