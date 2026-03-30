import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
def beauty_effect(image_path, output_path):
    image = Image.open(image_path)
    image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)
    #detect
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
    faces = face_cascade.detectMultiScale(gray, 1.3,5)
    #skin smooth
    skin_smooth = image_cv.copy()
    skin_smooth = cv2.GaussianBlur(skin_smooth, (5, 5), 0)
    skin_smooth = cv2.bilateralFilter(skin_smooth,9, 75, 75)
    #enhance eyes
    for (x,y,w,h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = skin_smooth[y:y+h,x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray)
        for (ex,ey,ew,eh) in eyes:
            #brighten eyes
            eye_region = roi_color[ey:ey+eh,ex:ex+ew]
            eye_bright = cv2.add(eye_region, np.array([30, 30, 30],dtype=np.uint8))
            roi_color[ey:ey+eh, ex:ex+ew] = eye_bright
            #sharpen eyes
            eye_sharp = Image.fromarray(eye_bright).filter(ImageFilter.SHARPEN)
            roi_color[ey:ey+eh, ex:ex+ew] =np.array(eye_sharp)
    #enhance skin tone and contrast
    final = Image.fromarray(cv2.cvtColor(skin_smooth, cv2.COLOR_BGR2RGB))
    enhancer = ImageEnhance.Color(final)
    final =enhancer.enhance(1.2)
    enhancer = ImageEnhance.Contrast(final)
    final =enhancer.enhance(1.1)
    #save
    final.save(output_path)
    print(f"{output_path}")
beauty_effect("20672.jpg", "beauty_photo.jpg")
