from PIL import Image, ImageFilter
image = Image.open("20672.jpg")
sharpened = image.filter(ImageFilter.SHARPEN)
sharpened = sharpened.filter(ImageFilter.SHARPEN)
sharpened.save("sharpened.jpg")
