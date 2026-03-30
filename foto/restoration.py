from PIL import Image, ImageFilter, ImageEnhance, ImageColor
image = Image.open("20672.jpg")
denoised = image.filter(ImageFilter.MedianFilter(size=3))
sharpener = ImageEnhance.Sharpness(denoised)
sharpened = sharpener.enhance(1.8)
enhancer = ImageEnhance.Contrast(sharpened)
final = enhancer.enhance(1.2)
tinted = final.convert("RGB")
width, height = tinted.size
for y in range(height):
    for x in range(width):
        r, g, b = tinted.getpixel((x,y))
        r = min(r + 20,255)
        g = min(g + 10,255)
        tinted.putpixel((x,y), (r,g,b))
tinted.save("restored_photo.jpg")
#final.save("restored_photo.jpg")
