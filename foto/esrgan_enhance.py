import torch
from torchvision.transforms import ToTensor, ToPILImage
from PIL import Image
model = torch.hub.load('xinntao/ESRGAN','esrgan_x4',trust_repo=True)
model.eval()
image =Image.open("20672.jpg")
tensor = ToTensor()(image).unsqueeze(0)
with torch.no_grad():
    enhanced = model(tensor)
ToPILImage()(enhanced.squeeze(0)).save("super_res_guaranteed.jpg")
