import cv2
print("cv2 path:", cv2.__file__)
bi = cv2.getBuildInformation()
pick = lambda k: next((s for s in bi.splitlines() if s.strip().startswith(k)), k+": <missing>")
print(pick("CUDA:"))
print(pick("cuDNN:"))
print(pick("FFMPEG:"))
print("CUDA devices:", cv2.cuda.getCudaEnabledDeviceCount())
