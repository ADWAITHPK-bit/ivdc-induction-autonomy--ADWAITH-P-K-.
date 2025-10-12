import cv2 as cv
import numpy as np

img = cv.imread('images/lane_detection.png')
blank = np.zeros(img.shape[:] ,dtype = 'uint8')


gray = cv.cvtColor(img ,cv.COLOR_BGR2GRAY)

blur = cv.GaussianBlur(gray , (3,3) ,0)

canny = cv.Canny(blur ,155 ,100)
mask=np.zeros_like(canny)

height, width =canny.shape
roi_points = np.array([[(0 ,height*.80),
                        (width ,height),
                        (width, height*.65),
                        (width*.75,height*.45),
                        (width*.35 ,height*.45),
                        (width*.75, height*.45),
                        (width*.5, height*.5)
                        ]], dtype=np.int32)
cv.fillPoly(mask, roi_points,  255)

masked_edges=cv.bitwise_and(canny, mask)

lines = cv.HoughLinesP(masked_edges, rho = 1,theta=np.pi/180, threshold=50, minLineLength=30,
                       maxLineGap=100)

line_image = np.zeros_like(img)

if lines is not None:
    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        cv.line(line_image, (x1, y1), (x2, y2), (0, 0, 255), 5)

# 10. Combine the original and line images for visualization
combo = cv.addWeighted(img, 0.8, line_image, 1, 0)

lane_mask = np.ones((img.shape[0] ,img.shape[1]), dtype=np.uint8)*255
cv.rectangle(masked_edges, (0,0),(600,200),(255,255,255),-1)

triangle = np.array([[0, 200], [295, 200], [0, 345]], np.int32)
cv.fillPoly(masked_edges, [triangle], (255, 255, 255))

triangle = np.array([[295, 200],[600,200],[600,250]], np.int32)
cv.fillPoly(masked_edges, [triangle], (255, 255, 255))

cv.imshow("Canny Masked Edges", masked_edges)
cv.imshow("Canny Masked ROI", masked_edges)
cv.imshow("Detected Lanes", combo)
cv.imshow("Original",img)
cv.waitKey(0)
cv.destroyAllWindows()



