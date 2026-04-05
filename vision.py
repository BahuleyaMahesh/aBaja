import cv2
import numpy as np

def process_path(frame):
    resized = cv2.resize(frame, (640, 480))
    roi = resized[240:480, 0:640] 
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower_dirt = np.array([10, 50, 50])
    upper_dirt = np.array([40, 255, 255])
    mask = cv2.inRange(hsv, lower_dirt, upper_dirt)
    kernel = np.ones((9,9), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None, mask

    largest_contour = max(contours, key=cv2.contourArea)
    M = cv2.moments(largest_contour)
    
    if M["m00"] > 0:
        cx = int(M["m10"] / M["m00"])
        return cx, mask
    
    return None, mask

class ObstacleDetector:
    def __init__(self):
        pass
        
    def detect(self, frame):
        resized = cv2.resize(frame, (640, 480))
        roi = resized[120:480, 0:640] 
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        lower_red = np.array([0, 120, 70])
        upper_red = np.array([10, 255, 255])
        mask1 = cv2.inRange(hsv, lower_red, upper_red)
        
        lower_red2 = np.array([170, 120, 70])
        upper_red2 = np.array([180, 255, 255])
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        
        mask = mask1 + mask2
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            largest_obstacle = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_obstacle)
            if area > 500:
                distance = max(0.5, 10.0 - (area / 1000.0))
                return distance, mask
                
        return 10.0, mask
