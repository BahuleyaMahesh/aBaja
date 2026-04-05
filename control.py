import time

class PIDController:
    def __init__(self, kp, ki, kd, max_out):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_out = max_out
        self.prev_error = 0
        self.integral = 0
        self.last_time = time.time()

    def update(self, error):
        current_time = time.time()
        dt = current_time - self.last_time
        if dt <= 0: return 0

        self.integral += error * dt
        self.integral = max(-self.max_out, min(self.max_out, self.integral)) 
        derivative = (error - self.prev_error) / dt

        output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)
        
        self.prev_error = error
        self.last_time = current_time
        
        return max(-self.max_out, min(self.max_out, output))

class SafetyMonitor:
    def __init__(self):
        self.state = "NORMAL"
        
    def evaluate(self, vision_trusted, obstacle_distance, imu_healthy):
        if not imu_healthy:
            self.state = "E-STOP"
            return 0.0
            
        if obstacle_distance < 1.5:
            self.state = "E-STOP"
            return 0.0
            
        if not vision_trusted:
            self.state = "CAUTION"
            return 0.5
            
        self.state = "NORMAL"
        return 1.0
        
class StateEstimator:
    def __init__(self):
        self.trust_vision = True
        self.vision_loss_frames = 0
        
    def update(self, path_center_x, image_center_x):
        if path_center_x is not None:
            dx = path_center_x - image_center_x
            self.trust_vision = True
            self.vision_loss_frames = 0
            return dx
        else:
            self.vision_loss_frames += 1
            if self.vision_loss_frames > 15:
                self.trust_vision = False 
                
        return 0.0
