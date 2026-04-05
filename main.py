import cv2
import time
import numpy as np

from vision import process_path, ObstacleDetector
from control import PIDController, SafetyMonitor, StateEstimator

def control_hooks(steering, throttle):
    pass

def map_steering_to_decision(steering_cmd, deadband=0.1):
    if steering_cmd > deadband:
        return "RIGHT"
    elif steering_cmd < -deadband:
        return "LEFT"
    else:
        return "STRAIGHT"

def main():
    print("Starting BAJA SAE Autonomous Stack...")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Warning: Cannot open camera feed. Ensure a webcam is connected.")
        
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    estimator = StateEstimator()
    obstacle_det = ObstacleDetector()
    safety = SafetyMonitor()
    
    steering_pid = PIDController(kp=0.005, ki=0.0001, kd=0.001, max_out=1.0)
    
    target_throttle = 1.0
    image_center_x = 320
    
    try:
        while True:
            start_time = time.time()
            
            ret, frame = cap.read()
            if not ret:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                
            path_cx, path_mask = process_path(frame)
            obstacle_dist, obs_mask = obstacle_det.detect(frame)
            
            dx_error = estimator.update(path_cx, image_center_x)
            
            throttle_mult = safety.evaluate(
                vision_trusted=estimator.trust_vision,
                obstacle_distance=obstacle_dist,
                imu_healthy=True
            )
            
            if safety.state != "E-STOP":
                steering_cmd = steering_pid.update(dx_error)
                final_throttle = target_throttle * throttle_mult
            else:
                steering_cmd = 0.0
                final_throttle = 0.0
                
            decision = map_steering_to_decision(steering_cmd)
            
            print(f"Dist: {obstacle_dist:04.1f}m | State: {safety.state:<7} | "
                  f"Error: {dx_error:04.1f}px | Cmd: {decision:<8} ({steering_cmd:+.2f}) | Thr: {final_throttle:.2f}")
            
            control_hooks(steering_cmd, final_throttle)
            
            if ret:
                display_frame = frame.copy()
                color = (0, 255, 0) if safety.state == "NORMAL" else (0, 0, 255)
                cv2.putText(display_frame, f"State: {safety.state} ({decision})", (20, 40), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
                            
                if path_cx is not None:
                     cv2.circle(display_frame, (path_cx, 360), 8, (255, 0, 0), -1)
                     cv2.line(display_frame, (image_center_x, 360), (path_cx, 360), (0, 255, 255), 2)
                     
                cv2.imshow("Main Feed", display_frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("Shutdown requested.")
                    break
                
            loop_time = time.time() - start_time
            sleep_time = max(0, 0.033 - loop_time)
            time.sleep(sleep_time)
            
    except KeyboardInterrupt:
        print("\nManually interrupted.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("System shutdown cleanly.")

if __name__ == "__main__":
    main()
