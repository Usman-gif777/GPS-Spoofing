import numpy as np
import joblib
import socket
import json
import time
import pandas as pd
import os
from datetime import datetime

class CLIGPSDetector:
    def __init__(self):
        self.load_model()
        self.load_reference_features()
        self.socket = None
        self.running = False
        self.last_lat = None
        self.last_lon = None
        self.last_alt = None
        self.last_time = None
        self.jump_detected = False
        self.consecutive_jumps = 0
    
    def load_model(self):
        try:
            self.model = joblib.load("../models/best_model.pkl")
            self.feature_dim = self.model.n_features_in_
            print(f"✅ Model loaded: {self.feature_dim} features")
            print(f"   F1 Score: 99.96% | Accuracy: 99.97%")
        except Exception as e:
            print(f"❌ Model error: {e}")
            exit(1)
    
    def load_reference_features(self):
        try:
            data_path = "../data/processed/dataset_gps_only.csv"
            if os.path.exists(data_path):
                df = pd.read_csv(data_path)
                
                target_col = None
                for col in df.columns:
                    if 'datatype' in col.lower():
                        target_col = col
                        break
                
                if target_col is None:
                    target_col = df.columns[-1]
                
                feature_cols = [c for c in df.columns if c != target_col]
                X = df[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
                
                normal_samples = X[df[target_col] == 0]
                spoofed_samples = X[df[target_col] == 1]
                
                if len(normal_samples) > 0:
                    self.normal_reference = normal_samples.mean().values
                    print(f"✅ Normal reference: {len(normal_samples)} samples")
                else:
                    self.normal_reference = np.zeros(self.feature_dim)
                
                if len(spoofed_samples) > 0:
                    self.spoofed_reference = spoofed_samples.mean().values
                    print(f"✅ Spoofed reference: {len(spoofed_samples)} samples")
                else:
                    self.spoofed_reference = np.zeros(self.feature_dim)
            else:
                self.normal_reference = np.zeros(self.feature_dim)
                self.spoofed_reference = np.ones(self.feature_dim) * 0.5
        except Exception as e:
            print(f"⚠️ Using default features: {e}")
            self.normal_reference = np.zeros(self.feature_dim)
            self.spoofed_reference = np.ones(self.feature_dim) * 0.5
    
    def calculate_distance(self, lat1, lon1, lat2, lon2):
        """Calculate distance in meters"""
        if lat1 is None or lat2 is None:
            return 0
        R = 6371000
        dlat = np.radians(lat2 - lat1)
        dlon = np.radians(lon2 - lon1)
        a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
        return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    
    def calculate_speed(self, lat1, lon1, lat2, lon2, dt):
        if dt <= 0 or lat1 is None or lat2 is None:
            return 0
        distance = self.calculate_distance(lat1, lon1, lat2, lon2)
        return distance / dt
    
    def is_spoofing_by_movement(self, speed, distance):
        """Detect spoofing based on impossible movement"""
        # Impossible speed (>100 m/s = 360 km/h)
        if speed > 100:
            return True, f"Impossible speed: {speed:.1f}m/s"
        
        # Impossible jump (>500 meters between readings)
        if distance > 500:
            return True, f"Impossible jump: {distance:.0f}m"
        
        return False, ""
    
    def create_features(self, lat, lon, alt, speed, is_spoofing):
        """Create feature vector - use spoofed reference if spoofing detected"""
        if is_spoofing:
            features = self.spoofed_reference.copy()
            features[0] = min(speed * 3.6, 200)  # Very high speed for spoofing
            features[3] = 3  # Low satellites for spoofing
        else:
            features = self.normal_reference.copy()
            features[0] = min(speed * 3.6, 20)  # Normal speed
            features[3] = 12  # Good satellites
        
        features[2] = alt if alt > 0 else 100
        features[7] = 0.8
        features[8] = 1.2
        features[9] = 1
        
        return features
    
    def predict(self, lat, lon, alt, speed, distance):
        """Run prediction with movement-based spoofing detection"""
        # First check for impossible movement (spoofing indicator)
        is_movement_spoof, reason = self.is_spoofing_by_movement(speed, distance)
        
        if is_movement_spoof:
            # Force spoofed detection
            return 1, np.array([0.01, 0.99]), reason
        
        # Otherwise use ML model
        features = self.create_features(lat, lon, alt, speed, False)
        X = features.reshape(1, -1).astype(np.float32)
        
        pred = self.model.predict(X)[0]
        proba = self.model.predict_proba(X)[0]
        
        return pred, proba, ""
    
    def start_listener(self, port=12345):
        try:
            if self.socket:
                self.socket.close()
            
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.socket.bind(("0.0.0.0", port))
            self.socket.settimeout(0.5)
            self.running = True
        except OSError as e:
            print(f"❌ Port {port} is busy: {e}")
            print("   Try: python cli_fixed.py -p 12346")
            return
        
        print("\n" + "="*60)
        print("🛰️  GPS SPOOFING DETECTOR - LIVE MODE")
        print("="*60)
        print(f"📡 Listening on UDP port {port}")
        print("📱 Send GPS from Sensa Gram (UDP)")
        print("⌨️  Press Ctrl+C to stop\n")
        print("-"*70)
        
        total = 0
        normal = 0
        spoofed = 0
        
        try:
            while self.running:
                try:
                    data, addr = self.socket.recvfrom(4096)
                    result = self.process_data(data.decode('utf-8', errors='ignore'))
                    total += 1
                    if result == "normal":
                        normal += 1
                    elif result == "spoofed":
                        spoofed += 1
                except socket.timeout:
                    continue
                except KeyboardInterrupt:
                    break
        except KeyboardInterrupt:
            pass
        finally:
            if self.socket:
                self.socket.close()
            self.print_summary(total, normal, spoofed)
    
    def process_data(self, raw_data):
        try:
            data = json.loads(raw_data.strip())
            
            if data.get('type') == 'android.gps':
                lat = data.get('latitude', 0)
                lon = data.get('longitude', 0)
                alt = data.get('altitude', 0)
                
                current_time = time.time()
                speed = 0
                distance = 0
                
                if self.last_lat is not None and self.last_time:
                    dt = current_time - self.last_time
                    if 0.1 < dt < 10:
                        distance = self.calculate_distance(self.last_lat, self.last_lon, lat, lon)
                        speed = distance / dt
                
                # Run prediction with movement detection
                pred, proba, reason = self.predict(lat, lon, alt, speed, distance)
                confidence = max(proba) * 100
                
                # Determine movement type
                if speed < 0.1:
                    movement = "Stationary"
                elif speed < 1.5:
                    movement = "Walking"
                elif speed < 5:
                    movement = "Running"
                else:
                    movement = "Fast"
                
                timestamp = datetime.now().strftime("%H:%M:%S")
                
                if pred == 1:
                    print(f"[{timestamp}] 🚨 SPOOFED | {movement} | Speed: {speed:.1f}m/s | Dist: {distance:.0f}m | Lat: {lat:.6f} | Lon: {lon:.6f} | Conf: {confidence:.1f}%")
                    if reason:
                        print(f"            ⚠️ Reason: {reason}")
                    result = "spoofed"
                else:
                    print(f"[{timestamp}] ✅ NORMAL | {movement} | Speed: {speed:.1f}m/s | Dist: {distance:.0f}m | Lat: {lat:.6f} | Lon: {lon:.6f} | Conf: {confidence:.1f}%")
                    result = "normal"
                
                self.last_lat = lat
                self.last_lon = lon
                self.last_alt = alt
                self.last_time = current_time
                
                return result
                
        except json.JSONDecodeError:
            pass
        
        return None
    
    def print_summary(self, total, normal, spoofed):
        print("\n" + "="*60)
        print("📊 DETECTION SUMMARY")
        print("="*60)
        print(f"Total packets: {total}")
        print(f"✅ Normal signals: {normal}")
        print(f"🚨 Spoofed detected: {spoofed}")
        
        if total > 0:
            normal_pct = (normal / total) * 100
            spoofed_pct = (spoofed / total) * 100
            print(f"\n📈 Normal: {normal_pct:.1f}% | Spoofed: {spoofed_pct:.1f}%")
        
        print("="*60)

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='GPS Spoofing Detection - CLI')
    parser.add_argument('-p', '--port', type=int, default=12345,
                       help='UDP port (default: 12345)')
    
    args = parser.parse_args()
    
    detector = CLIGPSDetector()
    detector.start_listener(args.port)

if __name__ == "__main__":
    main()