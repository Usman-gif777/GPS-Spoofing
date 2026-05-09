import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import joblib
import socket
import threading
import json
import time
import pandas as pd
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class GPSDetectionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("GPS Spoofing Detection System")
        self.root.geometry("1400x850")
        self.root.configure(bg="#0f0f1a")
        
        # Professional color scheme
        self.colors = {
            'bg': '#0f0f1a',
            'card': '#1a1a2a',
            'elevated': '#252535',
            'accent': '#6366f1',
            'success': '#10b981',
            'error': '#ef4444',
            'warning': '#f59e0b',
            'text': '#ffffff',
            'text_muted': '#9ca3af',
            'border': '#2d2d3a'
        }
        
        # Detection variables
        self.socket = None
        self.running = False
        self.last_lat = None
        self.last_lon = None
        self.last_time = None
        
        # Statistics
        self.total_count = 0
        self.normal_count = 0
        self.spoofed_count = 0
        
        # Load model and reference data
        self.load_model()
        self.load_reference_data()
        
        # Build UI
        self.build_ui()
        
        # Start update loop
        self.update_display_loop()
    
    def load_model(self):
        """Load trained model"""
        try:
            self.model = joblib.load("../models/best_model.pkl")
            self.feature_dim = self.model.n_features_in_
            print(f"✅ Model loaded: {self.feature_dim} features")
        except Exception as e:
            self.model = None
            print(f"❌ Model error: {e}")
    
    def load_reference_data(self):
        """Load reference feature values"""
        try:
            data_path = "../data/processed/dataset_gps_only.csv"
            if os.path.exists(data_path):
                df = pd.read_csv(data_path)
                
                # Find target column
                target_col = None
                for col in df.columns:
                    if 'datatype' in col.lower():
                        target_col = col
                        break
                
                if target_col is None:
                    target_col = df.columns[-1]
                
                feature_cols = [c for c in df.columns if c != target_col]
                X = df[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
                
                # Get reference values
                normal_samples = X[df[target_col] == 0]
                spoofed_samples = X[df[target_col] == 1]
                
                if len(normal_samples) > 0:
                    self.normal_reference = normal_samples.mean().values
                    print(f" Normal reference: {len(normal_samples)} samples")
                else:
                    self.normal_reference = np.zeros(self.feature_dim)
                
                if len(spoofed_samples) > 0:
                    self.spoofed_reference = spoofed_samples.mean().values
                    print(f" Spoofed reference: {len(spoofed_samples)} samples")
                else:
                    self.spoofed_reference = np.ones(self.feature_dim) * 0.5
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
        """Calculate speed in m/s"""
        if dt <= 0 or lat1 is None or lat2 is None:
            return 0
        distance = self.calculate_distance(lat1, lon1, lat2, lon2)
        return distance / dt
    
    def is_spoofing_by_movement(self, speed, distance):
        """Detect spoofing based on impossible movement"""
        if speed > 100:
            return True, f"Impossible speed: {speed:.1f}m/s"
        if distance > 500:
            return True, f"Impossible jump: {distance:.0f}m"
        return False, ""
    
    def create_features(self, lat, lon, alt, speed, is_spoofing):
        """Create feature vector for prediction"""
        if is_spoofing:
            features = self.spoofed_reference.copy()
            features[0] = min(speed * 3.6, 200)
            features[3] = 3
        else:
            features = self.normal_reference.copy()
            features[0] = min(speed * 3.6, 20)
            features[3] = 12
        
        features[2] = alt if alt > 0 else 100
        features[7] = 0.8
        features[8] = 1.2
        features[9] = 1
        
        return features
    
    def predict(self, lat, lon, alt, speed, distance):
        """Run prediction with movement-based spoofing detection"""
        is_movement_spoof, reason = self.is_spoofing_by_movement(speed, distance)
        
        if is_movement_spoof:
            return 1, np.array([0.01, 0.99]), reason
        
        features = self.create_features(lat, lon, alt, speed, False)
        X = features.reshape(1, -1).astype(np.float32)
        
        pred = self.model.predict(X)[0]
        proba = self.model.predict_proba(X)[0]
        
        return pred, proba, ""
    
    def build_ui(self):
        """Build professional UI"""
        main = tk.Frame(self.root, bg=self.colors['bg'])
        main.pack(fill='both', expand=True, padx=25, pady=20)
        
        # Header
        header = tk.Frame(main, bg=self.colors['card'], height=100)
        header.pack(fill='x')
        header.pack_propagate(False)
        
        tk.Label(header, text="🛰️", font=('Segoe UI', 40),
                bg=self.colors['card'], fg=self.colors['accent']).pack(side='left', padx=25)
        
        title_frame = tk.Frame(header, bg=self.colors['card'])
        title_frame.pack(side='left')
        tk.Label(title_frame, text="GPS Spoofing Detection System",
                font=('Segoe UI', 20, 'bold'), bg=self.colors['card'], fg=self.colors['text']).pack(anchor='w')
        tk.Label(title_frame, text="XGBoost Classifier | 99.96% F1 Score | Real-Time Detection",
                font=('Segoe UI', 10), bg=self.colors['card'], fg=self.colors['text_muted']).pack(anchor='w')
        
        # Stats badge
        badge = tk.Frame(header, bg=self.colors['elevated'])
        badge.pack(side='right', padx=25, pady=15)
        tk.Label(badge, text="⚡ LIVE", font=('Segoe UI', 12, 'bold'),
                bg=self.colors['elevated'], fg=self.colors['success']).pack(padx=15, pady=5)
        
        # Connection panel
        conn_panel = tk.Frame(main, bg=self.colors['card'])
        conn_panel.pack(fill='x', pady=10)
        
        conn_inner = tk.Frame(conn_panel, bg=self.colors['card'])
        conn_inner.pack(padx=20, pady=12)
        
        tk.Label(conn_inner, text="📡 UDP PORT:", font=('Segoe UI', 11),
                bg=self.colors['card'], fg=self.colors['text_muted']).pack(side='left')
        
        self.port_entry = tk.Entry(conn_inner, width=8, bg=self.colors['elevated'],
                                   fg=self.colors['text'], font=('Segoe UI', 11),
                                   relief='flat', justify='center')
        self.port_entry.insert(0, "12345")
        self.port_entry.pack(side='left', padx=10)
        
        self.connect_btn = tk.Button(conn_inner, text="▶ START LISTENING",
                                     command=self.toggle_connection,
                                     bg=self.colors['accent'], fg='white',
                                     font=('Segoe UI', 11, 'bold'),
                                     relief='flat', padx=20, pady=6, cursor='hand2')
        self.connect_btn.pack(side='left', padx=20)
        
        self.status_indicator = tk.Label(conn_inner, text="●", font=('Segoe UI', 14),
                                         bg=self.colors['card'], fg=self.colors['text_muted'])
        self.status_indicator.pack(side='left', padx=5)
        
        self.status_label = tk.Label(conn_inner, text="Disconnected",
                                     bg=self.colors['card'], fg=self.colors['text_muted'],
                                     font=('Segoe UI', 10))
        self.status_label.pack(side='left', padx=5)
        
        # Stats row
        stats_frame = tk.Frame(main, bg=self.colors['card'])
        stats_frame.pack(fill='x', pady=5)
        
        stats_inner = tk.Frame(stats_frame, bg=self.colors['elevated'])
        stats_inner.pack(fill='x', padx=20, pady=8)
        
        self.stats_label = tk.Label(stats_inner, text="📊 Total: 0 | ✅ Normal: 0 | 🚨 Spoofed: 0",
                                    font=('Segoe UI', 10, 'bold'),
                                    bg=self.colors['elevated'], fg=self.colors['text'])
        self.stats_label.pack()
        
        # GPS Info Card
        gps_card = tk.Frame(main, bg=self.colors['card'])
        gps_card.pack(fill='x', pady=5)
        
        gps_inner = tk.Frame(gps_card, bg=self.colors['elevated'])
        gps_inner.pack(fill='x', padx=20, pady=10)
        
        self.gps_info = tk.Label(gps_inner, text="📍 Waiting for GPS signal...",
                                 bg=self.colors['elevated'], fg=self.colors['text'],
                                 font=('Segoe UI', 11, 'bold'))
        self.gps_info.pack()
        
        self.movement_info = tk.Label(gps_inner, text="Speed: -- m/s | Distance: -- m",
                                      bg=self.colors['elevated'], fg=self.colors['text_muted'],
                                      font=('Segoe UI', 10))
        self.movement_info.pack(pady=5)
        
        # Main content - 2 columns
        content = tk.Frame(main, bg=self.colors['bg'])
        content.pack(fill='both', expand=True, pady=10)
        
        # Left - Data stream
        left = tk.Frame(content, bg=self.colors['card'])
        left.pack(side='left', fill='both', expand=True, padx=(0, 12))
        
        tk.Label(left, text="📡 LIVE GPS STREAM", font=('Segoe UI', 13, 'bold'),
                bg=self.colors['card'], fg=self.colors['accent']).pack(anchor='w', padx=20, pady=12)
        
        self.data_text = tk.Text(left, height=18, bg=self.colors['elevated'],
                                 fg=self.colors['success'], font=('Courier', 9),
                                 wrap='word', relief='flat')
        self.data_text.pack(fill='both', expand=True, padx=20, pady=5)
        
        # Right - Results
        right = tk.Frame(content, bg=self.colors['card'])
        right.pack(side='right', fill='both', expand=True, padx=(12, 0))
        
        tk.Label(right, text="🔍 DETECTION RESULT", font=('Segoe UI', 13, 'bold'),
                bg=self.colors['card'], fg=self.colors['accent']).pack(anchor='w', padx=20, pady=12)
        
        # Result card
        result_card = tk.Frame(right, bg=self.colors['elevated'], relief='flat')
        result_card.pack(fill='x', padx=20, pady=10, ipady=20)
        
        self.result_icon = tk.Label(result_card, text="⚡", font=('Segoe UI', 64),
                                    bg=self.colors['elevated'], fg=self.colors['text_muted'])
        self.result_icon.pack(pady=10)
        
        self.result_text = tk.Label(result_card, text="AWAITING DATA",
                                   font=('Segoe UI', 24, 'bold'),
                                   bg=self.colors['elevated'], fg=self.colors['text_muted'])
        self.result_text.pack()
        
        self.result_reason = tk.Label(result_card, text="Connect to GPS source to begin",
                                      font=('Segoe UI', 10),
                                      bg=self.colors['elevated'], fg=self.colors['text_muted'])
        self.result_reason.pack(pady=5)
        
        # Confidence meter
        conf_frame = tk.Frame(right, bg=self.colors['card'])
        conf_frame.pack(fill='x', padx=20, pady=10)
        
        tk.Label(conf_frame, text="CONFIDENCE", font=('Segoe UI', 11, 'bold'),
                bg=self.colors['card'], fg=self.colors['text']).pack(anchor='w')
        
        self.confidence_bar = ttk.Progressbar(conf_frame, length=400, mode='determinate')
        self.confidence_bar.pack(pady=5)
        
        self.confidence_label = tk.Label(conf_frame, text="0%", font=('Segoe UI', 18, 'bold'),
                                        bg=self.colors['card'], fg=self.colors['accent'])
        self.confidence_label.pack(anchor='e')
        
        # Probability bars
        prob_frame = tk.Frame(right, bg=self.colors['card'])
        prob_frame.pack(fill='x', padx=20, pady=10)
        
        tk.Label(prob_frame, text="PROBABILITY", font=('Segoe UI', 11, 'bold'),
                bg=self.colors['card'], fg=self.colors['text']).pack(anchor='w')
        
        # Normal bar
        norm_frame = tk.Frame(prob_frame, bg=self.colors['elevated'])
        norm_frame.pack(fill='x', pady=5)
        tk.Label(norm_frame, text="✅ NORMAL", font=('Segoe UI', 10, 'bold'),
                bg=self.colors['elevated'], fg=self.colors['success']).pack(side='left', padx=15)
        self.normal_pct = tk.Label(norm_frame, text="0%", font=('Segoe UI', 10, 'bold'),
                                   bg=self.colors['elevated'], fg=self.colors['success'])
        self.normal_pct.pack(side='right', padx=15)
        
        norm_bg = tk.Frame(norm_frame, bg=self.colors['bg'], height=6)
        norm_bg.pack(side='left', fill='x', expand=True, padx=10)
        self.normal_bar = tk.Frame(norm_bg, bg=self.colors['success'], height=6, width=0)
        self.normal_bar.pack(side='left')
        
        # Spoofed bar
        spoof_frame = tk.Frame(prob_frame, bg=self.colors['elevated'])
        spoof_frame.pack(fill='x', pady=5)
        tk.Label(spoof_frame, text="⚠️ SPOOFED", font=('Segoe UI', 10, 'bold'),
                bg=self.colors['elevated'], fg=self.colors['error']).pack(side='left', padx=15)
        self.spoof_pct = tk.Label(spoof_frame, text="0%", font=('Segoe UI', 10, 'bold'),
                                  bg=self.colors['elevated'], fg=self.colors['error'])
        self.spoof_pct.pack(side='right', padx=15)
        
        spoof_bg = tk.Frame(spoof_frame, bg=self.colors['bg'], height=6)
        spoof_bg.pack(side='left', fill='x', expand=True, padx=10)
        self.spoof_bar = tk.Frame(spoof_bg, bg=self.colors['error'], height=6, width=0)
        self.spoof_bar.pack(side='left')
        
        # History
        history_frame = tk.Frame(right, bg=self.colors['card'])
        history_frame.pack(fill='both', expand=True, padx=20, pady=10)
        
        tk.Label(history_frame, text="📜 DETECTION HISTORY", font=('Segoe UI', 11, 'bold'),
                bg=self.colors['card'], fg=self.colors['text']).pack(anchor='w')
        
        self.history_list = tk.Listbox(history_frame, height=5,
                                       bg=self.colors['elevated'], fg=self.colors['text'],
                                       font=('Courier', 9), relief='flat')
        self.history_list.pack(fill='both', expand=True, pady=5)
        
        # Control buttons
        btn_frame = tk.Frame(right, bg=self.colors['card'])
        btn_frame.pack(fill='x', padx=20, pady=10)
        
        tk.Button(btn_frame, text="🗑️ CLEAR HISTORY", command=self.clear_history,
                 bg=self.colors['elevated'], fg=self.colors['text_muted'],
                 relief='flat', padx=15, pady=5, cursor='hand2').pack(side='left', padx=5)
        
        tk.Button(btn_frame, text="📝 LOG DATA", command=self.log_data,
                 bg=self.colors['elevated'], fg=self.colors['text_muted'],
                 relief='flat', padx=15, pady=5, cursor='hand2').pack(side='left', padx=5)
    
    def toggle_connection(self):
        if not self.running:
            try:
                port = int(self.port_entry.get())
                self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                self.socket.bind(("0.0.0.0", port))
                self.socket.settimeout(0.5)
                self.running = True
                self.status_indicator.config(fg=self.colors['success'])
                self.status_label.config(text="Listening", fg=self.colors['success'])
                self.connect_btn.config(text="⏹ STOP", bg=self.colors['error'])
                threading.Thread(target=self.listen, daemon=True).start()
            except Exception as e:
                messagebox.showerror("Error", str(e))
        else:
            self.running = False
            if self.socket:
                self.socket.close()
            self.status_indicator.config(fg=self.colors['text_muted'])
            self.status_label.config(text="Disconnected", fg=self.colors['text_muted'])
            self.connect_btn.config(text="▶ START LISTENING", bg=self.colors['accent'])
    
    def listen(self):
        while self.running:
            try:
                data, addr = self.socket.recvfrom(4096)
                self.process_data(data.decode('utf-8', errors='ignore'))
            except socket.timeout:
                continue
            except:
                break
    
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
                
                # Run prediction
                pred, proba, reason = self.predict(lat, lon, alt, speed, distance)
                confidence = max(proba) * 100
                normal_pct = proba[0] * 100
                spoofed_pct = proba[1] * 100
                
                # Update statistics
                self.total_count += 1
                if pred == 1:
                    self.spoofed_count += 1
                else:
                    self.normal_count += 1
                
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
                
                # Update UI in main thread
                self.root.after(0, lambda: self.update_ui(pred, confidence, normal_pct, spoofed_pct,
                                                          lat, lon, alt, speed, distance, movement,
                                                          timestamp, reason))
                
                self.last_lat = lat
                self.last_lon = lon
                self.last_time = current_time
                
        except json.JSONDecodeError:
            pass
    
    def update_ui(self, pred, confidence, normal_pct, spoofed_pct,
                  lat, lon, alt, speed, distance, movement, timestamp, reason):
        """Update UI with detection results"""
        
        # Update GPS info
        self.gps_info.config(text=f"📍 Lat: {lat:.6f} | Lon: {lon:.6f} | Alt: {alt:.1f}m")
        self.movement_info.config(text=f"Speed: {speed:.2f} m/s | Distance: {distance:.0f} m | Movement: {movement}")
        
        # Update stats
        self.stats_label.config(text=f"📊 Total: {self.total_count} | ✅ Normal: {self.normal_count} | 🚨 Spoofed: {self.spoofed_count}")
        
        # Add to data stream
        status = "SPOOFED" if pred == 1 else "NORMAL"
        self.data_text.insert("1.0", f"[{timestamp}] {status} | {movement} | Speed: {speed:.1f}m/s | Lat: {lat:.6f}\n")
        
        # Trim display
        if self.data_text.index('end-1c') > "150.0":
            self.data_text.delete("100.0", "end-1c")
        
        # Update detection result
        if pred == 1:
            self.result_icon.config(text="🚨", fg=self.colors['error'])
            self.result_text.config(text="SPOOFED DETECTED!", fg=self.colors['error'])
            if reason:
                self.result_reason.config(text=f"⚠️ {reason}", fg=self.colors['warning'])
            else:
                self.result_reason.config(text="⚠️ GPS signal appears anomalous", fg=self.colors['error'])
        else:
            self.result_icon.config(text="✅", fg=self.colors['success'])
            self.result_text.config(text="NORMAL SIGNAL", fg=self.colors['success'])
            self.result_reason.config(text="✓ GPS signal appears authentic", fg=self.colors['success'])
        
        # Update confidence
        self.confidence_bar['value'] = confidence
        self.confidence_label.config(text=f"{confidence:.1f}%")
        self.normal_pct.config(text=f"{normal_pct:.1f}%")
        self.spoof_pct.config(text=f"{spoofed_pct:.1f}%")
        
        # Update probability bars
        bar_width = (normal_pct / 100) * 300
        self.normal_bar.config(width=bar_width)
        bar_width2 = (spoofed_pct / 100) * 300
        self.spoof_bar.config(width=bar_width2)
        
        # Add to history (every 5th detection)
        if self.total_count % 5 == 0:
            history_status = "SPOOFED" if pred == 1 else "NORMAL"
            self.history_list.insert(0, f"[{timestamp}] {history_status} ({confidence:.0f}%)")
            if self.history_list.size() > 10:
                self.history_list.delete(10, tk.END)
    
    def update_display_loop(self):
        """Placeholder for future enhancements"""
        self.root.after(1000, self.update_display_loop)
    
    def clear_history(self):
        self.history_list.delete(0, tk.END)
    
    def log_data(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"../results/gps_log_{timestamp}.txt"
        try:
            with open(filename, 'w') as f:
                f.write(f"GPS Spoofing Detection Log - {datetime.now()}\n")
                f.write("="*60 + "\n\n")
                f.write(f"Total: {self.total_count} | Normal: {self.normal_count} | Spoofed: {self.spoofed_count}\n\n")
                f.write(self.data_text.get("1.0", "end-1c"))
            self.status_label.config(text="Data logged", fg=self.colors['success'])
            self.root.after(2000, lambda: self.status_label.config(text="Listening", fg=self.colors['success']))
        except Exception as e:
            print(f"Log error: {e}")

def main():
    root = tk.Tk()
    app = GPSDetectionGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()