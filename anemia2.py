import cv2
import numpy as np
from datetime import datetime
import json
import mediapipe as mp

class EnhancedAnemiaScanner:
    """Enhanced Anemia Scanner with modern OpenCV UI"""
    
    def __init__(self):
        self.cap = None
        
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_draw = mp.solutions.drawing_utils
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5
        )
        
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5
        )
        
        self.thresholds = {
            'palm': {
                'healthy_red_ratio': 0.35,
                'anemic_red_ratio': 0.28,
                'saturation_min': 20,
                'redness_index_min': 0.08,
            },
            'nail': {
                'healthy_pink_score': 25,
                'anemic_pink_score': 10,
                'whiteness_threshold': 210,
                'redness_index_min': 0.06,
            },
            'conjunctiva': {
                'healthy_red_ratio': 0.38,
                'anemic_red_ratio': 0.30,
                'red_channel_min': 160,
                'pallor_threshold': 0.40,
            }
        }
        
        self.results_log = []
        self.PALM_CENTER_LANDMARKS = [0, 5, 9, 13, 17]
        self.FINGERTIP_LANDMARKS = [4, 8, 12, 16, 20]
        self.LOWER_EYELID_LANDMARKS = [145, 146, 147, 148, 149, 150, 151, 152, 
                                      374, 375, 376, 377, 378, 379, 380, 381]
        
        # UI Colors
        self.colors = {
            'bg': (20, 20, 30),
            'panel': (35, 35, 50),
            'primary': (0, 200, 255),
            'success': (0, 255, 150),
            'warning': (255, 180, 0),
            'danger': (255, 60, 80),
            'text': (255, 255, 255),
            'text_dim': (180, 180, 200)
        }
    
    def draw_modern_ui_background(self, frame, h, w):
        """Draw modern gradient background"""
        overlay = frame.copy()
        
        # Gradient effect
        for i in range(h):
            alpha = i / h
            color = tuple(int(self.colors['bg'][j] * (1 - alpha * 0.3)) for j in range(3))
            cv2.line(overlay, (0, i), (w, i), color, 1)
        
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        return frame
    
    def draw_modern_panel(self, frame, x, y, width, height, title="", color=None):
        """Draw a modern panel with rounded corners"""
        if color is None:
            color = self.colors['panel']
        
        # Semi-transparent panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + width, y + height), color, -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        
        # Border
        cv2.rectangle(frame, (x, y), (x + width, y + height), self.colors['primary'], 2)
        
        # Title bar
        if title:
            title_h = 40
            cv2.rectangle(frame, (x, y), (x + width, y + title_h), self.colors['primary'], -1)
            cv2.putText(frame, title, (x + 15, y + 27), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['bg'], 2)
    
    def draw_progress_bar(self, frame, x, y, width, progress, label=""):
        """Draw modern progress bar"""
        height = 25
        
        # Background
        cv2.rectangle(frame, (x, y), (x + width, y + height), (40, 40, 50), -1)
        cv2.rectangle(frame, (x, y), (x + width, y + height), self.colors['primary'], 1)
        
        # Progress
        fill_width = int(width * progress)
        if fill_width > 0:
            cv2.rectangle(frame, (x + 2, y + 2), 
                         (x + fill_width - 2, y + height - 2), 
                         self.colors['success'], -1)
        
        # Label
        if label:
            text = f"{label} {int(progress * 100)}%"
            cv2.putText(frame, text, (x + 10, y + 18), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)
    
    def extract_palm_region(self, frame, hand_landmarks, image_shape):
        """Extract palm region (unchanged logic)"""
        try:
            h, w, _ = image_shape
            palm_points = []
            for idx in self.PALM_CENTER_LANDMARKS:
                landmark = hand_landmarks.landmark[idx]
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                palm_points.append((x, y))
            
            xs = [p[0] for p in palm_points]
            ys = [p[1] for p in palm_points]
            
            x_min, x_max = max(0, min(xs)), min(w, max(xs))
            y_min, y_max = max(0, min(ys)), min(h, max(ys))
            
            margin = 15
            x_min = max(0, x_min - margin)
            y_min = max(0, y_min - margin)
            x_max = min(w, x_max + margin)
            y_max = min(h, y_max + margin)
            
            if x_max <= x_min or y_max <= y_min:
                return None, None
                
            roi = frame[y_min:y_max, x_min:x_max]
            
            if roi.size == 0 or roi.shape[0] < 20 or roi.shape[1] < 20:
                return None, None
            
            return roi, (x_min, y_min, x_max, y_max)
        except Exception as e:
            return None, None
    
    def extract_nail_regions(self, frame, hand_landmarks, image_shape):
        """Extract nail regions (unchanged logic)"""
        try:
            h, w, _ = image_shape
            nail_rois = []
            nail_coords = []
            
            for tip_idx in self.FINGERTIP_LANDMARKS:
                landmark = hand_landmarks.landmark[tip_idx]
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                
                nail_size = 15
                x1 = max(0, x - nail_size)
                y1 = max(0, y - nail_size)
                x2 = min(w, x + nail_size)
                y2 = min(h, y + nail_size)
                
                if x2 <= x1 or y2 <= y1:
                    continue
                    
                nail_roi = frame[y1:y2, x1:x2]
                
                if nail_roi.size > 0 and nail_roi.shape[0] > 5 and nail_roi.shape[1] > 5:
                    nail_rois.append(nail_roi)
                    nail_coords.append((x1, y1, x2, y2))
            
            if len(nail_rois) < 2:
                return None, None
            
            combined_roi = np.vstack([cv2.resize(roi, (30, 30)) for roi in nail_rois[:3]])
            return combined_roi, nail_coords
        except Exception as e:
            return None, None
    
    def extract_conjunctiva_region(self, frame, face_landmarks, image_shape):
        """Extract conjunctiva region (unchanged logic)"""
        try:
            h, w, _ = image_shape
            
            eyelid_points = []
            for idx in self.LOWER_EYELID_LANDMARKS:
                if idx < len(face_landmarks.landmark):
                    landmark = face_landmarks.landmark[idx]
                    x = int(landmark.x * w)
                    y = int(landmark.y * h)
                    eyelid_points.append((x, y))
            
            if len(eyelid_points) < 6:
                return None, None
            
            xs = [p[0] for p in eyelid_points]
            ys = [p[1] for p in eyelid_points]
            
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            
            margin = 3
            x_min = max(0, x_min - margin)
            y_min = max(0, y_min - margin)
            x_max = min(w, x_max + margin)
            y_max = min(h, y_max + margin)
            
            if x_max <= x_min or y_max <= y_min:
                return None, None
                
            roi = frame[y_min:y_max, x_min:x_max]
            
            if roi.size == 0 or roi.shape[0] < 5 or roi.shape[1] < 5:
                return None, None
            
            return roi, (x_min, y_min, x_max, y_max)
        except Exception as e:
            return None, None
    
    def advanced_color_analysis(self, roi):
        """Color analysis (unchanged)"""
        try:
            if roi.size == 0:
                return self.get_default_analysis()
            
            b, g, r = cv2.split(roi)
            r_mean, r_std = np.mean(r), np.std(r)
            g_mean, g_std = np.mean(g), np.std(g)
            b_mean, b_std = np.mean(b), np.std(b)
            
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            h, s, v = cv2.split(hsv)
            s_mean = np.mean(s)
            v_mean = np.mean(v)
            
            total = r_mean + g_mean + b_mean + 1e-6
            red_ratio = r_mean / total
            redness_index = (r_mean - g_mean) / (r_mean + g_mean + 1e-6)
            pallor_index = (255 - r_mean) / 255.0
            pink_score = r_mean - g_mean
            color_variance = np.mean([r_std, g_std, b_std])
            
            return {
                'rgb': (r_mean, g_mean, b_mean),
                'saturation': s_mean,
                'brightness': v_mean,
                'red_ratio': red_ratio,
                'redness_index': redness_index,
                'pallor_index': pallor_index,
                'pink_score': pink_score,
                'color_variance': color_variance,
                'valid_analysis': True
            }
        except Exception as e:
            return self.get_default_analysis()
    
    def get_default_analysis(self):
        return {
            'rgb': (128, 128, 128),
            'saturation': 50,
            'brightness': 128,
            'red_ratio': 0.33,
            'redness_index': 0.0,
            'pallor_index': 0.5,
            'pink_score': 0,
            'color_variance': 0,
            'valid_analysis': False
        }
    
    def assess_palm_with_ml(self, analysis):
        """Palm assessment (unchanged)"""
        try:
            if not analysis.get('valid_analysis', True):
                return 0, ["Invalid analysis"], 0.1
                
            score = 0
            warnings = []
            
            if analysis['red_ratio'] < self.thresholds['palm']['anemic_red_ratio']:
                score += 1.5
                warnings.append("Mild palm pallor")
            elif analysis['red_ratio'] < self.thresholds['palm']['healthy_red_ratio']:
                score += 0.5
                warnings.append("Slight color reduction")
            
            if analysis['saturation'] < self.thresholds['palm']['saturation_min']:
                score += 0.5
                warnings.append("Moderate saturation")
            
            confidence = max(0.5, 1.0 - (analysis['color_variance'] / 100.0))
            
            return min(score, 5), warnings, confidence
        except Exception as e:
            return 0, ["Assessment error"], 0.1
    
    def assess_nail_with_ml(self, analysis):
        """Nail assessment (unchanged)"""
        try:
            if not analysis.get('valid_analysis', True):
                return 0, ["Invalid analysis"], 0.1
                
            score = 0
            warnings = []
            
            if analysis['pink_score'] < self.thresholds['nail']['anemic_pink_score']:
                score += 1.5
                warnings.append("Pale nail beds")
            elif analysis['pink_score'] < self.thresholds['nail']['healthy_pink_score']:
                score += 0.5
                warnings.append("Slight nail pallor")
            
            confidence = 0.7 if analysis['color_variance'] < 30 else 0.5
            
            return min(score, 5), warnings, confidence
        except Exception as e:
            return 0, ["Assessment error"], 0.1
    
    def assess_conjunctiva_with_ml(self, analysis):
        """Conjunctiva assessment (unchanged)"""
        try:
            if not analysis.get('valid_analysis', True):
                return 0, ["Invalid analysis"], 0.1
                
            score = 0
            warnings = []
            
            if analysis['red_ratio'] < self.thresholds['conjunctiva']['anemic_red_ratio']:
                score += 2.0
                warnings.append("Mild conjunctival pallor")
            elif analysis['red_ratio'] < self.thresholds['conjunctiva']['healthy_red_ratio']:
                score += 1.0
                warnings.append("Slight eye pallor")
            
            confidence = 0.8
            return min(score, 5), warnings, confidence
        except Exception as e:
            return 0, ["Assessment error"], 0.1
    
    def combined_ml_assessment(self, results):
        """Combined assessment (unchanged)"""
        try:
            total_score = 0
            all_warnings = []
            scan_count = 0
            
            for scan_type, data in results.items():
                if data is not None:
                    score = data['risk_score']
                    total_score += score
                    all_warnings.extend(data['warnings'])
                    scan_count += 1
            
            if scan_count == 0:
                return None
            
            avg_score = total_score / scan_count
            
            if avg_score >= 2.5:
                risk_level = "MODERATE"
                recommendation = "Consider medical check-up"
                color = self.colors['warning']
            elif avg_score >= 1.0:
                risk_level = "LOW"
                recommendation = "Monitor nutrition"
                color = self.colors['primary']
            else:
                risk_level = "MINIMAL" 
                recommendation = "Indicators normal"
                color = self.colors['success']
            
            assessment = {
                'risk_level': risk_level,
                'avg_score': round(avg_score, 2),
                'weighted_score': round(avg_score, 2),
                'confidence': 0.7,
                'scans_completed': scan_count,
                'warnings': list(set(all_warnings)),
                'recommendation': recommendation,
                'color': color,
                'results': results
            }
            
            return assessment
            
        except Exception as e:
            return None

    def visualize_combined(self, frame, assessment):
        """Enhanced combined results visualization"""
        h, w = frame.shape[:2]
        
        # Create modern results panel
        panel = np.zeros((600, w, 3), dtype=np.uint8)
        panel[:] = self.colors['bg']
        
        # Main title panel
        self.draw_modern_panel(panel, 20, 20, w - 40, 80, "ANEMIA SCREENING RESULTS")
        
        # Risk level with color coding
        risk = assessment['risk_level']
        color = assessment['color']
        
        cv2.putText(panel, f"RISK LEVEL: {risk}", (50, 140),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
        
        # Score visualization
        score_y = 200
        cv2.putText(panel, "ASSESSMENT SCORES:", (50, score_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['primary'], 2)
        
        score_y += 40
        cv2.putText(panel, f"Average Score: {assessment['avg_score']:.2f} / 5.0", 
                   (70, score_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text'], 1)
        
        score_y += 30
        cv2.putText(panel, f"Scans Completed: {assessment['scans_completed']} / 3", 
                   (70, score_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text_dim'], 1)
        
        # Progress bar for score
        score_y += 40
        self.draw_progress_bar(panel, 70, score_y, w - 140, 
                             assessment['avg_score'] / 5.0, "Health Score")
        
        # Key findings
        findings_y = score_y + 60
        cv2.putText(panel, "KEY FINDINGS:", (50, findings_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['primary'], 2)
        
        findings_y += 35
        if assessment['warnings']:
            for i, warning in enumerate(assessment['warnings'][:4]):
                cv2.putText(panel, f"• {warning}", (70, findings_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)
                findings_y += 30
        else:
            cv2.putText(panel, "• No significant concerns detected", (70, findings_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['success'], 1)
        
        # Recommendation box
        rec_y = findings_y + 40
        self.draw_modern_panel(panel, 40, rec_y, w - 80, 100, "RECOMMENDATION")
        
        rec_text_y = rec_y + 60
        cv2.putText(panel, assessment['recommendation'], (60, rec_text_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text'], 1)
        
        result = np.vstack([frame, panel])
        return result

    def run_scanner(self):
        """Main scanning loop with enhanced UI"""
        print("=" * 60)
        print("ENHANCED ANEMIA SCANNER v2.0")
        print("=" * 60)
        
        self.cap = cv2.VideoCapture(2)
        if not self.cap.isOpened():
            print("❌ Camera not found!")
            return
        
        print("✅ Camera ready")
        print("\nCONTROLS:")
        print("SPACE - Capture scan | C - View results | R - Reset | Q - Quit")
        print("=" * 60)
        
        results = {'palm': None, 'nail': None, 'conjunctiva': None}
        scan_sequence = ['palm', 'nail', 'conjunctiva']
        current_index = 0
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            mode = scan_sequence[current_index]
            display = frame.copy()
            
            roi = None
            coords = None
            
            # Mode-specific detection
            if mode == 'palm':
                hand_results = self.hands.process(rgb_frame)
                if hand_results.multi_hand_landmarks:
                    hand_landmarks = hand_results.multi_hand_landmarks[0]
                    self.mp_draw.draw_landmarks(display, hand_landmarks, 
                                               self.mp_hands.HAND_CONNECTIONS)
                    roi, coords = self.extract_palm_region(frame, hand_landmarks, frame.shape)
            
            elif mode == 'nail':
                hand_results = self.hands.process(rgb_frame)
                if hand_results.multi_hand_landmarks:
                    hand_landmarks = hand_results.multi_hand_landmarks[0]
                    self.mp_draw.draw_landmarks(display, hand_landmarks, 
                                               self.mp_hands.HAND_CONNECTIONS)
                    roi, coords = self.extract_nail_regions(frame, hand_landmarks, frame.shape)
            
            elif mode == 'conjunctiva':
                face_results = self.face_mesh.process(rgb_frame)
                if face_results.multi_face_landmarks:
                    face_landmarks = face_results.multi_face_landmarks[0]
                    for idx in [145, 155, 159, 386, 374, 380]:
                        if idx < len(face_landmarks.landmark):
                            lm = face_landmarks.landmark[idx]
                            x = int(lm.x * w)
                            y = int(lm.y * h)
                            cv2.circle(display, (x, y), 3, self.colors['success'], -1)
                    roi, coords = self.extract_conjunctiva_region(frame, face_landmarks, frame.shape)
            
            # Draw modern UI overlay
            self.draw_modern_panel(display, 20, 20, w - 40, 120, 
                                 f"SCAN {current_index + 1}/3: {mode.upper()}")
            
            if roi is not None:
                if isinstance(coords, list):
                    for c in coords:
                        cv2.rectangle(display, (c[0], c[1]), (c[2], c[3]), 
                                    self.colors['success'], 2)
                else:
                    cv2.rectangle(display, (coords[0], coords[1]), (coords[2], coords[3]), 
                                self.colors['success'], 2)
                
                cv2.putText(display, "✓ DETECTED - PRESS SPACE", (40, 110),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['success'], 2)
            else:
                cv2.putText(display, f"Position {mode} in frame", (40, 110),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['danger'], 2)
            
            # Status indicators
            status_y = h - 120
            self.draw_modern_panel(display, 20, status_y, 250, 100, "SCAN STATUS")
            
            scan_names = ["Palm", "Nail", "Eyes"]
            for i, name in enumerate(scan_names):
                y_pos = status_y + 35 + (i * 25)
                status = "✓" if results[scan_sequence[i]] else "○"
                color = self.colors['success'] if results[scan_sequence[i]] else self.colors['text_dim']
                cv2.putText(display, f"{status} {name}", (35, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            cv2.imshow('Enhanced Anemia Scanner', display)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            
            elif key == ord(' ') and roi is not None:
                print(f"\n🔬 Analyzing {mode}...")
                
                try:
                    analysis = self.advanced_color_analysis(roi)
                    
                    if mode == 'palm':
                        score, warnings, confidence = self.assess_palm_with_ml(analysis)
                    elif mode == 'nail':
                        score, warnings, confidence = self.assess_nail_with_ml(analysis)
                    elif mode == 'conjunctiva':
                        score, warnings, confidence = self.assess_conjunctiva_with_ml(analysis)
                    
                    results[mode] = {
                        'analysis': analysis,
                        'risk_score': score,
                        'warnings': warnings,
                        'confidence': confidence,
                    }
                    
                    print(f"✅ {mode.capitalize()}: Score={score:.1f}/5")
                    
                    if current_index < len(scan_sequence) - 1:
                        current_index += 1
                    else:
                        print("\n✅ All scans completed! Press 'C' for results.")
                        
                except Exception as e:
                    print(f"❌ Error: {e}")
            
            elif key == ord('c'):
                assessment = self.combined_ml_assessment(results)
                
                if assessment:
                    combined_viz = self.visualize_combined(frame, assessment)
                    cv2.imshow('Results', combined_viz)
                    cv2.waitKey(0)
                    cv2.destroyWindow('Results')
                else:
                    print("❌ No valid scans!")
            
            elif key == ord('r'):
                results = {'palm': None, 'nail': None, 'conjunctiva': None}
                current_index = 0
                print("\n🔄 Scanner reset")
        
        self.cap.release()
        cv2.destroyAllWindows()


def run_anemia_scanner():
    """Entry point for anemia scanner"""
    try:
        scanner = EnhancedAnemiaScanner()
        scanner.run_scanner()
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    run_anemia_scanner()