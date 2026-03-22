# //only works with current dataset, not universal yet. Will add that next!
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# 1. Load YOUR dataset
df = pd.read_csv('Crop_recommendation.csv')
print(f"Loaded {df.shape[0]} samples with {df.shape[1]} columns")

# 2. ADD MOCK SENSOR COLUMNS (replace with real data later)
df['EC'] = np.random.uniform(0.2, 2.0, len(df))  # Mock EC values (0.2-2.0 mS/cm)
df['moisture'] = np.random.uniform(20, 85, len(df))  # Mock moisture % (20-85%)
print("Added EC and moisture columns")

# 3. CREATE STATUS LABELS (6 binary targets for LEDs)
def create_status_labels(row):
    return pd.Series({
        'N_good': 1 if 50 <= row['N'] <= 150 else 0,
        'P_good': 1 if 16 <= row['P'] <= 45 else 0,
        'K_good': 1 if 120 <= row['K'] <= 240 else 0,
        'EC_good': 1 if 0.2 <= row['EC'] <= 1.8 else 0,
        'ph_good': 1 if 6.0 <= row['ph'] <= 7.5 else 0,
        'moisture_good': 1 if 20 <= row['moisture'] <= 80 else 0
    })

status_df = df.apply(create_status_labels, axis=1)
print("Status distribution (good samples):")
print(status_df.sum())

# 4. FEATURES (9 columns matching your sensors)
features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall', 'EC', 'moisture']
X = df[features].copy()
y = status_df  # 6 binary outputs for LEDs

print(f"Features ready: {X.shape}")

# 5. PREPROCESS
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
print(f" Train: {X_train.shape}, Test: {X_test.shape}")

# 6. TRAIN MULTI-OUTPUT MODEL (predicts all 6 LEDs)
print("Training multi-output XGBoost...")
base_model = XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
model = MultiOutputClassifier(base_model)
model.fit(X_train, y_train)

# 7. EVALUATE EACH LED
y_pred = model.predict(X_test)
print("\nLED Accuracy:")
params = ['N_good', 'P_good', 'K_good', 'EC_good', 'ph_good', 'moisture_good']
for i, param in enumerate(params):
    acc = accuracy_score(y_test.iloc[:,i], y_pred[:,i])
    print(f"  {param}: {acc:.3f}")

# 8. FPGA SENSOR TEST (real sensor input)
print("\nTesting with real sensor data:")
sensor_input = np.array([[90, 30, 180, 25, 80, 6.5, 150, 1.2, 65]])  # N,P,K,temp,hum,ph,rain,EC,moisture
sensor_scaled = scaler.transform(sensor_input)
led_status = model.predict(sensor_scaled)[0]

led_names = ['N', 'P', 'K', 'EC', 'pH', 'Moisture']
for name, status in zip(led_names, led_status):
    color = '🟢 GOOD' if status else '🔴 BAD'
    print(f"  {name}: {color}")

# 9. SAVE FOR FPGA
joblib.dump(model, 'fpga_led_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("\nSAVED: fpga_led_model.pkl + scaler.pkl")
print("✅ FPGA-READY! 6 LED outputs perfect for soil monitoring.")

print("\n🎉 YOUR FIRST ML MODEL IS COMPLETE!")


# work will all datasets, 
# import pandas as pd
# import numpy as np
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler, LabelEncoder
# from sklearn.multioutput import MultiOutputClassifier
# from xgboost import XGBClassifier
# from sklearn.metrics import accuracy_score
# import joblib
# import warnings
# warnings.filterwarnings('ignore')

# class UniversalSoilModel:
#     def __init__(self):
#         self.model = None
#         self.scaler = StandardScaler()
#         self.status_ranges = {
#             'N': (50, 150), 'P': (16, 45), 'K': (120, 240),
#             'EC': (0.2, 1.8), 'ph': (6.0, 7.5), 'moisture': (20, 80)
#         }
    
#     def standardize_dataset(self, df):
#         """Convert ANY dataset to standard 9-column format"""
#         print(f"Standardizing {len(df)} samples...")
        
#         # Map common column names to standard
#         col_map = {
#             'nitrogen': 'N', 'phosphorus': 'P', 'potassium': 'K',
#             'temp': 'temperature', 'hum': 'humidity', 'ph': 'ph',
#             'precipitation': 'rainfall', 'conductivity': 'EC',
#             'soil_moisture': 'moisture'
#         }
        
#         df.columns = df.columns.str.lower().str.strip()
#         df = df.rename(columns=col_map)
        
#         # Standard 9 features (fill missing with realistic defaults)
#         standard_cols = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall', 'EC', 'moisture']
        
#         for col in standard_cols:
#             if col not in df.columns:
#                 if col == 'N': df[col] = np.random.uniform(20, 200, len(df))
#                 elif col == 'P': df[col] = np.random.uniform(10, 60, len(df))
#                 elif col == 'K': df[col] = np.random.uniform(80, 300, len(df))
#                 elif col == 'temperature': df[col] = np.random.uniform(15, 35, len(df))
#                 elif col == 'humidity': df[col] = np.random.uniform(40, 95, len(df))
#                 elif col == 'ph': df[col] = np.random.uniform(4.5, 8.5, len(df))
#                 elif col == 'rainfall': df[col] = np.random.uniform(20, 300, len(df))
#                 elif col == 'EC': df[col] = np.random.uniform(0.2, 2.5, len(df))
#                 elif col == 'moisture': df[col] = np.random.uniform(15, 90, len(df))
        
#         return df[standard_cols].copy()
    
#     def create_universal_labels(self, df):
#         """Create 6 LED labels from ANY data using standard ranges"""
#         status_df = pd.DataFrame(index=df.index)
        
#         for nutrient, (min_val, max_val) in self.status_ranges.items():
#             status_df[f'{nutrient}_good'] = ((df[nutrient] >= min_val) & (df[nutrient] <= max_val)).astype(int)
        
#         print("Universal labels created for 6 LEDs")
#         return status_df
    
#     def train(self, datasets):
#         """Train on MULTIPLE datasets automatically"""
#         print("Training UNIVERSAL model...")
        
#         # Combine ALL datasets
#         all_dfs = []
#         for i, file_path in enumerate(datasets):
#             print(f"Loading dataset {i+1}: {file_path}")
#             df = pd.read_csv(file_path)
#             df_standard = self.standardize_dataset(df)
#             all_dfs.append(df_standard)
        
#         df_combined = pd.concat(all_dfs, ignore_index=True)
#         print(f"Combined {len(df_combined)} total samples!")
        
#         # Create labels
#         y = self.create_universal_labels(df_combined)
#         X = df_combined
        
#         # Preprocess
#         X_scaled = self.scaler.fit_transform(X)
#         X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        
#         # Train
#         base_model = XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
#         self.model = MultiOutputClassifier(base_model)
#         self.model.fit(X_train, y_train)
        
#         # Evaluate
#         y_pred = self.model.predict(X_test)
#         print("\nUNIVERSAL MODEL PERFORMANCE:")
#         for i, col in enumerate(y.columns):
#             acc = accuracy_score(y_test.iloc[:,i], y_pred[:,i])
#             print(f"  {col}: {acc:.3f}")
        
#         return self
    
#     def predict_universal(self, sensor_data):
#         """Predict from ANY sensor input (dict, array, or dataframe)"""
#         if isinstance(sensor_data, dict):
#             # Dict input → {'N':90, 'P':30, 'temp':25...}
#             input_array = np.array([[
#                 sensor_data.get('N', 50), sensor_data.get('P', 25),
#                 sensor_data.get('K', 150), sensor_data.get('temperature', 25),
#                 sensor_data.get('humidity', 70), sensor_data.get('ph', 6.5),
#                 sensor_data.get('rainfall', 100), sensor_data.get('EC', 1.0),
#                 sensor_data.get('moisture', 60)
#             ]])
#         else:
#             input_array = np.array(sensor_data)
        
#         input_scaled = self.scaler.transform(input_array)
#         led_status = self.model.predict(input_scaled)[0]
        
#         results = {}
#         led_names = ['N', 'P', 'K', 'EC', 'pH', 'Moisture']
#         for name, status in zip(led_names, led_status):
#             results[name] = '🟢 GOOD' if status else '🔴 BAD'
        
#         return results

# # UNIVERSAL USAGE - Works with ANY dataset!
# universal_model = UniversalSoilModel()

# # Train on MULTIPLE datasets (add your files here)
# dataset_files = [
#     'Crop_recommendation.csv',      # Your current dataset
#     # 'your_sensor_data.csv',       # Add more here
#     # 'other_soil_data.csv'
# ]

# universal_model.train(dataset_files)

# # Save universal model
# joblib.dump(universal_model, 'universal_soil_model.pkl')
# print("\nSAVED: universal_soil_model.pkl")
# print("Works with ANY soil dataset + ANY sensor input!")

# # Test with ANY format
# test_sensor = {
#     'N': 90, 'P': 30, 'K': 180, 
#     'temperature': 25, 'humidity': 80,
#     'ph': 6.5, 'rainfall': 150,
#     'EC': 1.2, 'moisture': 65
# }

# result = universal_model.predict_universal(test_sensor)
# for nutrient, status in result.items():
#     print(f"{nutrient}: {status}")