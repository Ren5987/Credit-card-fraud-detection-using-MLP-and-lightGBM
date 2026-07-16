import numpy as np
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import tensorflow as tf
import tensorflow.keras.backend as K
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import regularizers

def f1_metric(y_true, y_pred):
    y_true = K.cast(y_true, 'float32')
    y_pred = K.cast(y_pred, 'float32')
    true_positives = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    possible_positives = K.sum(K.round(K.clip(y_true, 0, 1)))
    predicted_positives = K.sum(K.round(K.clip(y_pred, 0, 1)))
    precision = true_positives / (predicted_positives + K.epsilon())
    recall = true_positives / (possible_positives + K.epsilon())
    f1_val = 2*(precision*recall)/(precision+recall+K.epsilon())
    return f1_val

def verify_pipeline():
    print("1. Loading Data...")
    try:
        df = pd.read_csv('dataset.csv')
    except FileNotFoundError:
        print("   Error: dataset.csv not found!")
        return

    print("2. Feature Engineering...")
    df['trans_date_trans_time'] = pd.to_datetime(df['trans_date_trans_time'])
    df['hour'] = df['trans_date_trans_time'].dt.hour
    df['day_of_week'] = df['trans_date_trans_time'].dt.dayofweek
    df['month'] = df['trans_date_trans_time'].dt.month
    df['amount_per_pop'] = df['amt'] / (df['city_pop'] + 1)
    df['log_amount'] = np.log1p(df['amt'])
    df['distance'] = np.sqrt((df['lat'] - df['merch_lat'])**2 + (df['long'] - df['merch_long'])**2)

    drop_cols = ['Unnamed: 0', 'trans_date_trans_time', 'first', 'last', 'street', 
                 'city', 'state', 'zip', 'dob', 'job', 'trans_num', 'cc_num', 
                 'merchant', 'lat', 'long', 'merch_lat', 'merch_long', 'unix_time']
    df = df.drop(columns=[col for col in drop_cols if col in df.columns])

    encoders = {}
    cat_cols = ['category', 'gender']
    for col in cat_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            encoders[col] = le

    print("3. Cleaning & Balancing...")
    Q1 = df['amt'].quantile(0.25)
    Q3 = df['amt'].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df_clean = df[(df['amt'] >= lower) & (df['amt'] <= upper)]

    fraud = df_clean[df_clean['is_fraud'] == 1]
    non_fraud = df_clean[df_clean['is_fraud'] == 0]
    
    TARGET = 1000
    if len(fraud) < TARGET:
        fraud_bal = fraud.sample(TARGET, replace=True, random_state=42)
    else:
        fraud_bal = fraud.sample(TARGET, replace=False, random_state=42)
    non_fraud_bal = non_fraud.sample(TARGET, replace=False, random_state=42)
    
    df_bal = pd.concat([fraud_bal, non_fraud_bal], axis=0)
    df_bal = df_bal.sample(frac=1, random_state=42).reset_index(drop=True)

    print("5. Normalization...")
    X = df_bal.drop('is_fraud', axis=1)
    y = df_bal['is_fraud']
    feature_names = X.columns.tolist() # Save for inference
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("6. Training with F1 Metric...")
    model = Sequential([
        Dense(16, activation='relu', input_shape=(X_train_scaled.shape[1],)),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy', f1_metric])
    history = model.fit(X_train_scaled, y_train, epochs=1, verbose=0)
    
    if 'f1_metric' in history.history:
        print(f"   F1 Metric recorded: {history.history['f1_metric'][0]:.4f}")
    else:
        print("   Error: F1 Metric not found in history!")

    print("7. Saving Artifacts...")
    model.save('fraud_model_verify.keras')
    with open('scaler_verify.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    with open('encoders_verify.pkl', 'wb') as f:
        pickle.dump(encoders, f)
    with open('features_verify.pkl', 'wb') as f:
        pickle.dump(feature_names, f)
    print("   Artifacts saved.")

    print("8. Testing Inference Logic...")
    
    def predict_fraud_mock(data, loaded_model, loaded_scaler, loaded_encoders, loaded_features):
        try:
            input_df = pd.DataFrame([data])
            input_df['trans_date_trans_time'] = pd.to_datetime(input_df['trans_date_trans_time'])
            input_df['hour'] = input_df['trans_date_trans_time'].dt.hour
            input_df['day_of_week'] = input_df['trans_date_trans_time'].dt.dayofweek
            input_df['month'] = input_df['trans_date_trans_time'].dt.month
            input_df['amount_per_pop'] = input_df['amt'] / (input_df['city_pop'] + 1)
            input_df['log_amount'] = np.log1p(input_df['amt'])
            input_df['distance'] = np.sqrt((input_df['lat'] - input_df['merch_lat'])**2 + 
                                         (input_df['long'] - input_df['merch_long'])**2)
            
            for col in ['category', 'gender']:
                if col in loaded_encoders:
                    le = loaded_encoders[col]
                    input_df[col] = input_df[col].map(lambda s: s if s in le.classes_ else le.classes_[0])
                    input_df[col] = le.transform(input_df[col])
            
            input_df = input_df[loaded_features]
            input_scaled = loaded_scaler.transform(input_df)
            prob = loaded_model.predict(input_scaled, verbose=0)[0][0]
            return prob
        except Exception as e:
            return str(e)

    # Mock Input
    test_input = {
        "trans_date_trans_time": "2020-06-21 12:14:25",
        "amt": 500.00,
        "category": "grocery_pos",
        "gender": "M",
        "city_pop": 50000,
        "lat": 40.7128, "long": -74.0060,
        "merch_lat": 41.7128, "merch_long": -75.0060
    }
    
    # Reload artifacts to verify saving worked
    loaded_model = tf.keras.models.load_model('fraud_model_verify.keras', custom_objects={'f1_metric': f1_metric})
    
    with open('scaler_verify.pkl', 'rb') as f:
        loaded_scaler = pickle.load(f)
    with open('encoders_verify.pkl', 'rb') as f:
        loaded_encoders = pickle.load(f)
    with open('features_verify.pkl', 'rb') as f:
        loaded_features = pickle.load(f)
        
    prob = predict_fraud_mock(test_input, loaded_model, loaded_scaler, loaded_encoders, loaded_features)
    print(f"   Inference output probability: {prob}")
    
    if isinstance(prob, (float, np.float32, np.float64)):
        print("   Inference Verification SUCCESS")
    else:
        print(f"   Inference Verification FAILED: {prob}")

if __name__ == "__main__":
    verify_pipeline()
