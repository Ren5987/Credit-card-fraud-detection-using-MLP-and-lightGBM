import nbformat as nbf
import os

def update_notebook():
    notebook_path = r'd:\start_with_new_data_sets_code(without outlier)\fraud_detection_lgbm.ipynb'
    if not os.path.exists(notebook_path):
        print(f"Error: Notebook not found at {notebook_path}")
        return

    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = nbf.read(f, as_version=4)

    # 1. Update Data Loading & Initial Preprocessing (Fit Encoders)
    # We fit and transform here. df will contain integers for category/gender.
    load_cell_content = [
        "print(\"Loading dataset...\")\n",
        "df = pd.read_csv(r'd:\\\\start_with_new_data_sets_code(without outlier)\\\\dataset.csv')\n",
        "\n",
        "# Select only requested features\n",
        "requested_features = [\"trans_date_trans_time\", \"amt\", \"category\", \"gender\", \"city_pop\", \"lat\", \"long\", \"merch_lat\", \"merch_long\"]\n",
        "df = df[requested_features + ['is_fraud']]\n",
        "\n",
        "# Date Conversion\n",
        "df['trans_date_trans_time'] = pd.to_datetime(df['trans_date_trans_time']).astype('int64') // 10**9\n",
        "\n",
        "from sklearn.preprocessing import LabelEncoder\n",
        "import joblib\n",
        "\n",
        "le_category = LabelEncoder()\n",
        "le_gender = LabelEncoder()\n",
        "\n",
        "df['category'] = le_category.fit_transform(df['category'])\n",
        "df['gender'] = le_gender.fit_transform(df['gender'])\n",
        "\n",
        "# Save encoders for standalone inference\n",
        "if not os.path.exists('saved_models'): \n",
        "    os.makedirs('saved_models')\n",
        "joblib.dump(le_category, 'saved_models/le_category.joblib')\n",
        "joblib.dump(le_gender, 'saved_models/le_gender.joblib')\n",
        "\n",
        "print(\"Data Loaded & Preprocessed with selected features. Integer categorical encoding applied.\")"
    ]

    # 2. Update Feature Engineering / Splitting (No .astype('category'))
    split_cell_content = [
        "# In this version, we utilize integer-encoded categories and explicitly tell LightGBM \n",
        "# which columns are categorical during fit. This avoids mapping issues for single-row inference.\n",
        "\n",
        "# Define Categories\n",
        "cat_cols = ['category', 'gender']\n",
        "\n",
        "# Split\n",
        "X = df.drop('is_fraud', axis=1)\n",
        "y = df['is_fraud']\n",
        "\n",
        "from sklearn.model_selection import train_test_split\n",
        "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n",
        "print(\"Data split complete.\")"
    ]

    # 3. Update Model Training (Explicitly pass categorical_feature)
    training_cell_content = [
        "import lightgbm as lgb\n",
        "from sklearn.metrics import classification_report\n",
        "import joblib\n",
        "import pickle\n",
        "\n",
        "print(\"Training LightGBM...\")\n",
        "model = lgb.LGBMClassifier(random_state=42)\n",
        "model.fit(X_train, y_train, categorical_feature=cat_cols)\n",
        "\n",
        "y_pred = model.predict(X_test)\n",
        "print(classification_report(y_test, y_pred))\n",
        "\n",
        "# Save model in both formats\n",
        "joblib.dump(model, 'saved_models/fraud_model.joblib')\n",
        "with open('saved_models/fraud_model.pkl', 'wb') as f:\n",
        "    pickle.dump(model, f)\n",
        "print(\"Model saved in saved_models/ folder.\")"
    ]

    # Sample prediction with raw data strings
    demo_cell_content = [
        "# Sample prediction with actual FRAUD data from the dataset\n",
        "sample_data_raw = pd.DataFrame([{\n",
        "    \"trans_date_trans_time\": \"2019-01-02 01:06:37\", \n",
        "    \"amt\": 281.06,                                 \n",
        "    \"category\": \"grocery_pos\",                      \n",
        "    \"gender\": \"M\",                                  \n",
        "    \"city_pop\": 885,                              \n",
        "    \"lat\": 35.9946,                                 \n",
        "    \"long\": -81.7266,                               \n",
        "    \"merch_lat\": 36.430124,                           \n",
        "    \"merch_long\": -81.179483                          \n",
        "}])\n",
        "\n",
        "print(\"Raw sample data (Confirmed Fraud Case):\")\n",
        "print(sample_data_raw)\n",
        "\n",
        "# Preprocessing for Inference\n",
        "inference_df = sample_data_raw.copy()\n",
        "\n",
        "# 1. Convert Date String to Unix Timestamp\n",
        "inference_df['trans_date_trans_time'] = pd.to_datetime(inference_df['trans_date_trans_time']).astype('int64') // 10**9\n",
        "\n",
        "# 2. Transform strings using fitted LabelEncoders (returns integers)\n",
        "inference_df['category'] = le_category.transform(inference_df['category'])\n",
        "inference_df['gender'] = le_gender.transform(inference_df['gender'])\n",
        "\n",
        "# Note: We do NOT use .astype('category') here. \n",
        "# Using plain integers is safe since the model knows these indices are categorical.\n",
        "\n",
        "# Prediction\n",
        "prediction = model.predict(inference_df)\n",
        "print(\"\\nPrediction status:\", \"Fraud\" if prediction[0] == 1 else \"Not Fraud\")"
    ]

    # Apply changes to cells
    # We'll identify cells by keywords
    for cell in nb.cells:
        if cell.cell_type == 'code':
            content = "".join(cell.source)
            if 'pd.read_csv' in content and 'requested_features' in content:
                cell.source = "".join(load_cell_content)
            elif 'df_resampled.drop' in content or 'In this version, we utilize integer-encoded categories' in content:
                cell.source = "".join(split_cell_content)
            elif 'lgb.LGBMClassifier' in content and 'model.fit' in content:
                cell.source = "".join(training_cell_content)
            elif 'sample_data_raw' in content or 'inference_df' in content:
                cell.source = "".join(demo_cell_content)

    with open(notebook_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print("Notebook updated successfully.")

if __name__ == "__main__":
    update_notebook()
