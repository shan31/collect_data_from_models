# from azureml.ai.monitoring import Collector

# def init():
#     global inputs_dc, prediction_dc
#     global model

#     # Load your model (standard step)
#     # model = joblib.load(...)

#     # 1. Collector for Input Data
#     inputs_dc = Collector(
#         model_name="fraud-detection-v1",
#         designation="inputs",
#         feature_names=['Pregnancies','PlasmaGlucose','DiastolicBloodPressure','TricepsThickness','SerumInsulin','BMI','DiabetesPedigree','Age'] # Optional, helps with readability later
#     )

#     # 2. Collector for Prediction Data
#     prediction_dc = Collector(
#         model_name="fraud-detection-v1",
#         designation="predictions",
#         feature_names=["Diabetic"]
#     )
    
#     print("Collectors initialized")

# import logging

# def run(data):
#     # 1. Capture Input safely
#     try:
#         inputs_dc.collect(data)
#     except Exception as e:
#         # Log the error but keep going!
#         logging.warning(f"Failed to collect input data: {e}")

#     # 2. Run the Model
#     result = model.predict(data)

#     # 3. Capture Output safely
#     try:
#         prediction_dc.collect(result)
#     except Exception as e:
#         logging.warning(f"Failed to collect prediction data: {e}")

#     return result


import os
import logging
import json
import joblib
import pandas as pd
from azureml.ai.monitoring import Collector

def init():
    global model, inputs_collector, outputs_collector

    # 1. Initialize Data Collectors
    inputs_collector = Collector(name='model_inputs')
    outputs_collector = Collector(name='model_outputs')

    # 2. Load the Model
    # Azure mounts your model files to the path in environment variable AZUREML_MODEL_DIR
    model_path = os.path.join(os.getenv("AZUREML_MODEL_DIR"), "model/my_model.pkl")
    
    # Load the model into the global variable so run() can see it
    model = joblib.load(model_path)
    logging.info("Model loaded successfully")

def run(raw_data):
    logging.info("Request received")
    
    # 1. Parse Input
    json_data = json.loads(raw_data)
    
    # Convert JSON to a format your model understands (e.g., Pandas DataFrame)
    # This assumes your client sends data like: {"data": [[1, 2, 3], [4, 5, 6]]}
    input_df = pd.DataFrame(json_data["data"])
    
    # 2. Collect Inputs (Monitoring)
    context = inputs_collector.collect(input_df)

    # 3. Generate Prediction (This replaces your placeholder)
    # model.predict returns a numpy array, which we store in 'predictions'
    predictions = model.predict(input_df)

    # 4. Format the Result
    # Important: Convert numpy array to a standard Python list so it can be turned into JSON
    # 1. Make the prediction
    result = model.predict(input_df)

    # 2. Convert result to DataFrame for the Collector
    # We create a DataFrame. If you have specific class names, use columns=['class_name']
    output_df = pd.DataFrame(result, columns=['prediction']) 

    # 3. Collect the DataFrame (Not the list!)
    try:
        # Pass the DataFrame here
        outputs_collector.collect(output_df) 
    except Exception as e:
        print(f"Collection Error: {e}")

    # 4. Return the original list to the user (API expects JSON/List, not DataFrame)
    return result.tolist()