from fastapi import FastAPI
from pydantic import BaseModel , Field
from keras.models import load_model
import pandas as pd
from collections import defaultdict
import numpy as np
import joblib
import yaml

app = FastAPI(
    title="Football Team Support"
)

from pydantic import BaseModel, Field, ConfigDict

class DataValidate(BaseModel):

    model_config = ConfigDict(extra="forbid")

    attacking_preference: int = Field(gt=0, le=5)
    possession_preference: int = Field(gt=0, le=5)
    defensive_preference: int = Field(gt=0, le=5)
    counterattacking_preference: int = Field(gt=0, le=5)
    tactical_flexibility_preference: int = Field(gt=0, le=5)

    history_importance: int = Field(gt=0, le=5)
    fan_culture_importance: int = Field(gt=0, le=5)
    community_importance: int = Field(gt=0, le=5)
    global_recognition_importance: int = Field(gt=0, le=5)
    youth_development_importance: int = Field(gt=0, le=5)

    financial_ambition_preference: int = Field(gt=0, le=5)
    underdog_preference: int = Field(gt=0, le=5)
    winning_importance: int = Field(gt=0, le=5)
    tolerance_for_losing: int = Field(gt=0, le=5)
    rivalry_interest: int = Field(gt=0, le=5)
    expectation_pressure_tolerance: int = Field(gt=0, le=5)

    emotional_investment: int = Field(gt=0, le=5)
    loyalty_preference: int = Field(gt=0, le=5)
    preferred_club_size: int = Field(gt=0, le=5)

    domestic_interest: int = Field(gt=0, le=5)
    european_interest: int = Field(gt=0, le=5)

def Get_Models():        
    Compatibility_model=load_model('Notebooks/compatibility_model.keras')
    Affinity_model=load_model('Notebooks/affinity_model.keras')
    scaler = joblib.load('Notebooks/scaler.pkl')
    return {
        "Compatibility" : Compatibility_model,
        "Affinity" : Affinity_model,
        "scaler" : scaler
    }

def Get_model_configs():
    with open('Notebooks/configs.yaml' , 'r') as file:
        configs =yaml.safe_load(file)

        return {
            "User_features" : configs['User_Features'],
            "Club_Features" : configs['Club_Features'],
            "Targets" : configs["Targets"]
        }

def Get_Club_data():
    return pd.read_csv('premier_league_clubs.csv')


@app.get("/home")
async def Home():
    return {
        "Status" : "OK"
    }

@app.post('/Engine')
async def Get_user_preferences(data : DataValidate):
    user_preferences = data.model_dump()
    results=  Main(user_preferences=user_preferences)

    return results
def Main(user_preferences):
    # Getting the Club Deatails
    club_details = Get_Club_data()

    # Logs to store the Predictions accross every teams in the Premier league
    predictions = defaultdict(defaultdict)
    user_preference_array=np.array(list(user_preferences.values()))

    # Get Configs
    configs = Get_model_configs()
    Club_Features = configs['Club_Features']

    #Get models 
    Models = Get_Models()
    scaler = Models['scaler']
    Affinity_Model = Models['Affinity']
    Compatibility_Model = Models['Compatibility']

    for _ , club_data in club_details.iterrows():
        club_property_array=club_data[Club_Features].values
        input_array=np.concat((user_preference_array, club_property_array) , axis=0)
        input_array= input_array.reshape(1, 39)
        input_array = np.asarray(input_array, dtype=np.float32)
        # data standardisation
        input_array_scaled = scaler.transform(input_array)
        affinity = Affinity_Model.predict(input_array_scaled)
        compatibility = Compatibility_Model.predict(input_array_scaled)
        predictions[club_data['club_name']]['affinity'] = float(affinity[0][0])
        predictions[club_data['club_name']]['compatibility'] =float(compatibility[0][0])


    return {
        "Status" : 200,
        "Complete" :  "OK",
        "Result" : predictions
    }